#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""32-rank torch_tpu silicon gate for the Pallas small all-reduce (tpu7x 2x2x4).

Compares `small_all_reduce_op` (forms hier_2stage / hier_3stage, plus one-shot
for <= 32 KB) against the XLA all-reduce over the 32-rank TP group, on
bf16 [rows, 8192] blocks: correctness against an f32 reference, bitwise
identity across ranks, determinism across calls, and per-AR latency from a
torch.compile'd chain of `--chain` all-reduces.

Launch on every host of the slice (8 local ranks each), node ranks in the
same order the serving launch uses, e.g. for ergo-16c:
  python3 -m torch.distributed.run --nnodes 4 --node-rank <R> \
      --nproc-per-node 8 --master-addr <POD0_IP> --master-port 29533 \
      scripts/benchmark_small_all_reduce_32c.py --rows 1,2,9,18,36,72
with the serving environment (LIBTPU_INIT_ARGS, TPU_TOPOLOGY_WRAP, ...).
Rank 0 prints one JSON line per (form, rows).
"""

from __future__ import annotations

import argparse
import json
import os
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,9,18,36,72")
    ap.add_argument("--hidden", type=int, default=8192)
    ap.add_argument("--forms", default="hier_2stage,hier_3stage,auto")
    ap.add_argument("--chain", type=int, default=63)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    import torch
    import torch_tpu  # noqa: F401
    from torch import distributed as dist

    # One compiled chain per (form, rows) for both kernel and XLA.
    torch._dynamo.config.cache_size_limit = max(
        128, torch._dynamo.config.cache_size_limit
    )
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="tpu_dist")
    torch.empty((1,), device="tpu").cpu()
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    with set_current_vllm_config(VllmConfig()):
        ps.init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=int(os.environ["LOCAL_RANK"]),
            distributed_init_method="env://",
            backend="tpu_dist",
        )
        ps.initialize_model_parallel(tensor_model_parallel_size=world)
    tp = ps.get_tp_group()

    def synchronize():
        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
            torch.accelerator.synchronize()
        else:
            torch.tpu.synchronize()

    # The kernel's mesh is the EP mesh; here EP == TP == the whole world.
    from vllm_torchtpu.distributed import ep_mesh
    from vllm_torchtpu.distributed import small_all_reduce_op as op
    from vllm_torchtpu.distributed.small_collectives import all_reduce as ar

    ep_mesh.get_ep_group = lambda: tp
    op.get_ep_group = lambda: tp
    os.environ["TPU_SMALL_ALL_REDUCE"] = "1"
    os.environ["TPU_SMALL_ALL_REDUCE_ALLOW_32"] = "1"
    os.environ.setdefault("TPU_SMALL_ALL_REDUCE_MAX_ROWS", "4096")

    def xla_ar(x):
        y = x.clone()
        dist.all_reduce(y, group=tp.device_group)
        return y

    def gather(x):
        out = torch.empty((world, *x.shape), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x.contiguous(), group=tp.device_group)
        return out.cpu()

    def chain_fn(ar_fn, n):
        scale = 1.0 / world

        def f(x):
            for _ in range(n):
                x = ar_fn(x) * scale
            return x

        return torch.compile(f, backend="tpu", dynamic=False)

    def bench(fn, x):
        fn(x).cpu()
        fn(x).cpu()
        samples = []
        for _ in range(args.repeats):
            synchronize()
            t0 = time.perf_counter()
            fn(x).cpu()
            samples.append((time.perf_counter() - t0) * 1e6 / args.chain)
        samples.sort()
        return samples[len(samples) // 2]

    rows_list = [int(r) for r in args.rows.split(",")]
    for form in args.forms.split(","):
        os.environ["TPU_SMALL_ALL_REDUCE_FORM_32"] = form
        op.reset()
        assert op.prebuild(), "small all-reduce did not arm on this topology"
        kernel = lambda x: op._AR_OP(x, op._RANK)  # noqa: E731
        for rows in rows_list:
            g = torch.Generator().manual_seed(1000 * rows + rank)
            x = torch.randn(rows, args.hidden, generator=g).to(torch.bfloat16).to("tpu")
            y1 = kernel(x)
            y2 = kernel(x)
            y_xla = xla_ar(x)
            xs = gather(x).float()
            exact = xs.sum(0)
            ref = exact.to(torch.bfloat16).float()
            y1_all = gather(y1).float()
            same_all = bool(all(torch.equal(y1_all[0], y1_all[k]) for k in range(world)))
            det = bool(torch.equal(y1.cpu(), y2.cpu()))
            y1c, yxc = y1.cpu().float(), y_xla.cpu().float()
            err = y1c - exact
            snr = float(10 * torch.log10(exact.pow(2).sum() / err.pow(2).sum().clamp_min(1e-30)))
            xla_err = yxc - exact
            xla_snr = float(
                10 * torch.log10(exact.pow(2).sum() / xla_err.pow(2).sum().clamp_min(1e-30))
            )
            t_kernel = bench(chain_fn(kernel, args.chain), x)
            t_xla = bench(chain_fn(xla_ar, args.chain), x)
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            form=ar.dispatch_form_for(rows, args.hidden, 2, world),
                            form_32=form,
                            rows=rows,
                            kernel_us=round(t_kernel, 2),
                            xla_us=round(t_xla, 2),
                            speedup=round(t_xla / t_kernel, 3),
                            same_all_ranks=same_all,
                            det=det,
                            max_abs_vs_ref=float((y1c - ref).abs().max()),
                            max_abs_vs_xla=float((y1c - yxc).abs().max()),
                            snr_db=round(snr, 2),
                            xla_snr_db=round(xla_snr, 2),
                        )
                    ),
                    flush=True,
                )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
