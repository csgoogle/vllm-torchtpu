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
"""Pallas TPU-interpret check of `small_all_reduce` forms on N host CPU devices.

Run in a fresh process (it sets the host device count before JAX starts):
  JAX_PLATFORMS=cpu python3 small_ar_interpret_check.py --cores 32 \
      --forms hier_2stage,hier_3stage --rows 9,18
Prints one JSON line per (form, rows, rank_operand) and exits non-zero on any
mismatch. Used by test_small_all_reduce_op.py.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=32)
    ap.add_argument("--forms", default="hier_2stage,hier_3stage")
    ap.add_argument("--rows", default="9,18")
    ap.add_argument("--hidden", type=int, default=8192)
    ap.add_argument("--rank-operand", default="1", help="comma list of 0/1")
    args = ap.parse_args()

    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "")
        + f" --xla_force_host_platform_device_count={args.cores}"
    )
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec

    pl.pallas_call = functools.partial(
        pl.pallas_call, interpret=pltpu.InterpretParams()
    )
    from vllm_torchtpu.distributed.small_collectives import all_reduce as ar

    n = args.cores
    devs = sorted(jax.devices(), key=lambda d: d.id)[:n]
    assert len(devs) == n, len(devs)
    mesh = Mesh(np.asarray(devs), ("d",))
    spec = PartitionSpec("d")
    ok = True
    for rank_operand in [bool(int(v)) for v in args.rank_operand.split(",")]:
        for form in args.forms.split(","):
            for rows in [int(r) for r in args.rows.split(",")]:
                rng = np.random.default_rng(rows * 131 + len(form))
                host = rng.standard_normal((n, rows, args.hidden)).astype(np.float32)
                blocks = jnp.asarray(host, jnp.bfloat16)
                x = blocks.reshape(n * rows, args.hidden)
                ranks = jnp.arange(n, dtype=jnp.int32)

                def body(block, rank, form=form):
                    return ar.small_all_reduce(
                        block,
                        num_cores=n,
                        axis="d",
                        rank=rank if rank_operand else None,
                        form=form,
                    )

                fn = jax.jit(
                    jax.shard_map(
                        body,
                        mesh=mesh,
                        in_specs=(spec, spec),
                        out_specs=spec,
                        check_vma=False,
                    )
                )
                y1 = np.asarray(fn(x, ranks), np.float32).reshape(n, rows, -1)
                y2 = np.asarray(fn(x, ranks), np.float32).reshape(n, rows, -1)
                ref = np.asarray(ar.reference(blocks), np.float32)
                exact = np.sum(np.asarray(blocks, np.float32), axis=0)
                same_all = bool(all(np.array_equal(y1[0], y1[k]) for k in range(n)))
                det = bool(np.array_equal(y1, y2))
                max_abs_ref = float(np.max(np.abs(y1[0] - ref)))
                err = y1[0] - exact
                snr = float(
                    10 * np.log10(np.sum(exact * exact) / max(np.sum(err * err), 1e-30))
                )
                # bf16 rounding of intermediate partials: |err| <= a few ulp of
                # the partial magnitudes (sum of 32 N(0,1) -> |v| < ~30).
                good = same_all and det and max_abs_ref <= 0.5 and snr > 40.0
                ok &= good
                print(
                    json.dumps(
                        dict(
                            form=form,
                            rows=rows,
                            cores=n,
                            rank_operand=rank_operand,
                            same_all_cores=same_all,
                            det=det,
                            max_abs_vs_f32_ref=max_abs_ref,
                            snr_db=round(snr, 2),
                            ok=good,
                        )
                    ),
                    flush=True,
                )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
