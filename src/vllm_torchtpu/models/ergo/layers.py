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
"""Ergo FP32 norms, norm-preserving gated residual, and MoE finalize helpers.

Matches the exact numerical formulas and BF16 rounding boundaries of upstream
``vllm/models/ergo/nvidia/{norm.py,ops/norm.py}`` and
``vllm/model_executor/layers/fused_moe/post_expert_norm.py`` (vLLM PR #71117),
expressed as pure PyTorch ops for XLA fusion on TPU.
"""

from __future__ import annotations

import faulthandler
import json
import os
from pathlib import Path
from typing import Any

import jax
import torch
from torch import nn
from torch.nn import functional as F

from vllm_torchtpu.layers.core.quantization import (
    dequantize_mxfp4_packed,
    dequantize_tensor,
    e8m0_to_fp32_bits,
    quantize_tensor,
)
from vllm_torchtpu.models.ergo import fused_residual_norm as _frn


class ErgoRMSNorm(nn.Module):
    """FP32 RMSNorm with explicit FP32 variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=torch.float32), requires_grad=False
        )

    def forward(
        self,
        x: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x_f32 = x.float()
        rstd = torch.rsqrt(
            x_f32.square().mean(dim=-1, keepdim=True) + self.variance_epsilon
        )
        y = x_f32 * rstd * self.weight.float()
        return y.to(out_dtype or x.dtype)


class ErgoNormScale(nn.Module):
    """A norm weight stored under the checkpoint's ``<name>.scale``."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.ones(shape, dtype=torch.float32), requires_grad=False
        )


class ErgoResidual(nn.Module):
    """Coefficients of ``sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual``."""

    branch_coefficient: torch.Tensor
    residual_coefficient: torch.Tensor

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer(
            "branch_coefficient",
            torch.full((hidden_size,), 0.5, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.full((hidden_size,), 0.75**0.5, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        scale = self.scale.data.float()
        sigmoid = torch.sigmoid(scale)
        self.branch_coefficient = sigmoid
        # The large-scale form avoids cancellation in 1 - sigmoid^2.
        self.residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid * sigmoid),
            sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
        )


def ergo_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor | None,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary in FP32, matching upstream ``ops/norm.py``:

    1. Optional shared expert:
       ``shared = bf16(shared / rms(shared) * shared_scale)``
       ``branch = bf16(branch + shared)``
    2. Post-sublayer RMSNorm:
       ``branch = rms_norm_f32(branch) * post_weight``
    3. Gated FP32 residual mix:
       ``residual_out = branch_coef * branch + residual_coef * residual``
    4. Optional next sublayer input norm (omitted at PP stage handoff when
       ``next_weight is None``, returning ``(residual_out, residual_out)``):
       ``next_input = bf16(rms_norm_f32(residual_out) * next_weight)``

    Returns:
        ``(residual_out_fp32, next_input_in_branch_dtype_or_residual)``.
    """
    if next_weight is not None and _frn.can_use_fused_residual_norm(branch, eps):
        # Opt-in R-5 (ERGO_FUSED_RESIDUAL_RMSNORM=1): one Pallas pass per row block.
        if shared is not None:
            assert shared_scale is not None
        return _frn.fused_residual_norm(
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            shared=shared,
            shared_scale=shared_scale,
        )
    branch_dtype = branch.dtype
    b = branch.float()
    if shared is not None:
        assert shared_scale is not None
        s = shared.float()
        s_rms = torch.sqrt(s.square().mean(dim=-1, keepdim=True) + eps)
        s = (s / s_rms * shared_scale.float()).to(branch_dtype).float()
        b = (b + s).to(branch_dtype).float()

    b_rstd = torch.rsqrt(b.square().mean(dim=-1, keepdim=True) + eps)
    b = b * b_rstd * post_weight.float()

    residual_out = (
        branch_coef.float() * b + residual_coef.float() * residual.float()
    )
    if next_weight is None:
        return residual_out, residual_out
    next_rstd = torch.rsqrt(residual_out.square().mean(dim=-1, keepdim=True) + eps)
    next_input = (residual_out * next_rstd * next_weight.float()).to(branch_dtype)
    return residual_out, next_input


def ergo_post_expert_finalize(
    rows: torch.Tensor,
    expert_output_norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    eps: float,
    *,
    experts_start: torch.Tensor | None = None,
    round_routes: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Per-expert RMSNorm + top-k weighted sum over ``rows [T, K, H]``.

    Matches upstream ``fused_post_expert_finalize(..., round_routes=True)``.
    When ``experts_start`` is provided (EP), routes pointing to remote experts
    are masked to zero so only locally owned experts contribute to this rank's
    partial sum.
    """
    local_num_experts = expert_output_norm_scale.shape[0]
    if experts_start is not None:
        local_ids = topk_ids - experts_start
        local_mask = (local_ids >= 0) & (local_ids < local_num_experts)
        safe_ids = local_ids.clamp(0, local_num_experts - 1)
    else:
        local_mask = None
        safe_ids = topk_ids

    scale = expert_output_norm_scale[safe_ids.long()].float()
    x = rows.float()
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    y = x * rstd * scale
    if round_routes:
        y = y.to(rows.dtype).float()
    if local_mask is not None:
        y = torch.where(local_mask.unsqueeze(-1), y, torch.zeros_like(y))
    acc = (y * topk_weights.float().unsqueeze(-1)).sum(dim=1)
    return acc if out_dtype is None else acc.to(out_dtype)


def pack_ergo_dp_moe_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    """Pack ``(x, fp32 weights, int32 ids)`` into one ``bfloat16`` tensor for a
    single DP ``all_gather``.

    Uses exact 3-part BF16 residual expansion for FP32 weights (full 24-bit
    mantissa accuracy) and byte-valued BF16 lanes for signed 16-bit expert IDs,
    avoiding bitcasts and NaN/subnormal bit patterns across XLA collectives.
    """
    w_f32 = weights.float()
    w0 = w_f32.to(torch.bfloat16)
    rem1 = w_f32 - w0.float()
    w1 = rem1.to(torch.bfloat16)
    w2 = (rem1 - w1.float()).to(torch.bfloat16)
    ids_i32 = ids.to(torch.int32)
    id_lo = (ids_i32 & 255).to(torch.bfloat16)
    id_hi = ((ids_i32 >> 8) & 255).to(torch.bfloat16)
    return torch.cat([x, w0, w1, w2, id_lo, id_hi], dim=-1).contiguous()


def unpack_ergo_dp_moe_inputs(
    packed: torch.Tensor,
    hidden_size: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of ``pack_ergo_dp_moe_inputs`` after DP ``all_gather``."""
    x = packed[:, :hidden_size].contiguous()
    w0 = packed[:, hidden_size : hidden_size + top_k].float()
    w1 = packed[:, hidden_size + top_k : hidden_size + 2 * top_k].float()
    w2 = packed[:, hidden_size + 2 * top_k : hidden_size + 3 * top_k].float()
    weights = w0 + w1 + w2
    id_lo = packed[:, hidden_size + 3 * top_k : hidden_size + 4 * top_k].to(torch.int32)
    id_hi = packed[:, hidden_size + 4 * top_k : hidden_size + 5 * top_k].to(torch.int32)
    ids = ((id_hi * 256 + id_lo) << 16) >> 16
    return x, weights, ids


def pack_ergo_dp_moe_inputs_fp8(
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` to block-wise FP8 (as ``int8``) and pack scales + routing.

    Reduces DP ``all_gather`` wire volume by ~49% (8,400 vs 16,464 B/tok at
    ``H=8192, top_k=8, block_size=128``) while isolating outlier channels to
    128-element blocks and keeping exact FP32 routing weights + int16 IDs.
    """
    x_fp8, x_scale = quantize_tensor(
        x,
        quant_dtype=torch.float8_e4m3fn,
        axis=-1,
        block_size=block_size,
    )
    meta_bf16 = pack_ergo_dp_moe_inputs(x_scale.to(torch.bfloat16), weights, ids)
    return x_fp8.view(torch.int8), meta_bf16


def unpack_ergo_dp_moe_inputs_fp8(
    x_i8: torch.Tensor,
    meta_bf16: torch.Tensor,
    hidden_size: int,
    top_k: int,
    out_dtype: torch.dtype,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of ``pack_ergo_dp_moe_inputs_fp8`` after DP ``all_gather``."""
    num_blocks = hidden_size // block_size
    x_scale_bf16, weights, ids = unpack_ergo_dp_moe_inputs(
        meta_bf16, num_blocks, top_k
    )
    x = dequantize_tensor(
        x_i8.view(torch.float8_e4m3fn),
        x_scale_bf16,
        axis=-1,
        out_dtype=out_dtype,
    )
    return x, weights, ids


def selected_ergo_expert_outputs_cpu(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    *,
    is_mxfp4_packed: bool = False,
) -> torch.Tensor:
    """CPU reference for non-gated ReLU² expert rows ``[T, K, H]``.

    Supports BF16 weights (K-major ``[E, K, N]`` or checkpoint ``[E, N, K]``),
    MXFP8 (``[E, K, N]`` FP8 + ``[E, K//B, 1, N]`` FP32 scale, or checkpoint
    ``[E, N, K]`` + ``[E, N, K//32]`` UE8M0), and packed MXFP4.
    """
    tokens, top_k = ids.shape
    flat_ids = ids.reshape(-1).long()
    inputs = x[:, None, :].expand(-1, top_k, -1).reshape(-1, 1, x.shape[-1])

    def _materialize_kmajor(
        w: torch.Tensor, s: torch.Tensor | None, in_dim: int
    ) -> torch.Tensor:
        if is_mxfp4_packed:
            assert s is not None
            w_f = dequantize_mxfp4_packed(w, s, axis=-1, out_dtype=x.dtype)
            return w_f.transpose(1, 2).contiguous()
        if s is not None:
            if s.dtype == torch.uint8:
                s_f = e8m0_to_fp32_bits(s)
                if w.shape[1] == in_dim:
                    # Compact K-major layout: w [E, K, N], s [E, num_blocks, N]
                    return dequantize_tensor(w, s_f, axis=1, out_dtype=x.dtype)
                w_f = dequantize_tensor(w, s_f, axis=-1, out_dtype=x.dtype)
                return w_f.transpose(1, 2).contiguous()
            # Processed K-major layout: w [E, K, N], s [E, num_blocks, 1, N]
            s_3d = s.squeeze(2) if s.ndim == 4 else s
            return dequantize_tensor(w, s_3d, axis=1, out_dtype=x.dtype)
        # Unquantized: K-major has shape[1] == in_dim.
        if w.shape[1] == in_dim:
            return w.to(x.dtype)
        return w.transpose(1, 2).to(x.dtype).contiguous()

    w1_mat = _materialize_kmajor(w1, w1_scale, x.shape[-1])
    inter = w1_mat.shape[-1]
    w2_mat = _materialize_kmajor(w2, w2_scale, inter)

    up = torch.bmm(inputs, w1_mat.index_select(0, flat_ids))
    activated = F.relu(up.float()).square().to(x.dtype)
    rows = torch.bmm(activated, w2_mat.index_select(0, flat_ids))
    return rows.reshape(tokens, top_k, x.shape[-1])


_ERGO_PLACEMENT_CACHE: dict[str, Any] = {}


def resolve_ergo_expert_placement(
    num_experts: int,
    ep_size: int,
    layer_id: int,
    spec: str | None = None,
) -> tuple[int, ...] | None:
    """Return a global ``slot_order`` permutation of length ``num_experts``, or None.

    Entry ``s = ep_rank * local_n + j`` is the original checkpoint expert ID
    placed in local slot ``j`` on EP rank ``ep_rank``. Supports:
    - ``""`` / ``"linear"``: returns ``None`` (contiguous default).
    - ``"strided"`` / ``"round_robin"``: rank ``r`` holds
      ``[r, r + ep_size, r + 2 * ep_size, ...]`` to spread contiguous hot
      expert clusters across all EP ranks.
    - ``<path.json>`` or ``gs://...``: static placement table in
      ``layers/adapter/expert_placement.py`` JSON schema.
    """
    if ep_size <= 1 or num_experts % ep_size != 0:
        return None
    raw = (
        os.environ.get("ERGO_EXPERT_PLACEMENT", "") if spec is None else spec
    ).strip()
    if not raw or raw.lower() == "linear":
        return None
    local_n = num_experts // ep_size
    if raw.lower() in ("strided", "round_robin"):
        return tuple(j * ep_size + r for r in range(ep_size) for j in range(local_n))

    placement = _ERGO_PLACEMENT_CACHE.get(raw)
    if placement is None:
        from vllm_torchtpu.layers.adapter import expert_placement

        if raw.startswith("gs://"):
            import subprocess

            text = subprocess.check_output(
                ["gcloud", "storage", "cat", raw], text=True, timeout=120
            )
            table = json.loads(text)
        else:
            table = json.loads(Path(raw).read_text())
        placement = expert_placement.parse(table, source=raw)
        _ERGO_PLACEMENT_CACHE[raw] = placement

    if placement.experts != num_experts or placement.shards != ep_size:
        raise ValueError(
            f"ERGO_EXPERT_PLACEMENT={raw} expects experts={placement.experts}, "
            f"shards={placement.shards}; model has experts={num_experts}, ep_size={ep_size}."
        )
    if placement.ranks(layer_id) is None:
        return None
    return placement.slot_order(layer_id)


class ErgoDirectTPAllReduce:
    """Optional row-folded direct VMEM RDMA TP all-reduce for small decode batches.

    Wraps ``kernels/experimental/moe_tp_decode/all_reduce.standalone`` over the
    1-D EP/TP mesh (``DP=1``) for ``T <= max_rows`` BF16 activations, with a
    mandatory startup self-test on exact known partials. Gated behind
    ``ERGO_DIRECT_TP_AR=1`` (default off).
    """

    def __init__(self, hidden_size: int, max_rows: int = 32) -> None:
        self.hidden_size = hidden_size
        self.max_rows = max_rows
        self.armed = False
        self._ops: dict[int, Any] = {}
        self._rank_tensor: torch.Tensor | None = None
        self._tile_rows = 16

    def arm(self, device: torch.device) -> bool:
        """Build 1-D mesh ops and run exact startup self-test. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False
        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.ep_mesh import (
            build_ep_mesh,
            ep_mesh_index,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce

        tp = parallel_state.get_tp_group()
        ep = get_ep_group()
        if ep is None:
            return False
        tp_ranks = tuple(int(r) for r in tp.ranks)
        ep_ranks = tuple(int(r) for r in ep.ranks)
        world = torch.distributed.get_world_size()
        if tp_ranks != ep_ranks or len(tp_ranks) != world or len(tp_ranks) < 2:
            return False

        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        info = pltpu.get_tpu_info()
        n_ranks = len(tp_ranks)
        self._tile_rows = info.get_sublane_tiling(jnp.bfloat16)
        buckets = sorted({self._tile_rows, max(self._tile_rows, self.max_rows)})
        for m in buckets:
            if not all_reduce.supported(n_ranks, m, self.hidden_size, info):
                return False

        mesh = build_ep_mesh()
        mesh_index = ep_mesh_index()
        assert mesh is not None and mesh_index is not None
        axis = mesh.axis_names[0]
        specs = (P(axis), P(axis), P())
        rank_t = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)

        ops: dict[int, Any] = {}
        calls: dict[int, Any] = {}
        for m in buckets:
            spec = all_reduce.make_spec(n_ranks, m, self.hidden_size)
            call = all_reduce.standalone(spec)
            calls[m] = call

            def _make_fn(_call=call):
                def body(x, rank, n_valid):
                    meta = jnp.stack([n_valid.reshape(()), rank.reshape(())]).astype(
                        jnp.int32
                    )
                    return _call(meta, x)

                sharded = jax.shard_map(
                    body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
                )

                def fn(x: jax.Array, rank: jax.Array, n_valid: jax.Array) -> jax.Array:
                    return sharded(
                        *(
                            jax.device_put(a, NamedSharding(mesh, s))
                            for a, s in zip((x, rank, n_valid), specs)
                        )
                    )

                return fn

            op = pallas.jax_op(
                f"pallas::ergo_direct_tp_ar_n{n_ranks}_m{m}_h{self.hidden_size}",
                _make_fn(),
                mesh=mesh,
                input_partition_specs=specs,
                output_partition_specs=P(axis),
            )
            op.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
            ops[m] = (spec, op)

        # Collective startup self-test on exact integer partials (fail-loud on mismatch).
        failures: list[tuple[int, int]] = []
        faulthandler.dump_traceback_later(300, exit=True)
        try:
            for m, (spec, op) in ops.items():
                x_all = all_reduce.selftest_inputs(spec)
                mine = torch.from_numpy(x_all[mesh_index]).to(torch.bfloat16).to(device)
                for nv in all_reduce.selftest_row_counts(spec):
                    nv_t = torch.tensor([nv], dtype=torch.int32, device=device)
                    out = op(mine, rank_t, nv_t).to(torch.float32).cpu().numpy()
                    if not all_reduce.selftest_ok(spec, x_all, out, nv):
                        failures.append((m, nv))
        finally:
            faulthandler.cancel_dump_traceback_later()

        seen = [None] * tp.world_size
        torch.distributed.all_gather_object(
            seen, {"rank": mesh_index, "failures": failures}, group=tp.cpu_group
        )
        if any(s["failures"] for s in seen):
            raise RuntimeError(f"ErgoDirectTPAllReduce selftest failed: {seen}")

        # Single shape-uniform op for torch.compile: bucket dispatch, padding,
        # and >max_rows XLA psum fallback happen inside JAX on concrete rows so
        # Dynamo never hits ShapeSpecializationError across compile_sizes.
        tile_rows = self._tile_rows
        max_rows = max(buckets)
        dispatch_specs = (P(axis), P(axis))

        def _dispatch_body(x: jax.Array, rank: jax.Array) -> jax.Array:
            rows = x.shape[0]
            if rows > max_rows:
                return jax.lax.psum(x, axis)
            bucket = tile_rows if rows <= tile_rows else max_rows
            x_in = jnp.pad(x, ((0, bucket - rows), (0, 0))) if rows < bucket else x
            meta = jnp.stack(
                [jnp.int32(rows), rank.reshape(()).astype(jnp.int32)]
            )
            out = calls[bucket](meta, x_in)
            return out[:rows] if rows < bucket else out

        sharded_dispatch = jax.shard_map(
            _dispatch_body,
            mesh=mesh,
            in_specs=dispatch_specs,
            out_specs=P(axis),
            check_vma=False,
        )

        def _dispatch_fn(x: jax.Array, rank: jax.Array) -> jax.Array:
            return sharded_dispatch(
                jax.device_put(x, NamedSharding(mesh, P(axis))),
                jax.device_put(rank, NamedSharding(mesh, P(axis))),
            )

        dispatch_op = pallas.jax_op(
            f"pallas::ergo_direct_tp_ar_dispatch_n{n_ranks}_m{max_rows}_h{self.hidden_size}",
            _dispatch_fn,
            mesh=mesh,
            input_partition_specs=dispatch_specs,
            output_partition_specs=P(axis),
        )
        dispatch_op.register_fake(lambda x, rank: torch.empty_like(x))

        self._ops = {m: op for m, (_, op) in ops.items()}
        self._dispatch_op = dispatch_op
        self._rank_tensor = rank_t
        self.armed = True
        return True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_reduce

        if (
            not self.armed
            or x.device.type != "tpu"
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.hidden_size
        ):
            return tensor_model_parallel_all_reduce(x.contiguous())

        assert self._rank_tensor is not None
        return self._dispatch_op(x.contiguous(), self._rank_tensor)


_SP_HIERRS_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_SP_HIERRS_HIDDEN_FITS_CACHE: dict[int, bool] = {}
_SP_HIERRS_16_HIDDEN_FITS_CACHE: dict[int, bool] = {}


def _sp_hierrs_16_enabled() -> bool:
    return os.environ.get("ERGO_SP_HIERRS_TC_16", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _sp_hierrs_stream_row_block() -> int:
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
        _NUM_DEVICES,
        _ROW_BLOCK,
    )

    return _NUM_DEVICES * _ROW_BLOCK


def _sp_hierrs_hidden_fits(hidden: int) -> bool:
    cached = _SP_HIERRS_HIDDEN_FITS_CACHE.get(hidden)
    if cached is not None:
        return cached
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
        _VMEM_HEADROOM_BYTES,
        _VMEM_LIMIT_BYTES,
        scratch_bytes,
    )

    vmem_cap = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    fits = scratch_bytes(hidden, 2) <= vmem_cap or (
        hidden % 2 == 0 and scratch_bytes(hidden // 2, 2) <= vmem_cap
    )
    _SP_HIERRS_HIDDEN_FITS_CACHE[hidden] = fits
    return fits


def _sp_hierrs_16_hidden_fits(hidden: int) -> bool:
    cached = _SP_HIERRS_16_HIDDEN_FITS_CACHE.get(hidden)
    if cached is not None:
        return cached
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
        _LANE_ALIGN,
        _NUM_DIMS,
        _SUBLANE_ALIGN,
        _VMEM_HEADROOM_BYTES,
        _VMEM_LIMIT_BYTES,
        scratch_bytes_16,
    )

    if hidden < _NUM_DIMS * _LANE_ALIGN or hidden % _LANE_ALIGN != 0:
        fits = False
    else:
        vmem_cap = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
        fits = scratch_bytes_16(hidden, 2, _SUBLANE_ALIGN) <= vmem_cap
    _SP_HIERRS_16_HIDDEN_FITS_CACHE[hidden] = fits
    return fits


def _sp_hierrs_fp8_mode() -> str:
    """Lossy FP8 wire mode for ``ErgoSPHierReduceScatter`` (default off).

    - ``"0"`` / ``"off"``: BF16 wire everywhere (default).
    - ``"routed"``: FP8 wire only on routed MoE reduce-scatter (attn/shared BF16).
    - ``"1"`` / ``"all"``: FP8 wire on all ``hierrs_tc`` reduce-scatters.
    """
    raw = os.environ.get("ERGO_SP_HIERRS_FP8", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw == "routed":
        return "routed"
    return "all"


def _sp_hierrs_fp8_scale() -> float:
    return float(os.environ.get("ERGO_SP_HIERRS_FP8_SCALE", "16.0"))


class ErgoSPHierReduceScatter:
    """Opt-in Pallas hierarchical reduce-scatter for Ergo SP prefill.

    - 8-core single-host TPU v7x (``4C_PAIR``: ``DP=1, TP=8, EP=8``): gated
      behind ``ERGO_SP_HIERRS_TC=1`` (default off). Replaces XLA RS at BF16
      ``T >= 1024`` (``% 1024 == 0``) with split-``H``
      ``reduce_scatter_stream_local``.
    - 16-core 2-host TPU v7x (``2x2x2``: ``DP=1, TP=16, EP=16``, including
      ``DCP=2`` Gray-code rank-ordered meshes): gated behind
      ``ERGO_SP_HIERRS_TC_16=1`` (default off). Replaces XLA RS at BF16
      ``T >= 512`` (``% 128 == 0``) with zero-pad 4-slot 3D streaming
      ``reduce_scatter_stream_16_local``.
    """

    def __init__(self) -> None:
        self.armed = False
        self._op: Any = None
        self._op_routed: Any = None
        self._num_devices = 8

    @staticmethod
    def is_eligible(x: torch.Tensor, num_devices: int = 8) -> bool:
        from vllm_torchtpu.compilation import shape_variants

        if x.ndim != 2 or x.dtype != torch.bfloat16:
            return False
        hidden = x.shape[1]
        if not isinstance(hidden, int) or hidden <= 0:
            return False
        # Check VMEM fit on static hidden width first; avoid divmod() so
        # TorchDynamo traces rows symbolically without graph breaks.
        if num_devices == 16:
            if not _sp_hierrs_16_hidden_fits(hidden):
                return False
            if (
                torch.compiler.is_compiling()
                and not shape_variants.can_branch_on_token_count()
            ):
                return False
            rows = x.shape[0]
            return bool(rows >= 512 and rows % 128 == 0)

        if not _sp_hierrs_hidden_fits(hidden):
            return False
        if torch.compiler.is_compiling() and not shape_variants.can_branch_on_token_count():
            return False
        rows = x.shape[0]
        row_block = _sp_hierrs_stream_row_block()  # 1024 on 8-core TPU v7x
        return bool(rows >= row_block and rows % row_block == 0)

    @staticmethod
    def make_local_fn(
        order: tuple[int, ...],
        axis_name: str,
        mesh_to_phys_chip: tuple[int, ...] | None = None,
        *,
        fp8_comm: bool = False,
        fp8_static_scale: float = 16.0,
    ):
        """Build the ``shard_map`` local body (8c split-H or 16c 3D stream RS)."""
        import jax.numpy as jnp

        order_t = tuple(int(r) for r in order)
        num_devices = len(order_t)

        if num_devices == 16:
            from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
                reduce_scatter_stream_16_local,
                supports_stream_16,
            )

            def _local_16(part: jax.Array) -> jax.Array:
                rows, hidden = part.shape
                itemsize = part.dtype.itemsize
                if supports_stream_16(rows, hidden, itemsize, fp8_comm=fp8_comm):
                    return reduce_scatter_stream_16_local(
                        part,
                        axis_name=axis_name,
                        fp8_comm=fp8_comm,
                        fp8_static_scale=fp8_static_scale,
                        order=order_t,
                        mesh_to_phys_chip=mesh_to_phys_chip,
                    )
                sharded = jnp.concatenate(
                    [
                        part.reshape(num_devices, rows // num_devices, hidden)[r]
                        for r in order_t
                    ],
                    axis=0,
                )
                return jax.lax.psum_scatter(
                    sharded, axis_name, scatter_dimension=0, tiled=True
                )

            return _local_16

        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
            reduce_scatter_stream_local,
            supports_stream,
        )

        def _local(part: jax.Array) -> jax.Array:
            rows, hidden = part.shape
            itemsize = part.dtype.itemsize
            if supports_stream(rows, hidden, itemsize):
                return reduce_scatter_stream_local(
                    part,
                    axis_name=axis_name,
                    fp8_comm=fp8_comm,
                    fp8_static_scale=fp8_static_scale,
                    order=order_t,
                )
            if hidden % 2 == 0 and supports_stream(rows, hidden // 2, itemsize):
                half = hidden // 2
                out0 = reduce_scatter_stream_local(
                    part[:, :half],
                    axis_name=axis_name,
                    fp8_comm=fp8_comm,
                    fp8_static_scale=fp8_static_scale,
                    order=order_t,
                )
                out1 = reduce_scatter_stream_local(
                    part[:, half:],
                    axis_name=axis_name,
                    fp8_comm=fp8_comm,
                    fp8_static_scale=fp8_static_scale,
                    order=order_t,
                )
                return jnp.concatenate([out0, out1], axis=-1)
            sharded = jnp.concatenate(
                [
                    part.reshape(num_devices, rows // num_devices, hidden)[r]
                    for r in order_t
                ],
                axis=0,
            )
            return jax.lax.psum_scatter(
                sharded, axis_name, scatter_dimension=0, tiled=True
            )

        return _local

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_hierrs_tc`` op. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.chip_topology import get_chip_topology
        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
            mesh_to_phys_chip_from_device_ids,
            supports_chip_topology,
            supports_num_devices,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        allow_16 = _sp_hierrs_16_enabled()
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif not supports_num_devices(int(tp.world_size), allow_16=allow_16):
            reason = f"TP world_size={tp.world_size} unsupported (allow_16={allow_16})"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        else:
            topo = get_chip_topology()
            if topo is None:
                reason = "chip topology unknown"
            elif not supports_chip_topology(
                topo.num_chips, topo.cores_per_chip, allow_16=allow_16
            ):
                reason = (
                    f"topology {topo.num_chips}x{topo.cores_per_chip} unsupported "
                    f"(allow_16={allow_16})"
                )
            else:
                from jax.experimental.pallas import tpu as pltpu

                chip = pltpu.get_tpu_info().chip_version
                if chip != pltpu.ChipVersion.TPU_7X:
                    reason = f"chip version {chip} != TPU_7X"

        seen_reasons: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen_reasons, reason, group=tp.cpu_group)
        if any(r is not None for r in seen_reasons):
            logger.info("ERGO_SP_HIERRS_TC skipped: %s", seen_reasons)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        m2p: tuple[int, ...] | None = None
        if num_devices == 16:
            try:
                m2p = mesh_to_phys_chip_from_device_ids(ids)
            except ValueError as exc:
                logger.warning(
                    "ERGO_SP_HIERRS_TC_16=1 skipped: invalid chip-paired mesh ids %s (%s)",
                    ids,
                    exc,
                )
                return False
        elif list(ids) != sorted(ids):
            logger.warning("ERGO_SP_HIERRS_TC=1 skipped: unsorted mesh ids %s", ids)
            return False

        tp_ranks = tuple(int(r) for r in tp.ranks)
        order_t = tuple(int(r) for r in order)
        fp8_mode = _sp_hierrs_fp8_mode()
        fp8_scale = _sp_hierrs_fp8_scale()

        def _get_or_build(fp8_flag: bool) -> Any:
            cache_key = (
                tp_ranks,
                order_t,
                ids,
                fp8_flag,
                fp8_scale if fp8_flag else 0.0,
            )
            cached_op = _SP_HIERRS_OP_CACHE.get(cache_key)
            if cached_op is not None:
                return cached_op
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            local_fn = self.make_local_fn(
                order_t,
                EP_AXIS_NAME,
                mesh_to_phys_chip=m2p,
                fp8_comm=fp8_flag,
                fp8_static_scale=fp8_scale,
            )

            def _fn(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )(x)

            op_name = (
                "pallas::ergo_sp_hierrs_tc_16"
                if num_devices == 16
                else "pallas::ergo_sp_hierrs_tc"
            )
            if fp8_flag:
                op_name = f"{op_name}_fp8"
            built_op = pallas.jax_op(
                op_name,
                _fn,
                mesh=mesh,
                input_partition_specs=(spec,),
                output_partition_specs=(spec,),
            )
            built_op.register_fake(
                lambda x: x.new_empty((x.shape[0] // num_devices, x.shape[1]))
            )
            _SP_HIERRS_OP_CACHE[cache_key] = built_op
            return built_op

        if fp8_mode == "all":
            self._op = _get_or_build(True)
            self._op_routed = None
        elif fp8_mode == "routed":
            self._op = _get_or_build(False)
            self._op_routed = _get_or_build(True)
        else:
            self._op = _get_or_build(False)
            self._op_routed = None
        self._num_devices = num_devices
        self.armed = True
        if num_devices == 16:
            logger.info_once(
                "ERGO_SP_HIERRS_TC_16 armed: 16c TPU v7x 3D kernel_stream_16 "
                "(order=%s, m2p=%s, fp8_mode=%s, fp8_scale=%.1f)",
                order_t,
                m2p,
                fp8_mode,
                fp8_scale,
            )
        else:
            logger.info_once(
                "ERGO_SP_HIERRS_TC armed: 8c TPU v7x split-H hierrs_tc stream "
                "(order=%s, fp8_mode=%s, fp8_scale=%.1f)",
                order_t,
                fp8_mode,
                fp8_scale,
            )
        return True

    def __call__(self, x: torch.Tensor, *, routed: bool = False) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_reduce_scatter

        x_c = x.contiguous()
        op = self._op_routed if (routed and self._op_routed is not None) else self._op
        if (
            not self.armed
            or op is None
            or x_c.device.type != "tpu"
            or not self.is_eligible(x_c, num_devices=self._num_devices)
        ):
            return tensor_model_parallel_reduce_scatter(x_c, 0)
        return op(x_c)


_EP_DIRECT_WRITE_OP_CACHE: dict[tuple[Any, ...], Any] = {}
_DIRECT_WRITE_MAX_M_PAD = 65536


class ErgoEPDirectWriteCombine:
    """Opt-in post-GMM direct-write EP combine for Ergo SP prefill (Stage A P-GMM-RS).

    Gated strictly behind ``ERGO_PREFILL_GMM_FUSED_RS=1`` (default off), with
    optional lossy per-row E4M3FN + FP32-scale wire behind
    ``ERGO_PREFILL_GMM_FUSED_RS_FP8=1`` (default off).

    Replaces BOTH SparseCore ``ragged_gather_reduce`` AND the routed MoE
    ``reduce_scatter`` on SP prefill by DMA-ing each valid local sorted row
    straight from HBM into the destination owner rank's ``[T_sp * top_k, H]``
    landing buffer, followed by an in-``shard_map`` FP32 top-k weighted sum.
    """

    def __init__(self) -> None:
        self.armed = False
        self._op: Any = None
        self._num_devices = 8
        self._fp8_wire = False

    @property
    def num_devices(self) -> int:
        return self._num_devices

    @property
    def fp8_wire(self) -> bool:
        return self._fp8_wire

    @staticmethod
    def is_eligible(x_full: torch.Tensor, top_k: int, num_devices: int) -> bool:
        from vllm_torchtpu.compilation import shape_variants

        if x_full.ndim != 2 or x_full.dtype != torch.bfloat16:
            return False
        if x_full.device.type != "tpu":
            return False
        hidden = x_full.shape[1]
        if (
            not isinstance(hidden, int)
            or hidden <= 0
            or hidden % 128 != 0
            or (hidden // 128) % 32 != 0
        ):
            return False
        if (
            torch.compiler.is_compiling()
            and not shape_variants.can_branch_on_token_count()
        ):
            return False
        rows = x_full.shape[0]
        return bool(
            rows >= num_devices
            and rows % num_devices == 0
            and rows * top_k <= _DIRECT_WRITE_MAX_M_PAD
        )

    @staticmethod
    def make_local_fn(
        order: tuple[int, ...],
        axis_name: str,
        *,
        fp8_wire: bool = False,
    ):
        from vllm_torchtpu.kernels.megablox.ergo_gmm_fused_rs import (
            ergo_ep_direct_write_combine_local,
        )

        order_t = tuple(int(r) for r in order)

        def _local(
            sorted_rows: jax.Array,
            route_ids: jax.Array,
            local_count: jax.Array,
            weights_sp: jax.Array,
        ) -> jax.Array:
            return ergo_ep_direct_write_combine_local(
                sorted_rows,
                route_ids,
                local_count,
                weights_sp,
                axis_name=axis_name,
                order=order_t,
                fp8_wire=fp8_wire,
            )

        return _local

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_ep_direct_write_combine_*`` op. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.chip_topology import get_chip_topology
        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
            supports_chip_topology,
            supports_num_devices,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif not supports_num_devices(int(tp.world_size), allow_16=True):
            reason = f"TP world_size={tp.world_size} unsupported"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        else:
            topo = get_chip_topology()
            if topo is None:
                reason = "chip topology unknown"
            elif not supports_chip_topology(
                topo.num_chips, topo.cores_per_chip, allow_16=True
            ):
                reason = (
                    f"topology {topo.num_chips}x{topo.cores_per_chip} unsupported"
                )
            else:
                from jax.experimental.pallas import tpu as pltpu

                chip = pltpu.get_tpu_info().chip_version
                if chip != pltpu.ChipVersion.TPU_7X:
                    reason = f"chip version {chip} != TPU_7X"

        seen_reasons: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen_reasons, reason, group=tp.cpu_group)
        if any(r is not None for r in seen_reasons):
            logger.info("ERGO_PREFILL_GMM_FUSED_RS skipped: %s", seen_reasons)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        tp_ranks = tuple(int(r) for r in tp.ranks)
        order_t = tuple(int(r) for r in order)
        fp8_wire = os.environ.get(
            "ERGO_PREFILL_GMM_FUSED_RS_FP8", "0"
        ).strip().lower() not in ("", "0", "false", "no", "off")

        cache_key = (tp_ranks, order_t, ids, fp8_wire)
        op = _EP_DIRECT_WRITE_OP_CACHE.get(cache_key)
        if op is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec_2d = P(EP_AXIS_NAME, None)
            spec_1d = P(EP_AXIS_NAME)
            in_specs = (spec_2d, spec_1d, spec_1d, spec_2d)
            local_fn = self.make_local_fn(
                order_t, EP_AXIS_NAME, fp8_wire=fp8_wire
            )

            def _fn(
                sorted_rows: jax.Array,
                route_ids: jax.Array,
                local_count: jax.Array,
                weights_sp: jax.Array,
            ) -> jax.Array:
                return jax.shard_map(
                    local_fn,
                    mesh=mesh,
                    in_specs=in_specs,
                    out_specs=spec_2d,
                    check_vma=False,
                )(sorted_rows, route_ids, local_count, weights_sp)

            op_name = (
                f"pallas::ergo_ep_direct_write_combine_{num_devices}c"
                f"{'_fp8' if fp8_wire else '_bf16'}"
            )
            op = pallas.jax_op(
                op_name,
                _fn,
                mesh=mesh,
                input_partition_specs=in_specs,
                output_partition_specs=(spec_2d,),
            )
            op.register_fake(
                lambda sorted_rows, route_ids, local_count, weights_sp: sorted_rows.new_empty(
                    (weights_sp.shape[0], sorted_rows.shape[1])
                )
            )
            _EP_DIRECT_WRITE_OP_CACHE[cache_key] = op

        self._op = op
        self._num_devices = num_devices
        self._fp8_wire = fp8_wire
        self.armed = True
        logger.info_once(
            "ERGO_PREFILL_GMM_FUSED_RS armed: %dc TPU v7x direct-write combine "
            "(wire=%s, order=%s)",
            num_devices,
            "fp8_e4m3fn" if fp8_wire else "bf16",
            order_t,
        )
        return True

    def __call__(
        self,
        sorted_rows: torch.Tensor,
        route_ids: torch.Tensor,
        local_count: torch.Tensor,
        weights_sp: torch.Tensor,
    ) -> torch.Tensor:
        assert self.armed and self._op is not None
        return self._op(
            sorted_rows.contiguous(),
            route_ids.contiguous(),
            local_count.contiguous(),
            weights_sp.contiguous(),
        )


_SP_ULYSSES_OP_CACHE: dict[tuple[Any, ...], Any] = {}


def sp_ulysses_wo_enabled() -> bool:
    """``ERGO_PREFILL_ULYSSES_WO`` (default off), read at model init."""
    return os.environ.get("ERGO_PREFILL_ULYSSES_WO", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def sp_replicated_shared_enabled() -> bool:
    """``ERGO_PREFILL_REPLICATED_SHARED`` (default off), read at model init.

    Replicates ``shared_up_proj`` and ``shared_down_proj`` on SP prefill so each
    rank runs the shared expert directly on its token shard ``x_sp [T/TP, H]``
    with zero ``shared_partial`` reduce-scatter and 16x smaller activations.
    """
    return os.environ.get("ERGO_PREFILL_REPLICATED_SHARED", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


class ErgoSPUlyssesA2A:
    """Opt-in P-ULYSSES-wo head->token all-to-all for Ergo SP prefill.

    Gated behind ``ERGO_PREFILL_ULYSSES_WO=1`` (default off). Turns the
    head-sharded attention output ``[T, num_heads * head_dim / N]`` into this
    rank's token shard with every head ``[T / N, num_heads * head_dim]`` (column
    blocks in TP-rank order), so a replicated ``wo`` replaces RowParallel ``wo``
    + reduce-scatter. Token ownership matches ``ErgoSPHierReduceScatter``.
    """

    def __init__(self) -> None:
        self.armed = False
        self._op: Any = None
        self._num_devices = 8

    @property
    def num_devices(self) -> int:
        return self._num_devices

    def is_eligible(self, x: torch.Tensor) -> bool:
        from vllm_torchtpu.compilation import shape_variants

        if not self.armed or x.ndim != 2 or x.dtype != torch.bfloat16:
            return False
        if x.device.type != "tpu":
            return False
        if torch.compiler.is_compiling() and not shape_variants.can_branch_on_token_count():
            return False
        rows = x.shape[0]
        return bool(rows >= self._num_devices and rows % self._num_devices == 0)

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_ulysses_a2a_*``. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.ulysses_a2a import (
            make_ulysses_heads_to_tokens,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif int(tp.world_size) not in (8, 16):
            reason = f"TP world_size={tp.world_size} not in (8, 16)"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        seen: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen, reason, group=tp.cpu_group)
        if any(r is not None for r in seen):
            logger.info("ERGO_PREFILL_ULYSSES_WO skipped: %s", seen)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        num_devices = len(ids)
        order_t = tuple(int(r) for r in order)
        cache_key = (tuple(int(r) for r in tp.ranks), order_t, ids)
        op = _SP_ULYSSES_OP_CACHE.get(cache_key)
        if op is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            local_fn = make_ulysses_heads_to_tokens(order_t, EP_AXIS_NAME)

            def _fn(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
                )(x)

            op = pallas.jax_op(
                f"pallas::ergo_sp_ulysses_a2a_{num_devices}c",
                _fn,
                mesh=mesh,
                input_partition_specs=(spec,),
                output_partition_specs=(spec,),
            )
            op.register_fake(
                lambda x: x.new_empty(
                    (x.shape[0] // num_devices, x.shape[1] * num_devices)
                )
            )
            _SP_ULYSSES_OP_CACHE[cache_key] = op
        self._op = op
        self._num_devices = num_devices
        self.armed = True
        logger.info_once(
            "ERGO_PREFILL_ULYSSES_WO armed: %dc head->token all-to-all (order=%s)",
            num_devices,
            order_t,
        )
        return True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert self.armed and self._op is not None
        return self._op(x.contiguous())


_SP_HIERAG_OP_CACHE: dict[tuple[Any, ...], dict[torch.dtype, Any]] = {}


class ErgoSPHierAllGather:
    """Opt-in 0-ULP bit-exact 16-core 3D VMEM streaming All-Gather for SP prefill.

    Gated strictly behind ``ERGO_SP_HIERAG_TC_16=1`` (default OFF). Replaces
    XLA ``all_gather`` on 16-device ``2x2x2`` TPU v7x meshes for both BF16 MoE
    SP gathers (``[T/16, 8192] -> [T, 8192]``) and U8/FP8 attention/dense-MLP
    SP gathers, using ``kernel_ag_stream_16`` with exact physical ``m2p`` 1-hop
    ICI routing and zero external padding. Falls back to XLA ``all_gather`` for
    ineligible shapes (e.g. ``[T/16, 1]`` FP8 row scales or ``T < 512``).
    """

    def __init__(self) -> None:
        self.armed = False
        self._op_bf16: Any = None
        self._op_u8: Any = None
        self._op_fp8: Any = None
        self._num_devices = 16

    @staticmethod
    def is_eligible(x: torch.Tensor) -> bool:
        """Whether ``x`` can use 16-core ``kernel_ag_stream_16``."""
        from vllm_torchtpu.compilation import shape_variants

        if x.ndim != 2 or x.dtype not in (
            torch.bfloat16,
            torch.uint8,
            torch.float8_e4m3fn,
        ):
            return False
        hidden = int(x.shape[1])
        if not _sp_hierrs_16_hidden_fits(hidden):
            return False
        if (
            torch.compiler.is_compiling()
            and not shape_variants.can_branch_on_token_count()
        ):
            return False
        chunk_rows = x.shape[0]
        return bool(chunk_rows >= 32 and chunk_rows % 8 == 0)

    @staticmethod
    def make_local_fn(
        order: tuple[int, ...],
        axis_name: str,
        mesh_to_phys_chip: tuple[int, ...] | None = None,
    ):
        """Build the ``shard_map`` local body for 16-core 3D streaming AG."""
        import jax.numpy as jnp

        from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_16 import (
            all_gather_stream_16_local,
            supports_ag_stream_16,
        )

        order_t = tuple(int(r) for r in order)
        num_devices = len(order_t)
        assert num_devices == 16, f"Expected 16 devices, got {num_devices}"
        order_id = tuple(range(16))

        def _local_16(part: jax.Array) -> jax.Array:
            chunk_rows, hidden = part.shape
            itemsize = part.dtype.itemsize
            if supports_ag_stream_16(chunk_rows, hidden, itemsize):
                return all_gather_stream_16_local(
                    part,
                    axis_name=axis_name,
                    order=order_t,
                    mesh_to_phys_chip=mesh_to_phys_chip,
                )
            out = jax.lax.all_gather(part, axis_name, axis=0, tiled=True)
            if order_t != order_id:
                inv = [0] * 16
                for src_m, dst_b in enumerate(order_t):
                    inv[dst_b] = src_m
                out = out.reshape(16, chunk_rows, hidden)[
                    jnp.asarray(inv)
                ].reshape(16 * chunk_rows, hidden)
            return out

        return _local_16

    def arm(self, device: torch.device) -> bool:
        """Build/reuse ``pallas::ergo_sp_hierag_tc_16_*`` ops. Collective over TP."""
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm.distributed import parallel_state

        from vllm_torchtpu.distributed.chip_topology import get_chip_topology
        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_rank_order,
            get_ep_group,
        )
        from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
            mesh_to_phys_chip_from_device_ids,
        )
        from vllm_torchtpu.logger import init_logger

        logger = init_logger(__name__)
        tp = parallel_state.get_tp_group()
        dp = parallel_state.get_dp_group()
        ep = get_ep_group()
        reason: str | None = None
        if int(dp.world_size) != 1:
            reason = f"DP world_size={dp.world_size} != 1"
        elif ep is None:
            reason = "expert parallelism is off"
        elif int(tp.world_size) != 16:
            reason = f"TP world_size={tp.world_size} != 16"
        elif tuple(int(r) for r in tp.ranks) != tuple(int(r) for r in ep.ranks):
            reason = "TP ranks differ from EP ranks"
        elif int(tp.world_size) != int(torch.distributed.get_world_size()):
            reason = "TP/EP group does not span world"
        else:
            topo = get_chip_topology()
            if topo is None:
                reason = "chip topology unknown"
            elif not (topo.num_chips == 8 and topo.cores_per_chip == 2):
                reason = (
                    f"topology {topo.num_chips}x{topo.cores_per_chip} != 8x2"
                )
            else:
                from jax.experimental.pallas import tpu as pltpu

                chip = pltpu.get_tpu_info().chip_version
                if chip != pltpu.ChipVersion.TPU_7X:
                    reason = f"chip version {chip} != TPU_7X"

        seen_reasons: list[str | None] = [None] * int(tp.world_size)
        torch.distributed.all_gather_object(seen_reasons, reason, group=tp.cpu_group)
        if any(r is not None for r in seen_reasons):
            logger.info("ERGO_SP_HIERAG_TC_16 skipped: %s", seen_reasons)
            return False

        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        assert mesh is not None and order is not None
        ids = tuple(int(d.id) for d in mesh.devices.flat)
        if len(ids) != 16:
            logger.warning("ERGO_SP_HIERAG_TC_16 skipped: mesh len %d != 16", len(ids))
            return False
        try:
            m2p = mesh_to_phys_chip_from_device_ids(ids)
        except ValueError as exc:
            logger.warning(
                "ERGO_SP_HIERAG_TC_16=1 skipped: invalid chip-paired mesh ids %s (%s)",
                ids,
                exc,
            )
            return False

        tp_ranks = tuple(int(r) for r in tp.ranks)
        order_t = tuple(int(r) for r in order)
        cache_key = (tp_ranks, order_t, ids)
        ops = _SP_HIERAG_OP_CACHE.get(cache_key)
        if ops is None:
            from jax.sharding import PartitionSpec as P
            from torch_tpu._internal import pallas

            spec = P(EP_AXIS_NAME, None)
            local_fn = self.make_local_fn(
                order_t, EP_AXIS_NAME, mesh_to_phys_chip=m2p
            )

            def _fn(x: jax.Array) -> jax.Array:
                return jax.shard_map(
                    local_fn,
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                    check_vma=False,
                )(x)

            ops = {}
            for dt, suffix in (
                (torch.bfloat16, "bf16"),
                (torch.uint8, "u8"),
                (torch.float8_e4m3fn, "fp8"),
            ):
                op = pallas.jax_op(
                    f"pallas::ergo_sp_hierag_tc_16_{suffix}",
                    _fn,
                    mesh=mesh,
                    input_partition_specs=(spec,),
                    output_partition_specs=(spec,),
                )
                op.register_fake(
                    lambda x: x.new_empty((x.shape[0] * 16, x.shape[1]))
                )
                ops[dt] = op
            _SP_HIERAG_OP_CACHE[cache_key] = ops

        self._op_bf16 = ops[torch.bfloat16]
        self._op_u8 = ops[torch.uint8]
        self._op_fp8 = ops[torch.float8_e4m3fn]
        self.armed = True
        logger.info_once(
            "ERGO_SP_HIERAG_TC_16 armed: 16c TPU v7x 3D kernel_ag_stream_16 "
            "(order=%s, m2p=%s)",
            order_t,
            m2p,
        )
        return True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_gather

        x_c = x.contiguous()
        if x_c.dtype == torch.bfloat16:
            op = self._op_bf16
        elif x_c.dtype == torch.uint8:
            op = self._op_u8
        elif x_c.dtype == torch.float8_e4m3fn:
            op = self._op_fp8
        else:
            op = None
        if (
            not self.armed
            or op is None
            or x_c.device.type != "tpu"
            or not self.is_eligible(x_c)
        ):
            return tensor_model_parallel_all_gather(x_c, 0)
        return op(x_c)


class ErgoEPRaggedA2AMoE:
    """Optional sequence-parallel ``EP`` ``ragged_all_to_all`` MoE bridge.

    Replaces DP ``all_gather`` + DP ``reduce_scatter`` + TP ``all_reduce`` for
    large prefill/high-concurrency buckets (``T_local >= min_tokens``), cutting
    ``DP=16 x TP=2`` ICI bytes by 3.87x in BF16 (``fp8_mode=0``). Optional
    ``ERGO_EP_RAGGED_A2A_FP8=1`` adds block-128 E4M3 dispatch (-24% total bytes);
    ``=2`` adds E4M3 dispatch + combine (-48.5% total bytes). Gated behind
    ``ERGO_EP_RAGGED_A2A=1`` (default off).
    """

    def __init__(
        self,
        eps: float,
        min_tokens: int = 64,
        cap_factor: int = 8,
        fp8_mode: int = 0,
        chunks: int = 1,
        ep_num_replicas: int = 1,
    ) -> None:
        self.eps = float(eps)
        self.min_tokens = min_tokens
        self.cap_factor = cap_factor
        self.fp8_mode = int(fp8_mode)
        self.chunks = max(1, int(chunks))
        self.ep_num_replicas = max(1, int(ep_num_replicas))
        self.armed = False
        self._op_scaled: Any = None
        self._op_scaled_fp8: Any = None
        self._op_with_shared: Any = None
        self._op_with_shared_fp8: Any = None
        self._op_sp_scaled: Any = None
        self._op_sp_scaled_fp8: Any = None
        self._op_unscaled: Any = None

    def arm(self, device: torch.device) -> bool:
        if self.armed or device.type != "tpu":
            return self.armed
        if not torch.distributed.is_initialized():
            return False

        from vllm_torchtpu.distributed.ep_mesh import (
            EP_AXIS_NAME,
            build_ep_mesh,
            ep_mesh_index,
            ep_rank_order,
            ep_token_replica_groups,
            get_ep_group,
        )
        from vllm_torchtpu.layers.core.fused_moe_gmm import (
            ergo_ep_ragged_a2a_moe_body,
            ergo_ep_ragged_a2a_moe_body_tbo2,
            fused_moe_func,
            resolve_onehot_permute_threshold,
        )

        ep = get_ep_group()
        if ep is None or int(ep.world_size) <= 1:
            return False
        mesh = build_ep_mesh()
        order = ep_rank_order()
        mesh_index = ep_mesh_index()
        if mesh is None or order is None or mesh_index is None:
            return False
        ep_size = len(order)
        ep_to_mesh = [0] * ep_size
        for m_idx, ep_r in enumerate(order):
            ep_to_mesh[ep_r] = m_idx
        ep_to_mesh_t = tuple(ep_to_mesh)

        # TP groups in mesh coordinates; DP groups hold the ranks that share a
        # TP position (one token replica per DP rank).
        tp_groups = ep_token_replica_groups(is_sequence_parallel=False)
        tp_size = len(tp_groups[0]) if tp_groups else 1
        dp_size = len(tp_groups) if tp_groups else ep_size
        tp_groups_list = [list(g) for g in tp_groups]
        dp_groups_list = [[g[p] for g in tp_groups] for p in range(tp_size)]
        my_tp_pos = 0
        my_dp_pos = 0
        for gi, group in enumerate(tp_groups):
            if mesh_index in group:
                my_tp_pos = group.index(mesh_index)
                my_dp_pos = gi
        # Per-rank scalars travel as a sharded [1, 3] input rather than
        # lax.axis_index, which the TorchTPU SPMD partitioner rejects.
        self._meta = torch.tensor(
            [[my_tp_pos, my_dp_pos, int(order[mesh_index])]],
            dtype=torch.int32,
            device=device,
        )

        import jax.numpy as jnp
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal import pallas

        spec = P(EP_AXIS_NAME)
        eps = self.eps
        cap_factor = self.cap_factor
        min_tokens = self.min_tokens
        fp8_mode = self.fp8_mode
        a2a_chunks = self.chunks
        ep_num_replicas = self.ep_num_replicas
        onehot_threshold = resolve_onehot_permute_threshold()

        pack_dp_ag = os.environ.get(
            "ERGO_EP_RAGGED_A2A_PACK_DP_AG", "1"
        ).strip().lower() not in ("", "0", "false", "no", "off")
        pack_shared = (
            tp_size > 1
            and os.environ.get("ERGO_EP_RAGGED_A2A_PACK_SHARED", "1")
            .strip()
            .lower()
            not in ("", "0", "false", "no", "off")
        )

        def _dp_all_gather_inputs(x, w, ids):
            if dp_size <= 1:
                return x, w, ids
            if pack_dp_ag and x.dtype == jnp.bfloat16:
                hidden = x.shape[1]
                top_k = ids.shape[1]
                w_f32 = w.astype(jnp.float32)
                w0 = w_f32.astype(jnp.bfloat16)
                rem1 = w_f32 - w0.astype(jnp.float32)
                w1 = rem1.astype(jnp.bfloat16)
                w2 = (rem1 - w1.astype(jnp.float32)).astype(jnp.bfloat16)
                ids_i32 = ids.astype(jnp.int32)
                id_lo = (ids_i32 & 255).astype(jnp.bfloat16)
                id_hi = ((ids_i32 >> 8) & 255).astype(jnp.bfloat16)
                packed = jnp.concatenate([x, w0, w1, w2, id_lo, id_hi], axis=1)
                gathered = jax.lax.all_gather(
                    packed,
                    EP_AXIS_NAME,
                    axis=0,
                    tiled=True,
                    axis_index_groups=dp_groups_list,
                )
                x_dp = gathered[:, :hidden]
                gw0 = gathered[:, hidden : hidden + top_k].astype(jnp.float32)
                gw1 = gathered[:, hidden + top_k : hidden + 2 * top_k].astype(
                    jnp.float32
                )
                gw2 = gathered[:, hidden + 2 * top_k : hidden + 3 * top_k].astype(
                    jnp.float32
                )
                w_dp = gw0 + gw1 + gw2
                glo = gathered[:, hidden + 3 * top_k : hidden + 4 * top_k].astype(
                    jnp.int32
                )
                ghi = gathered[:, hidden + 4 * top_k : hidden + 5 * top_k].astype(
                    jnp.int32
                )
                ids_dp = ((ghi * 256 + glo) << 16) >> 16
                return x_dp, w_dp, ids_dp
            return tuple(
                jax.lax.all_gather(
                    a,
                    EP_AXIS_NAME,
                    axis=0,
                    tiled=True,
                    axis_index_groups=dp_groups_list,
                )
                for a in (x, w, ids)
            )

        def _small_bucket(
            x,
            w,
            ids,
            w1,
            w2,
            w1_scale,
            w2_scale,
            norm_scale,
            meta,
            shared_partial=None,
        ):
            # T_local < min_tokens: gather this rank's DP tokens (packed into
            # one BF16 collective when enabled), run local experts (VMEM MoE /
            # gmm_v2 via fused_moe_func), and sum over EP. When shared_partial
            # is supplied, pack it with the routed partial into ONE TP psum
            # (-63 TP all-reduces/step on decode!).
            t_orig, hidden = x.shape
            x_dp, w_dp, ids_dp = _dp_all_gather_inputs(x, w, ids)
            n_prim = w1.shape[0] // ep_num_replicas
            experts_start = meta[0, 2] * n_prim
            part = fused_moe_func(
                x_dp, w1, w2, w1_scale, w2_scale, None, None, w_dp, ids_dp,
                experts_start=experts_start,
                expert_output_norm_scale=norm_scale,
                topk=ids.shape[1],
                activation="relu2_no_mul",
                use_ep=True,
                use_sparse_core=True,
                onehot_moe_permute_threshold=onehot_threshold,
                topk_weights_float32=True,
                expert_output_norm_eps=eps,
                ep_num_replicas=ep_num_replicas,
                ep_size=ep_size,
            ).astype(x.dtype)
            if dp_size > 1 and t_orig > 4:
                reduced = jax.lax.psum_scatter(
                    part,
                    EP_AXIS_NAME,
                    scatter_dimension=0,
                    tiled=True,
                    axis_index_groups=dp_groups_list,
                )
                if shared_partial is not None:
                    packed = jnp.concatenate(
                        [reduced, shared_partial.astype(x.dtype)], axis=0
                    )
                    if tp_size > 1:
                        return jax.lax.psum(
                            packed, EP_AXIS_NAME, axis_index_groups=tp_groups_list
                        )
                    return packed
                if tp_size > 1:
                    reduced = jax.lax.psum(
                        reduced, EP_AXIS_NAME, axis_index_groups=tp_groups_list
                    )
                return reduced
            if dp_size == 1 and shared_partial is not None:
                # TP == EP: routed and shared_partial sum over the exact same
                # EP_AXIS_NAME, so one packed psum replaces two full ARs.
                packed = jnp.concatenate(
                    [part, shared_partial.astype(x.dtype)], axis=0
                )
                return jax.lax.psum(packed, EP_AXIS_NAME)
            total = jax.lax.psum(part, EP_AXIS_NAME)
            if dp_size > 1:
                routed = jax.lax.dynamic_slice(
                    total, (meta[0, 1] * t_orig, 0), (t_orig, hidden)
                )
            else:
                routed = total
            if shared_partial is not None:
                shared = shared_partial.astype(x.dtype)
                if tp_size > 1:
                    shared = jax.lax.psum(
                        shared, EP_AXIS_NAME, axis_index_groups=tp_groups_list
                    )
                return jnp.concatenate([routed, shared], axis=0)
            return routed

        def _body_scaled(
            x: jax.Array,
            w: jax.Array,
            ids: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            norm_scale: jax.Array,
            meta: jax.Array,
        ) -> jax.Array:
            # Bucket dispatch, SP slicing, odd-T padding and the TP gather all
            # happen here with a concrete T per compile bucket, so Dynamo
            # traces one uniform FX graph for every compile size.
            t_orig, hidden = x.shape
            top_k = ids.shape[1]
            if t_orig < min_tokens:
                return _small_bucket(
                    x, w, ids, w1, w2, w1_scale, w2_scale, norm_scale, meta
                )
            if tp_size > 1:
                rem = (-t_orig) % tp_size
                if rem > 0:
                    x_pad = jnp.pad(x, ((0, rem), (0, 0)))
                    w_pad = jnp.pad(w, ((0, rem), (0, 0)))
                    ids_pad = jnp.pad(ids, ((0, rem), (0, 0)))
                else:
                    x_pad, w_pad, ids_pad = x, w, ids
                t_sp = (t_orig + rem) // tp_size
                start = meta[0, 0] * t_sp
                x_sp = jax.lax.dynamic_slice(x_pad, (start, 0), (t_sp, hidden))
                w_sp = jax.lax.dynamic_slice(w_pad, (start, 0), (t_sp, top_k))
                ids_sp = jax.lax.dynamic_slice(ids_pad, (start, 0), (t_sp, top_k))
            else:
                x_sp, w_sp, ids_sp = x, w, ids

            t_sp_cur = x_sp.shape[0]
            use_tbo2 = (
                a2a_chunks == 2
                and t_sp_cur >= 256
                and t_sp_cur % 2 == 0
                and os.environ.get("ERGO_EP_RAGGED_A2A_TBO2", "1").strip().lower()
                not in ("", "0", "false", "no", "off")
            )
            if use_tbo2:
                routed_sp = ergo_ep_ragged_a2a_moe_body_tbo2(
                    x_sp,
                    w_sp,
                    ids_sp,
                    w1,
                    w2,
                    w1_scale,
                    w2_scale,
                    norm_scale,
                    axis_name=EP_AXIS_NAME,
                    ep_size=ep_size,
                    ep_to_mesh=ep_to_mesh_t,
                    eps=eps,
                    cap_factor=cap_factor,
                    fp8_mode=fp8_mode,
                    ep_num_replicas=ep_num_replicas,
                    my_ep_rank=meta[0, 2],
                )
            elif (
                a2a_chunks > 1
                and t_sp_cur >= a2a_chunks * 128
                and t_sp_cur % a2a_chunks == 0
            ):
                # Multi-wave ping-pong microbatching: lets XLA overlap wave i+1
                # async dispatch and wave i-1 combine with wave i's gmm_v2,
                # while cutting peak recv_x activation HBM by a2a_chunks.
                cs = t_sp_cur // a2a_chunks
                routed_sp = jnp.concatenate(
                    [
                        ergo_ep_ragged_a2a_moe_body(
                            x_sp[c * cs : (c + 1) * cs],
                            w_sp[c * cs : (c + 1) * cs],
                            ids_sp[c * cs : (c + 1) * cs],
                            w1,
                            w2,
                            w1_scale,
                            w2_scale,
                            norm_scale,
                            axis_name=EP_AXIS_NAME,
                            ep_size=ep_size,
                            ep_to_mesh=ep_to_mesh_t,
                            eps=eps,
                            cap_factor=cap_factor,
                            fp8_mode=fp8_mode,
                            ep_num_replicas=ep_num_replicas,
                            my_ep_rank=meta[0, 2],
                        )
                        for c in range(a2a_chunks)
                    ],
                    axis=0,
                )
            else:
                routed_sp = ergo_ep_ragged_a2a_moe_body(
                    x_sp,
                    w_sp,
                    ids_sp,
                    w1,
                    w2,
                    w1_scale,
                    w2_scale,
                    norm_scale,
                    axis_name=EP_AXIS_NAME,
                    ep_size=ep_size,
                    ep_to_mesh=ep_to_mesh_t,
                    eps=eps,
                    cap_factor=cap_factor,
                    fp8_mode=fp8_mode,
                    ep_num_replicas=ep_num_replicas,
                    my_ep_rank=meta[0, 2],
                )
            if tp_size > 1:
                routed_pad = jax.lax.all_gather(
                    routed_sp,
                    axis_name=EP_AXIS_NAME,
                    axis=0,
                    tiled=True,
                    axis_index_groups=tp_groups_list,
                )
                return routed_pad[:t_orig]
            return routed_sp

        in_specs = (spec,) * 9
        sharded_scaled = jax.shard_map(
            _body_scaled,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=spec,
            check_vma=False,
        )

        def _fn_scaled(
            x: jax.Array,
            w: jax.Array,
            ids: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_scale: jax.Array,
            w2_scale: jax.Array,
            norm_scale: jax.Array,
            meta: jax.Array,
        ) -> jax.Array:
            args = (x, w, ids, w1, w2, w1_scale, w2_scale, norm_scale, meta)
            return sharded_scaled(
                *(jax.device_put(a, NamedSharding(mesh, spec)) for a in args)
            )

        sm_tag = (
            "_sm1"
            if ep_num_replicas == 2
            and ep_size % 2 == 0
            and os.environ.get("ERGO_EP_SUBMESH_R2", "0").strip().lower()
            not in ("", "0", "false", "no", "off")
            else ""
        )
        tbo_tag = (
            "_tbo2"
            if a2a_chunks == 2
            and os.environ.get("ERGO_EP_RAGGED_A2A_TBO2", "1").strip().lower()
            not in ("", "0", "false", "no", "off")
            else ""
        )
        uw0_tag = (
            "_uw0"
            if os.environ.get("ERGO_EP_RAGGED_A2A_UNROLL_W0", "0").strip().lower()
            not in ("", "0", "false", "no", "off")
            else ""
        )
        pdag_tag = "_pdag" if pack_dp_ag else ""
        base_name = (
            f"pallas::ergo_ep_ragged_a2a_ep{ep_size}_tp{tp_size}_cf{cap_factor}"
            f"_mt{min_tokens}_fp8m{fp8_mode}_ch{a2a_chunks}_r{ep_num_replicas}"
            f"{sm_tag}{tbo_tag}{uw0_tag}{pdag_tag}"
        )
        op_scaled = pallas.jax_op(
            base_name,
            _fn_scaled,
            mesh=mesh,
            input_partition_specs=in_specs,
            output_partition_specs=spec,
        )
        op_scaled.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
        self._op_scaled = op_scaled
        # Distinct op symbol for E4M3 FP8 weights so partial-layer promotion
        # (ERGO_MXFP4_PROMOTE_FP8_LAYERS) can mix FP8 and FP4 layers safely.
        op_scaled_fp8 = pallas.jax_op(
            f"{base_name}_wfp8",
            _fn_scaled,
            mesh=mesh,
            input_partition_specs=in_specs,
            output_partition_specs=spec,
        )
        op_scaled_fp8.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
        self._op_scaled_fp8 = op_scaled_fp8

        if pack_shared:
            def _body_with_shared(
                x: jax.Array,
                w: jax.Array,
                ids: jax.Array,
                shared_partial: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
                w1_scale: jax.Array,
                w2_scale: jax.Array,
                norm_scale: jax.Array,
                meta: jax.Array,
            ) -> jax.Array:
                t_orig = x.shape[0]
                if t_orig < min_tokens:
                    return _small_bucket(
                        x,
                        w,
                        ids,
                        w1,
                        w2,
                        w1_scale,
                        w2_scale,
                        norm_scale,
                        meta,
                        shared_partial=shared_partial,
                    )
                # Large-T RAGGED_A2A path: run shared TP psum inside the same
                # shard_map HLO so XLA overlaps it with MoE gmm_v2.
                shared = jax.lax.psum(
                    shared_partial.astype(x.dtype),
                    EP_AXIS_NAME,
                    axis_index_groups=tp_groups_list,
                )
                routed = _body_scaled(
                    x, w, ids, w1, w2, w1_scale, w2_scale, norm_scale, meta
                )
                return jnp.concatenate([routed, shared], axis=0)

            in_specs_sh = (spec,) * 10
            sharded_with_shared = jax.shard_map(
                _body_with_shared,
                mesh=mesh,
                in_specs=in_specs_sh,
                out_specs=spec,
                check_vma=False,
            )

            def _fn_with_shared(
                x: jax.Array,
                w: jax.Array,
                ids: jax.Array,
                shared_partial: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
                w1_scale: jax.Array,
                w2_scale: jax.Array,
                norm_scale: jax.Array,
                meta: jax.Array,
            ) -> jax.Array:
                args = (
                    x,
                    w,
                    ids,
                    shared_partial,
                    w1,
                    w2,
                    w1_scale,
                    w2_scale,
                    norm_scale,
                    meta,
                )
                return sharded_with_shared(
                    *(jax.device_put(a, NamedSharding(mesh, spec)) for a in args)
                )

            op_sh = pallas.jax_op(
                f"{base_name}_sh",
                _fn_with_shared,
                mesh=mesh,
                input_partition_specs=in_specs_sh,
                output_partition_specs=spec,
            )
            op_sh.register_fake(
                lambda x, *args, **kwargs: x.new_empty((x.shape[0] * 2, x.shape[1]))
            )
            self._op_with_shared = op_sh
            op_sh_fp8 = pallas.jax_op(
                f"{base_name}_sh_wfp8",
                _fn_with_shared,
                mesh=mesh,
                input_partition_specs=in_specs_sh,
                output_partition_specs=spec,
            )
            op_sh_fp8.register_fake(
                lambda x, *args, **kwargs: x.new_empty((x.shape[0] * 2, x.shape[1]))
            )
            self._op_with_shared_fp8 = op_sh_fp8

        # Pre-sharded sequence-parallel variant (ERGO_SP_RESIDUAL=1): consumes
        # already-sharded [t_sp, H] activations/routes directly and returns
        # [t_sp, H] without input slicing or the 32 MB output TP all_gather.
        if (
            tp_size > 1
            and os.environ.get("ERGO_SP_RESIDUAL", "0").strip().lower()
            not in ("", "0", "false", "no", "off")
        ):

            def _body_sp_scaled(
                x_sp: jax.Array,
                w_sp: jax.Array,
                ids_sp: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
                w1_scale: jax.Array,
                w2_scale: jax.Array,
                norm_scale: jax.Array,
                meta: jax.Array,
            ) -> jax.Array:
                t_sp_cur = x_sp.shape[0]
                use_tbo2 = (
                    a2a_chunks == 2
                    and t_sp_cur >= 256
                    and t_sp_cur % 2 == 0
                    and os.environ.get("ERGO_EP_RAGGED_A2A_TBO2", "1").strip().lower()
                    not in ("", "0", "false", "no", "off")
                )
                if use_tbo2:
                    return ergo_ep_ragged_a2a_moe_body_tbo2(
                        x_sp,
                        w_sp,
                        ids_sp,
                        w1,
                        w2,
                        w1_scale,
                        w2_scale,
                        norm_scale,
                        axis_name=EP_AXIS_NAME,
                        ep_size=ep_size,
                        ep_to_mesh=ep_to_mesh_t,
                        eps=eps,
                        cap_factor=cap_factor,
                        fp8_mode=fp8_mode,
                        ep_num_replicas=ep_num_replicas,
                        my_ep_rank=meta[0, 2],
                    )
                if (
                    a2a_chunks > 1
                    and t_sp_cur >= a2a_chunks * 128
                    and t_sp_cur % a2a_chunks == 0
                ):
                    cs = t_sp_cur // a2a_chunks
                    return jnp.concatenate(
                        [
                            ergo_ep_ragged_a2a_moe_body(
                                x_sp[c * cs : (c + 1) * cs],
                                w_sp[c * cs : (c + 1) * cs],
                                ids_sp[c * cs : (c + 1) * cs],
                                w1,
                                w2,
                                w1_scale,
                                w2_scale,
                                norm_scale,
                                axis_name=EP_AXIS_NAME,
                                ep_size=ep_size,
                                ep_to_mesh=ep_to_mesh_t,
                                eps=eps,
                                cap_factor=cap_factor,
                                fp8_mode=fp8_mode,
                                ep_num_replicas=ep_num_replicas,
                                my_ep_rank=meta[0, 2],
                            )
                            for c in range(a2a_chunks)
                        ],
                        axis=0,
                    )
                return ergo_ep_ragged_a2a_moe_body(
                    x_sp,
                    w_sp,
                    ids_sp,
                    w1,
                    w2,
                    w1_scale,
                    w2_scale,
                    norm_scale,
                    axis_name=EP_AXIS_NAME,
                    ep_size=ep_size,
                    ep_to_mesh=ep_to_mesh_t,
                    eps=eps,
                    cap_factor=cap_factor,
                    fp8_mode=fp8_mode,
                    ep_num_replicas=ep_num_replicas,
                    my_ep_rank=meta[0, 2],
                )

            sharded_sp_scaled = jax.shard_map(
                _body_sp_scaled,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=spec,
                check_vma=False,
            )

            def _fn_sp_scaled(
                x: jax.Array,
                w: jax.Array,
                ids: jax.Array,
                w1: jax.Array,
                w2: jax.Array,
                w1_scale: jax.Array,
                w2_scale: jax.Array,
                norm_scale: jax.Array,
                meta: jax.Array,
            ) -> jax.Array:
                args = (x, w, ids, w1, w2, w1_scale, w2_scale, norm_scale, meta)
                return sharded_sp_scaled(
                    *(jax.device_put(a, NamedSharding(mesh, spec)) for a in args)
                )

            op_sp = pallas.jax_op(
                f"{base_name}_sp",
                _fn_sp_scaled,
                mesh=mesh,
                input_partition_specs=in_specs,
                output_partition_specs=spec,
            )
            op_sp.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
            self._op_sp_scaled = op_sp
            op_sp_fp8 = pallas.jax_op(
                f"{base_name}_sp_wfp8",
                _fn_sp_scaled,
                mesh=mesh,
                input_partition_specs=in_specs,
                output_partition_specs=spec,
            )
            op_sp_fp8.register_fake(lambda x, *args, **kwargs: torch.empty_like(x))
            self._op_sp_scaled_fp8 = op_sp_fp8
        self.armed = True
        return True

    @property
    def has_packed_shared(self) -> bool:
        return self._op_with_shared is not None

    def call_with_shared(
        self,
        x_sp: torch.Tensor,
        w_sp: torch.Tensor,
        ids_sp: torch.Tensor,
        shared_partial: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        norm_scale: torch.Tensor,
    ) -> torch.Tensor:
        if w1.dtype == torch.float8_e4m3fn and self._op_with_shared_fp8 is not None:
            return self._op_with_shared_fp8(
                x_sp,
                w_sp,
                ids_sp,
                shared_partial,
                w1,
                w2,
                w1_scale,
                w2_scale,
                norm_scale,
                self._meta,
            )
        assert self._op_with_shared is not None
        return self._op_with_shared(
            x_sp,
            w_sp,
            ids_sp,
            shared_partial,
            w1,
            w2,
            w1_scale,
            w2_scale,
            norm_scale,
            self._meta,
        )

    def call_sp(
        self,
        x_sp: torch.Tensor,
        w_sp: torch.Tensor,
        ids_sp: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        norm_scale: torch.Tensor,
    ) -> torch.Tensor:
        if w1.dtype == torch.float8_e4m3fn and self._op_sp_scaled_fp8 is not None:
            return self._op_sp_scaled_fp8(
                x_sp, w_sp, ids_sp, w1, w2, w1_scale, w2_scale, norm_scale, self._meta
            )
        assert self._op_sp_scaled is not None
        return self._op_sp_scaled(
            x_sp, w_sp, ids_sp, w1, w2, w1_scale, w2_scale, norm_scale, self._meta
        )

    def __call__(
        self,
        x_sp: torch.Tensor,
        w_sp: torch.Tensor,
        ids_sp: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        norm_scale: torch.Tensor,
    ) -> torch.Tensor:
        if w1.dtype == torch.float8_e4m3fn and self._op_scaled_fp8 is not None:
            return self._op_scaled_fp8(
                x_sp, w_sp, ids_sp, w1, w2, w1_scale, w2_scale, norm_scale, self._meta
            )
        assert self._op_scaled is not None
        return self._op_scaled(
            x_sp, w_sp, ids_sp, w1, w2, w1_scale, w2_scale, norm_scale, self._meta
        )


def replicate_ergo_moe_weights_over_ep(
    moe_modules: list[nn.Module],
    num_replicas: int,
) -> float:
    """Replicate post-processed EP MoE weights over TPU ICI via ``jax.lax.ppermute``.

    Each EP rank initially holds its ``n_prim = num_experts // ep_size`` primary
    experts loaded via fast EP-sharded GCS streaming. After
    ``quant_method.process_weights_after_loading`` finishes, this appends
    ``num_replicas - 1`` orthogonal replica copies along dim 0 so rank ``r``'s
    slot ``k * n_prim + j`` holds primary slot ``j`` from EP rank
    ``(r - shift[k][j]) % ep_size``.

    Includes a fail-loud exact ``int32`` expert-ID self-test across all EP ranks
    before replacing any layer parameters. Processes one tensor at a time to
    keep peak transient HBM to a single weight tensor (~280 MB on MXFP4).
    """
    if num_replicas <= 1 or not moe_modules:
        return 0.0
    import time

    import jax.numpy as jnp
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_mesh_index,
        ep_rank_order,
        get_ep_group,
    )
    from vllm_torchtpu.layers.core.fused_moe_gmm import build_ergo_replica_shifts
    from vllm_torchtpu.utils import synchronize_tensors

    t0 = time.perf_counter()
    ep = get_ep_group()
    mesh = build_ep_mesh()
    order = ep_rank_order()
    mesh_index = ep_mesh_index()
    if ep is None or mesh is None or order is None or mesh_index is None:
        raise RuntimeError(
            "ERGO_EXPERT_REPLICAS > 1 requires an initialized TPU EP mesh."
        )
    ep_size = len(order)
    my_ep_rank = int(order[mesh_index])
    ep_to_mesh = [0] * ep_size
    for m_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = m_idx

    first_experts = moe_modules[0].experts
    n_prim = int(first_experts.w13_weight.shape[0])
    num_experts = n_prim * ep_size
    shifts = build_ergo_replica_shifts(num_experts, ep_size, num_replicas)
    device = first_experts.w13_weight.device
    spec = P(EP_AXIS_NAME)

    perms_by_kj: list[list[list[tuple[int, int]]]] = [[]]
    for k in range(1, num_replicas):
        row_perms: list[list[tuple[int, int]]] = []
        for j in range(n_prim):
            s = shifts[k][j]
            row_perms.append(
                [
                    (ep_to_mesh[src], ep_to_mesh[(src + s) % ep_size])
                    for src in range(ep_size)
                ]
            )
        perms_by_kj.append(row_perms)

    def _ppermute_one(arr: jax.Array, perm: list[tuple[int, int]]) -> jax.Array:
        if jax.dtypes.itemsize_bits(arr.dtype) == 4:
            orig_shape = arr.shape
            orig_dtype = arr.dtype
            packed = jax.lax.bitcast_convert_type(
                arr.reshape(*orig_shape[:-1], orig_shape[-1] // 2, 2), jnp.uint8
            )
            moved = jax.lax.ppermute(packed, axis_name=EP_AXIS_NAME, perm=perm)
            return jax.lax.bitcast_convert_type(moved, orig_dtype).reshape(orig_shape)
        return jax.lax.ppermute(arr, axis_name=EP_AXIS_NAME, perm=perm)

    op_cache: dict[str, Any] = {}

    def _get_rep_op(tag: str) -> Any:
        op = op_cache.get(tag)
        if op is not None:
            return op

        def _body(t: jax.Array) -> jax.Array:
            chunks = [t]
            for k in range(1, num_replicas):
                rep_slots = [
                    _ppermute_one(t[j : j + 1], perms_by_kj[k][j])
                    for j in range(n_prim)
                ]
                chunks.append(jnp.concatenate(rep_slots, axis=0))
            return jnp.concatenate(chunks, axis=0)

        sharded = jax.shard_map(
            _body, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False
        )

        def _fn(t: jax.Array) -> jax.Array:
            return sharded(jax.device_put(t, NamedSharding(mesh, spec)))

        op = pallas.jax_op(
            f"pallas::ergo_rep_weights_ep{ep_size}_np{n_prim}_r{num_replicas}_{tag}",
            _fn,
            mesh=mesh,
            input_partition_specs=(spec,),
            output_partition_specs=spec,
        )
        op.register_fake(
            lambda t: t.new_empty((t.shape[0] * num_replicas, *t.shape[1:]))
        )
        op_cache[tag] = op
        return op

    # Fail-loud exact expert-ID permutation self-test across all EP ranks.
    id_op = _get_rep_op("selftest_i32")
    my_ids = torch.arange(
        my_ep_rank * n_prim, (my_ep_rank + 1) * n_prim, dtype=torch.int32, device=device
    ).unsqueeze(-1)
    rep_ids = id_op(my_ids).squeeze(-1).cpu().tolist()
    expected = [
        ((my_ep_rank - shifts[k][j]) % ep_size) * n_prim + j
        for k in range(num_replicas)
        for j in range(n_prim)
    ]
    local_ok = rep_ids == expected
    checks = [None] * ep.world_size
    torch.distributed.all_gather_object(
        checks, {"rank": my_ep_rank, "ok": local_ok}, group=ep.cpu_group
    )
    if not all(c["ok"] for c in checks):
        raise RuntimeError(
            f"ERGO_EXPERT_REPLICAS self-test failed on rank {my_ep_rank}: "
            f"got {rep_ids}, expected {expected}; summary={checks}"
        )

    def _replicate_param(holder: nn.Module, attr: str, tag: str) -> torch.Tensor:
        old_p = getattr(holder, attr)
        op = _get_rep_op(tag)
        new_t = op(old_p.data)
        synchronize_tensors([new_t])
        setattr(holder, attr, nn.Parameter(new_t, requires_grad=False))
        del old_p
        return new_t

    for moe in moe_modules:
        layer = moe.experts
        if int(layer.w13_weight.shape[0]) == n_prim * num_replicas:
            continue
        _replicate_param(layer, "w13_weight", "w13")
        _replicate_param(layer, "w2_weight", "w2")
        if getattr(layer, "w13_weight_scale", None) is not None:
            _replicate_param(layer, "w13_weight_scale", "s13")
        if getattr(layer, "w2_weight_scale", None) is not None:
            _replicate_param(layer, "w2_weight_scale", "s2")
        _replicate_param(moe.expert_output_norm, "scale", "norm")

    return (time.perf_counter() - t0) * 1000.0


def maybe_enable_shared_expert_w8a16(
    shared_up_proj: nn.Module,
    shared_down_proj: nn.Module,
    *,
    local_intermediate_size: int,
    env_val: str | None = None,
) -> int:
    """Opt-in W8A16 override for narrow TP-sharded Ergo shared-expert linears.

    When ``ERGO_SHARED_EXPERT_W8A16`` is enabled (default ``0`` = OFF) and
    ``local_intermediate_size <= 512`` (e.g. ``shared_intermediate_size=8192``
    at ``TP >= 16``), raises ``w8a16_max_rows`` on ``shared_up_proj`` and
    ``shared_down_proj``'s per-layer ``quant_method`` so prefill buckets use
    higher-precision BF16 activations (avoiding the 2-pass per-token FP8
    quantization HBM traffic on narrow ``N <= 512`` / ``K <= 512`` matmuls).
    Accepts ``"1"``/``"true"`` (sets ``max_rows=4096``) or an explicit positive
    integer (e.g. ``"8192"``). Returns the applied ``w8a16_max_rows`` (0 if
    inactive).
    """
    raw = (
        os.environ.get("ERGO_SHARED_EXPERT_W8A16", "0")
        if env_val is None
        else env_val
    ).strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        target_rows = 4096
    else:
        try:
            target_rows = int(raw)
        except ValueError:
            return 0
    if target_rows <= 0 or local_intermediate_size > 512:
        return 0

    applied = 0
    for proj in (shared_up_proj, shared_down_proj):
        qm = getattr(proj, "quant_method", None)
        if qm is not None and hasattr(qm, "w8a16_max_rows"):
            new_val = max(int(getattr(qm, "w8a16_max_rows", 0) or 0), target_rows)
            qm.w8a16_max_rows = new_val
            applied = max(applied, new_val)

    if applied > 0:
        from vllm_torchtpu.logger import init_logger

        init_logger(__name__).info_once(
            "ERGO_SHARED_EXPERT_W8A16 armed: shared_up/shared_down "
            "w8a16_max_rows=%d (local_intermediate_size=%d)",
            applied,
            local_intermediate_size,
        )
    return applied
