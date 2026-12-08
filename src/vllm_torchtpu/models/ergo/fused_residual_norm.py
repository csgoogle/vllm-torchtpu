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
"""Opt-in fused Pallas kernel for the Ergo sublayer boundary (R-5).

``ERGO_FUSED_RESIDUAL_RMSNORM=1`` (default off) runs ``ergo_residual_norm``
(optional shared-expert RMSNorm + add, post-sublayer RMSNorm, gated FP32
residual mix and the next sublayer's input RMSNorm) as one row-tiled Pallas
kernel. Each row block is read from HBM once and both outputs are written once,
instead of the several XLA fusions that each re-stream the FP32
``[T, H]`` intermediates.

The kernel mirrors the PyTorch reference op for op in FP32, including the BF16
roundings, the left-to-right multiply order and the ``mean = sum / H``
reductions. Lane reductions and the EUP ``sqrt`` / ``rsqrt`` may round
differently from XLA's fusions, so results are FP32-close rather than
guaranteed bitwise.
"""

import functools
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_ENV = "ERGO_FUSED_RESIDUAL_RMSNORM"
_ROW_TILE = 32
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


def fused_residual_norm_enabled() -> bool:
    """Whether ``ERGO_FUSED_RESIDUAL_RMSNORM`` is on (read at call/trace time)."""
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _kernel(*refs: Any, eps: float, has_shared: bool) -> None:
    if has_shared:
        (b_ref, r_ref, s_ref, ss_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
    else:
        (b_ref, r_ref, pw_ref, bc_ref, rc_ref, nw_ref, ro_ref, n_ref) = refs
        s_ref = ss_ref = None
    branch_dtype = b_ref.dtype
    b = b_ref[...].astype(jnp.float32)
    if has_shared:
        s = s_ref[...].astype(jnp.float32)
        s_rms = jnp.sqrt(jnp.mean(s * s, axis=-1, keepdims=True) + eps)
        s = (s / s_rms * ss_ref[...]).astype(branch_dtype).astype(jnp.float32)
        b = (b + s).astype(branch_dtype).astype(jnp.float32)
    b_rstd = jax.lax.rsqrt(jnp.mean(b * b, axis=-1, keepdims=True) + eps)
    b = b * b_rstd * pw_ref[...]
    residual_out = bc_ref[...] * b + rc_ref[...] * r_ref[...].astype(jnp.float32)
    next_rstd = jax.lax.rsqrt(
        jnp.mean(residual_out * residual_out, axis=-1, keepdims=True) + eps
    )
    ro_ref[...] = residual_out
    n_ref[...] = (residual_out * next_rstd * nw_ref[...]).astype(n_ref.dtype)


def fused_residual_norm_jax(
    branch: jax.Array,
    residual: jax.Array,
    post_weight: jax.Array,
    branch_coef: jax.Array,
    residual_coef: jax.Array,
    next_weight: jax.Array,
    shared: jax.Array | None = None,
    shared_scale: jax.Array | None = None,
    *,
    eps: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """``[T, H]`` branch / residual -> (``residual_out`` f32, ``next_input`` in branch dtype)."""
    rows, hidden = branch.shape
    has_shared = shared is not None
    tm = rows if rows <= _ROW_TILE else _ROW_TILE
    row_spec = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    vec_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))

    def vec(v: jax.Array) -> jax.Array:
        return v.astype(jnp.float32).reshape(1, hidden)

    inputs = [branch, residual]
    in_specs = [row_spec, row_spec]
    if has_shared:
        assert shared_scale is not None
        inputs += [shared, vec(shared_scale)]
        in_specs += [row_spec, vec_spec]
    inputs += [vec(post_weight), vec(branch_coef), vec(residual_coef), vec(next_weight)]
    in_specs += [vec_spec] * 4
    return pl.pallas_call(
        functools.partial(_kernel, eps=float(eps), has_shared=has_shared),
        grid=(pl.cdiv(rows, tm),),
        in_specs=in_specs,
        out_specs=[row_spec, row_spec],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, hidden), branch.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="ergo_fused_residual_norm" + ("_shared" if has_shared else ""),
    )(*inputs)


# Ops built once by ``register_fused_residual_norm_ops`` outside torch.compile.
_ops: dict[str, Any] = {}


def register_fused_residual_norm_ops(eps: float) -> bool:
    """Builds the two torch custom ops for ``eps``; returns whether they are usable.

    Call at layer init. A model uses one RMSNorm eps; a second, different eps
    keeps using the PyTorch path (returns False).
    """
    if _ops:
        return _ops["eps"] == float(eps)
    import torch
    from torch_tpu._internal import pallas

    eps_f = float(eps)

    def _plain(
        branch: jax.Array,
        residual: jax.Array,
        post_weight: jax.Array,
        branch_coef: jax.Array,
        residual_coef: jax.Array,
        next_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return fused_residual_norm_jax(
            branch, residual, post_weight, branch_coef, residual_coef, next_weight,
            eps=eps_f,
        )

    def _with_shared(
        branch: jax.Array,
        residual: jax.Array,
        shared: jax.Array,
        shared_scale: jax.Array,
        post_weight: jax.Array,
        branch_coef: jax.Array,
        residual_coef: jax.Array,
        next_weight: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return fused_residual_norm_jax(
            branch, residual, post_weight, branch_coef, residual_coef, next_weight,
            shared=shared, shared_scale=shared_scale, eps=eps_f,
        )

    def _fake(branch: torch.Tensor, *rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del rest
        return (
            branch.new_empty(branch.shape, dtype=torch.float32),
            branch.new_empty(branch.shape, dtype=branch.dtype),
        )

    plain_op = pallas.jax_op("pallas::ergo_fused_residual_norm", _plain)
    plain_op.register_fake(_fake)
    shared_op = pallas.jax_op("pallas::ergo_fused_residual_norm_shared", _with_shared)
    shared_op.register_fake(_fake)
    _ops.update(eps=eps_f, bf16=torch.bfloat16, plain=plain_op, shared=shared_op)
    return True


def can_use_fused_residual_norm(branch: Any, eps: float) -> bool:
    """Runtime gate for ``ergo_residual_norm``'s fused path.

    Traced inside the compiled forward, so it reads no environment and imports
    nothing: the ops exist only if the flag was on at layer init, and the
    default (flag off) returns at the first check.
    """
    return (
        bool(_ops)
        and _ops["eps"] == float(eps)
        and branch.device.type == "tpu"
        and branch.ndim == 2
        and branch.dtype == _ops["bf16"]
        and branch.shape[-1] % 128 == 0
    )


def fused_residual_norm(
    branch: Any,
    residual: Any,
    post_weight: Any,
    branch_coef: Any,
    residual_coef: Any,
    next_weight: Any,
    shared: Any = None,
    shared_scale: Any = None,
) -> tuple[Any, Any]:
    """Torch entry point; requires ``can_use_fused_residual_norm`` to be True."""
    if shared is not None:
        return _ops["shared"](
            branch.contiguous(),
            residual.contiguous(),
            shared.contiguous(),
            shared_scale,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
        )
    return _ops["plain"](
        branch.contiguous(),
        residual.contiguous(),
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
    )
