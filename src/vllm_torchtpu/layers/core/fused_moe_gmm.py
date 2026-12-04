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

import functools
import os
from typing import Any

import jax
from jax import lax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import get_packing_factor, gmm_v2
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    blockwise_onehot_unpermute,
    can_use_blockwise_onehot_unpermute,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce import (
    ragged_gather_reduce as ragged_gather_reduce_v1,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper import (
    ragged_gather_reduce_v2,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    ragged_gather_reduce as ragged_gather_reduce_v3,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    token_block_alignment,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import ragged_gather_v2
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _select_ragged_gather_reduce(version: str):
    return {
        "v1": ragged_gather_reduce_v1,
        "v2": ragged_gather_reduce_v2,
        "v3": ragged_gather_reduce_v3,
    }[version]


# The server sets its environment before importing model code, so the selected
# EP combine remains fixed for the process lifetime. The default is v2; set
# RAGGED_GATHER_REDUCE_VERSION=v3 to select the destination-major kernel for EP.
# The non-EP combine in moe_gmm selects that kernel directly.
ragged_gather_reduce = _select_ragged_gather_reduce(envs.RAGGED_GATHER_REDUCE_VERSION)

_ONEHOT_AUTO_CAP = 512
# Fixed at import, like the other MoE algorithm selectors.
_DENSE_EXPERT_THRESHOLD = envs.TPU_MOE_DENSE_EXPERT_THRESHOLD
# Fixed at import: build the MoE permutation from one packed sort.
_SINGLE_SORT = envs.TPU_MOE_SINGLE_SORT
# Fixed at import: let the counting sort replace the comparison sorts on the
# non-ragged paths (EP one-hot permute and non-EP TP). Off, those paths run
# the packed single sort or the three-sort form; ragged permute is unaffected.
_COUNTING_SORT = envs.TPU_MOE_COUNTING_SORT
# Routed-row cap for the one-hot EP permute and non-EP paths. Up to here the
# counting sort (or, where it declines, the packed single sort) replaces the
# three-sort form; above it the three sorts stay. Past this point the single
# sort's inverse-permutation scatter costs more than the sorts it replaces,
# and the counting sort's rank contraction does too at 256+ local experts.
_SINGLE_SORT_MAX_ROWS = 2048
# Rows per block of the counting sort's rank contraction: the triangular
# matmul is B x B, so this trades that against the number of blocks.
_COUNTING_SORT_BLOCK = 512
# Up to one counting-sort block on non-ragged paths, scattering token ids
# through the counting sort's positions is cheaper than the packed value sort
# it replaces and leaves the decode routing prep with no comparison sort.
# Ragged permute keeps the packed sort so SparseCore gather overlap is
# unchanged, and past one block the scatter costs more than that sort.
_COUNTING_SORT_SCATTER_MAX_ROWS = _COUNTING_SORT_BLOCK


def resolve_onehot_permute_threshold() -> int:
    """Routed-row count at/below which MoE permute+combine run as TensorCore
    one-hot matmuls instead of the SparseCore gather/reduce kernels.

    Auto (env unset/empty/negative) resolves to ``min(SC block rows - 1,
    _ONEHOT_AUTO_CAP)`` on SparseCore TPUs and 0 elsewhere. An explicit
    ``ONEHOT_MOE_PERMUTE_THRESHOLD`` wins: 0 disables the one-hot path, a
    positive value forces that threshold.
    """
    explicit = envs.ONEHOT_MOE_PERMUTE_THRESHOLD
    if explicit is not None and explicit >= 0:
        return explicit
    sc_info = get_sparse_core_info()
    if sc_info is None:
        return 0
    block_rows = sc_info.num_lanes * sc_info.num_cores * sc_info.num_subcores
    # Allow M == _ONEHOT_AUTO_CAP (512, e.g. DP=4 c=64 topk=8) to stay on the
    # fast TensorCore one-hot path rather than falling off by 1 row at 511.
    threshold = min(block_rows, _ONEHOT_AUTO_CAP)

    return threshold


def unpack_fp4_to_e2m1(w_packed: jax.Array) -> jax.Array:
    """Unpack a uint8-packed E2M1 weight (2 fp4 per byte along the last axis)
    into ``float4_e2m1fn`` and move the contracting axis into GMM layout. Input
    is the checkpoint layout ``[..., N, K/2]`` (output-major, packed contracting
    dim last); output is ``[..., K, N]`` to match the ``[size_group, size_k,
    size_n]`` rhs gmm_v2 expects. Run this once at weight load so the forward
    pass hands native fp4 straight to the kernel with no per-forward unpack."""
    fp4 = jax.lax.bitcast_convert_type(w_packed, jnp.float4_e2m1fn)
    fp4 = fp4.reshape(*w_packed.shape[:-1], -1)  # [..., N, K]
    return jnp.swapaxes(fp4, -1, -2)  # [..., K, N]


def requant_unpack_kmajor(
    w_packed: jax.Array, scale_f: jax.Array, block: int
) -> tuple[jax.Array, jax.Array]:
    """W4A8 requantization in JAX: unpack the checkpoint block-16 fp4 weight,
    dequantize with its fused scale, requantize to ``block`` fp4, and lay out
    K-major for gmm_v2. Input is checkpoint layout ``[..., N, K/2]`` packed
    uint8 with fused fp32 block-16 ``scale_f`` ``[..., N, K/16]``; output is
    native fp4 ``[..., K, N]`` plus the fp32 kernel scale ``[..., K/block, 1,
    N]``. Requantizing in JAX (not torch) keeps the dequantized weight off the
    host and rounds to fp4 with the cast the kernel expects."""
    fp4 = jax.lax.bitcast_convert_type(w_packed, jnp.float4_e2m1fn)
    fp4 = fp4.reshape(*w_packed.shape[:-1], -1)  # [..., N, K]
    size_k = fp4.shape[-1]
    num_in_blocks = scale_f.shape[-1]
    dequant = (
        fp4.astype(jnp.float32).reshape(
            *fp4.shape[:-1], num_in_blocks, size_k // num_in_blocks
        )
        * scale_f[..., None]
    ).reshape(*fp4.shape[:-1], size_k)
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
    blocked = dequant.reshape(*dequant.shape[:-1], size_k // block, block)
    scale = jnp.max(jnp.abs(blocked), axis=-1, keepdims=True) * (1.0 / fp4_max)
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    requant = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(jnp.float4_e2m1fn)
    requant = requant.reshape(*dequant.shape[:-1], size_k)  # [..., N, K]
    scale = scale.squeeze(-1).astype(jnp.float32)  # [..., N, K/block]
    return (
        jnp.swapaxes(requant, -1, -2),
        jnp.expand_dims(jnp.swapaxes(scale, -1, -2), -2),
    )


def promote_mxfp4_to_kmajor_fp8(
    w_packed: jax.Array, scale_u8: jax.Array, block: int
) -> tuple[jax.Array, jax.Array]:
    """Losslessly promote MXFP4 (E2M1 + block-32 UE8M0) to K-major E4M3 FP8.

    Any block whose UE8M0 exponents satisfy ``e_max - e <= 13`` maps
    bit-for-bit identically into ``float8_e4m3fn`` (``max E2M1 = 6``,
    ``6 * 2^6 = 384 <= 448``) with power-of-2 FP32 scale
    ``2^((e_max - 127) - 6)``. On real ``Amazon-FMR/Ergo`` weights, max
    exponent spread is ``<= 8`` even across full K (per-channel), so weight
    reconstruction is 100.0000% bit-exact (``rel_err = 0.0``) while unlocking
    native ``W8A8`` FP8 MXU (4,614 TF/chip on TPU v7x) inside ``gmm_v2``.

    ``block <= 0`` promotes to full per-channel (``block = K``).
    """
    fp4 = jax.lax.bitcast_convert_type(w_packed, jnp.float4_e2m1fn)
    fp4 = fp4.reshape(*w_packed.shape[:-1], -1)  # [..., N, K]
    size_k = fp4.shape[-1]
    blk = size_k if block <= 0 else block
    num_in_blocks = scale_u8.shape[-1]
    in_block = size_k // num_in_blocks
    if size_k % blk != 0 or blk % in_block != 0:
        raise ValueError(
            f"promote_mxfp4_to_kmajor_fp8 requires K ({size_k}) % block ({blk}) == 0 "
            f"and block ({blk}) % in_block ({in_block}) == 0."
        )
    num_out_blocks = size_k // blk
    sub_per_blk = blk // in_block

    e_u8 = scale_u8.astype(jnp.int32).reshape(
        *scale_u8.shape[:-1], num_out_blocks, sub_per_blk
    )
    e_max = jnp.max(e_u8, axis=-1, keepdims=True)
    # Shift exponents so max scale in each block maps to 2^6 (6*64 = 384 <= 448).
    all_zero_e = e_max == 0
    rel_shift = jnp.where(all_zero_e, jnp.int32(0), jnp.int32(6) - (e_max - e_u8))
    rel_scale = jnp.where(
        rel_shift < -15,
        jnp.float32(0.0),
        jnp.ldexp(jnp.float32(1.0), jnp.clip(rel_shift, -15, 6)),
    )
    vals = (
        fp4.astype(jnp.float32).reshape(
            *fp4.shape[:-1], num_out_blocks, sub_per_blk, in_block
        )
        * rel_scale[..., None]
    ).reshape(*fp4.shape[:-1], size_k)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    w_fp8 = jnp.clip(vals, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
    e_max_sq = e_max.squeeze(-1)
    out_exp = jnp.where(e_max_sq == 0, jnp.int32(-127), e_max_sq - jnp.int32(133))
    out_scale = jnp.ldexp(jnp.float32(1.0), out_exp).astype(jnp.float32)
    return (
        jnp.swapaxes(w_fp8, -1, -2),
        jnp.expand_dims(jnp.swapaxes(out_scale, -1, -2), -2),
    )


def quantize_to_native_fp4_kmajor(
    w: jax.Array, block: int, pack: bool = True
) -> tuple[jax.Array, jax.Array]:
    """Quantize K-major float weight ([..., K, N]) to packed uint8 e2m1 and
    per-block FP32 scale.
    Returns uint8 to safely cross the PyTorch/JAX bridge before unpacking in gmm_v2.

    ``pack=False`` returns the same values as ``float4_e2m1fn`` [..., K, N]
    instead -- what the fused EP MoE kernel's FP4 form reads, and what torch
    receives as a native ``torch.float4_e2m1fn_x2`` tensor. Only the transport
    differs: the quantization above is one cast either way, so the two forms
    carry bit-identical weights and a caller may choose per layer.

    TODO: Make a more generic version of this function;
    possibly combine with quantize_tensor_to_fp4
    """

    size_k = w.shape[-2]
    num_blocks = size_k // block
    blocked = w.astype(jnp.float32).reshape(
        *w.shape[:-2], num_blocks, block, w.shape[-1]
    )
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
    abs_max = jnp.max(jnp.abs(blocked), axis=-2, keepdims=True)
    scale = abs_max / fp4_max
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    quantized = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(
        jnp.float4_e2m1fn
    )
    quantized = quantized.reshape(*w.shape[:-2], size_k, w.shape[-1])  # [..., K, N]

    scale = scale.astype(jnp.float32)  # [..., num_blocks, 1, N]
    if not pack:
        return quantized, scale

    # Real e2m1 bit-packing (2 values/byte along K), matching gmm_v2's own
    # should_unpack/bitcast(quant_dtype) unpacking convention.
    pairs = quantized.reshape(*w.shape[:-2], size_k // 2, 2, w.shape[-1])
    pairs = jnp.swapaxes(pairs, -1, -2)  # [..., K/2, N, 2] -- pair axis last
    packed = jax.lax.bitcast_convert_type(pairs, jnp.uint8)  # [..., K/2, N]

    return packed, scale


_ERGO_GMM_FP4_W4A8 = os.environ.get(
    "ERGO_GMM_FP4_W4A8", "0"
).strip().lower() not in ("0", "false", "no", "off")


def gmm_wrapper(
    lhs,
    rhs,
    rhs_scale,
    rhs_bias,
    group_sizes,
    group_offset,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    rhs_quant_dtype=None,
    expected_m=None,
):
    # fp4 weights default to bf16 activations (W4A16). Opt-in ERGO_GMM_FP4_W4A8=1
    # unlocks dynamic FP8 LHS quantization (W4A8, 2x FP8 MXU on TPU v7x) for
    # compute-bound prefill / high-concurrency sweeps with block >= 128 scales.
    is_fp4_weight = (
        jnp.issubdtype(rhs.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs.dtype) == 4
    )
    return gmm_v2(
        lhs=lhs,
        rhs=rhs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_sizes=group_sizes,
        group_offset=group_offset[0],
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        preferred_element_type=preferred_element_type,
        maybe_quantize_lhs=(not is_fp4_weight) or _ERGO_GMM_FP4_W4A8,
        rhs_quant_dtype=rhs_quant_dtype,
        expected_m=expected_m,
    )


def _counting_sort_positions(
    sort_keys: jax.Array, num_buckets: int
) -> tuple[jax.Array | None, jax.Array | None]:
    """Stable counting sort: row -> its position in the sorted order.

    `jnp.argsort(jnp.argsort(keys))` spends a second comparison sort over M
    distinct values on what is really the inverse of the first permutation.
    The keys take only `num_buckets` values, so the rank within a bucket comes
    from a triangular matmul on the one-hot block -- MXU work proportional to
    M*block*num_buckets instead of a length-M sort -- and the bucket totals
    fall out of the same histogram, which is exactly `group_sizes`.
    """
    m = sort_keys.shape[0]
    block = min(_COUNTING_SORT_BLOCK, m)
    if num_buckets > block:
        # XLA miscompiles the rank matmul here on jaxlib 0.10.2 + libtpu
        # 0.0.44.1: under jit the positions come back not a permutation. Only
        # num_buckets > block is affected, so that is the excluded region.
        return None, None
    pad = -m % block
    if pad:
        # The sentinel bucket sorts after every real one, so padding into it
        # leaves the real bucket bases untouched; the caller slices the
        # sentinel off `counts` anyway.
        sort_keys = jnp.pad(sort_keys, (0, pad), constant_values=num_buckets - 1)
    onehot = jax.nn.one_hot(
        sort_keys.reshape(-1, block), num_buckets, dtype=jnp.bfloat16
    )
    # The histogram rides along as one more row of the contraction the rank
    # matmul already performs. Exact: 0/1 summands, at most `block` of them.
    lower = jnp.concatenate(
        [
            jnp.ones((1, block), jnp.bfloat16),
            jnp.tril(jnp.ones((block, block), jnp.bfloat16), -1),
        ],
        axis=0,
    )
    both = jnp.einsum("ij,bje->bie", lower, onehot, preferred_element_type=jnp.float32)
    hist = both[:, 0, :]
    rank = both[:, 1:, :]
    # Prefix sums via MXU triangular contractions avoid VPU `reduce-window`
    # scans (`jnp.cumsum`), and single-block inputs skip the block prefix.
    upper_buckets = jnp.triu(jnp.ones((num_buckets, num_buckets), jnp.bfloat16), 1)
    if hist.shape[0] == 1:
        counts = hist[0]
        base = jnp.einsum(
            "e,ef->f",
            counts,
            upper_buckets,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )[None, :]
    else:
        counts = hist.sum(axis=0)
        bucket_offset = jnp.einsum(
            "e,ef->f",
            counts,
            upper_buckets,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        if hist.shape[0] <= _COUNTING_SORT_BLOCK:
            lower_blocks = jnp.tril(
                jnp.ones((hist.shape[0], hist.shape[0]), jnp.bfloat16), -1
            )
            block_offset = jnp.einsum(
                "ab,be->ae",
                lower_blocks,
                hist,
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
        else:
            block_offset = jnp.cumsum(hist, axis=0) - hist
        base = block_offset + bucket_offset
    pos = ((base[:, None, :] + rank) * onehot).sum(axis=2)
    return pos.reshape(-1)[:m].astype(jnp.int32), counts.astype(jnp.int32)


def _single_sort_permutation(
    sort_keys: jax.Array, topk: int, flat_bits: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Returns the stable argsort of `sort_keys`, its inverse, and token ids.

    Packing (key, flat position) into one int32 makes a single unstable sort
    order entries like a stable argsort. The inverse is a scatter, and flat
    position p belongs to token p // topk.
    """
    pos = jnp.arange(sort_keys.shape[0], dtype=jnp.int32)
    packed = jax.lax.sort(jnp.left_shift(sort_keys, flat_bits) | pos, is_stable=False)
    sorted_indices = jnp.bitwise_and(packed, (1 << flat_bits) - 1)
    revert = jnp.zeros_like(pos).at[sorted_indices].set(pos, unique_indices=True)
    return sorted_indices, revert, sorted_indices // topk


def prepare_routed_gmm_inputs(
    hidden_states_local: jax.Array,
    topk_indices_local: jax.Array,
    topk_weights_local: jax.Array,
    *,
    local_num_experts: int,
    topk: int,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int = 0,
    skip_padded_tokens: bool = False,
    row_info: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Prepare the local-only routing layout using already-local expert ids.

    With ``skip_padded_tokens=True`` the valid mask also drops the padded rows'
    routes. With ``row_info`` (BF16 MoE: a 1-element int32 array holding the
    number of valid prefix rows), rows at index ``>= row_info[0]`` are padding,
    and real rows keep stock dispatch even if a routing weight is zero. Without
    ``row_info`` (FP8 / MXFP4 MoE), the caller zeroed the padded rows' routing
    weights and routes whose weight is zero are dropped. ``row_info`` is
    ignored without ``skip_padded_tokens``.

    For non-EP runs `topk_indices_local` is always non-negative, so without
    ``skip_padded_tokens`` the valid-mask path computed below is a no-op
    (jnp.where on an all-True mask). For EP, the caller applies the expert-map
    remap upstream (inside this JIT) and marks non-local entries with a
    negative id which the mask filters out. Always running the masked branch
    keeps a single code path.
    """
    num_tokens_local = hidden_states_local.shape[0]
    topk_indices_flat = topk_indices_local.flatten()
    topk_weights_flat = topk_weights_local.flatten()
    token_indices_flat = jnp.arange(num_tokens_local, dtype=jnp.int32).repeat(topk)

    if skip_padded_tokens and row_info is not None:
        valid_mask = (topk_indices_flat >= 0) & (
            token_indices_flat < row_info.reshape(-1)[0]
        )
    elif skip_padded_tokens:
        # Padded tokens keep their selected expert ids, but carry zero
        # expert routing weights. Treat them as invalid to remove them
        # from GMM work.
        valid_mask = (topk_indices_flat >= 0) & (topk_weights_flat != 0)
    else:
        valid_mask = topk_indices_flat >= 0
    sort_keys = jnp.where(valid_mask, topk_indices_flat, local_num_experts)
    # The keys take only `local_num_experts + 1` values, so a counting sort
    # gives the positions and `group_sizes` without a second comparison sort:
    # on the ragged permute at any row count (as before), and -- unless
    # TPU_MOE_COUNTING_SORT stands it down -- on the one-hot and non-EP paths
    # within the single sort's envelope, where it replaces that sort. On
    # non-ragged paths within `_COUNTING_SORT_SCATTER_MAX_ROWS`, scattering
    # `token_indices_flat` by those positions also removes the packed value
    # sort.
    ragged_permute = (
        use_ep
        and use_sparse_core
        and token_indices_flat.shape[0] > onehot_moe_permute_threshold
    )
    counting_sort = ragged_permute or (
        _COUNTING_SORT and token_indices_flat.shape[0] <= _SINGLE_SORT_MAX_ROWS
    )
    argsort_revert_indices, bucket_counts = (
        _counting_sort_positions(sort_keys, local_num_experts + 1)
        if counting_sort
        else (None, None)
    )
    token_bits = max(1, (num_tokens_local - 1).bit_length())
    packable = (local_num_experts + 1).bit_length() + token_bits < 31
    flat_bits = max(1, (token_indices_flat.shape[0] - 1).bit_length())
    single_sort = (
        _SINGLE_SORT
        and argsort_revert_indices is None
        and not ragged_permute
        and token_indices_flat.shape[0] <= _SINGLE_SORT_MAX_ROWS
        and (local_num_experts + 1).bit_length() + flat_bits < 31
    )
    token_indices_sorted: jax.Array | None = None
    if (
        argsort_revert_indices is not None
        and not ragged_permute
        and token_indices_flat.shape[0] <= _COUNTING_SORT_SCATTER_MAX_ROWS
    ):
        token_indices_sorted = (
            jnp.zeros_like(token_indices_flat)
            .at[argsort_revert_indices]
            .set(token_indices_flat, unique_indices=True)
        )
    sorted_indices = (
        jnp.argsort(sort_keys)
        if token_indices_sorted is None
        and not single_sort
        and (argsort_revert_indices is None or not packable)
        else None
    )

    if argsort_revert_indices is not None:
        group_sizes_local = bucket_counts[:local_num_experts]
    else:
        if single_sort:
            logger.info_once("MoE permutation runs as one packed sort.")
            sorted_indices, argsort_revert_indices, token_indices_sorted = (
                _single_sort_permutation(sort_keys, topk, flat_bits)
            )
        else:
            argsort_revert_indices = jnp.argsort(sorted_indices)
        topk_indices_for_count = jnp.where(valid_mask, topk_indices_flat, 0)
        group_sizes_local = jax.nn.one_hot(
            topk_indices_for_count, local_num_experts, dtype=jnp.int32
        ) * valid_mask[:, None].astype(jnp.int32)
        group_sizes_local = group_sizes_local.sum(axis=0)

    if token_indices_sorted is None:
        if packable:
            # Packing (key, token) into one int32 keeps the payload out of the sort
            # and drops the follow-up gather. Equal packed values carry the same
            # token id, so their order cannot matter.
            packed = jax.lax.sort(
                jnp.left_shift(sort_keys, token_bits) | token_indices_flat,
                is_stable=False,
            )
            token_indices_sorted = jnp.bitwise_and(packed, (1 << token_bits) - 1)
        else:
            token_indices_sorted = token_indices_flat[sorted_indices]

    if use_ep and use_sparse_core:
        if token_indices_sorted.shape[0] <= onehot_moe_permute_threshold:
            # Use one-hot matmul for permutation, which can be faster for small
            # batch size. When `argsort_revert_indices` came from the counting
            # sort, build the `[M, T]` permutation directly from it so
            # `fused_moe_gmm` does not depend on `token_indices_sorted` (letting
            # XLA DCE its scatter unless owner-output combine uses it).
            if bucket_counts is not None:
                onehot = (
                    jax.nn.one_hot(
                        argsort_revert_indices.reshape(num_tokens_local, topk),
                        argsort_revert_indices.size,
                        dtype=hidden_states_local.dtype,
                    )
                    .sum(axis=1)
                    .T
                )
            else:
                onehot = jax.nn.one_hot(
                    token_indices_sorted,
                    num_tokens_local,
                    dtype=hidden_states_local.dtype,
                )
            x = onehot @ hidden_states_local
        else:
            # Match uLLM/reference EP routing: materialize the valid local
            # expert prefix through SparseCore ragged_gather. Invalid
            # non-local rows are sorted after the valid prefix.
            valid_count = group_sizes_local.sum(dtype=jnp.int32)
            x = ragged_gather_v2(
                hidden_states_local,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count[None],
            )
    else:
        x = hidden_states_local[token_indices_sorted]
    return (
        x,
        group_sizes_local,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
    )


def _select_prefix_block_m(num_rows: int, sublane: int) -> int | None:
    """Pick the largest sublane-aligned row block size dividing ``num_rows``."""
    for block_m in (64, 32, 16, 8):
        if block_m >= sublane and block_m % sublane == 0 and num_rows % block_m == 0:
            return block_m
    return None


def _select_h_tile(hidden_size: int, num_lanes: int) -> int:
    """Pick a lane-aligned column tile dividing ``hidden_size``."""
    for h_tile in (1024, 512, 256, 128):
        if h_tile >= num_lanes and h_tile % num_lanes == 0 and hidden_size % h_tile == 0:
            return h_tile
    return hidden_size


def _prefix_relu2_pipeline_body(
    x_block_ref: jax.Ref,
    y_block_ref: jax.Ref,
    *,
    hidden_size: int,
    h_tile: int,
) -> None:
    out_dtype = x_block_ref.dtype
    for h_start in range(0, hidden_size, h_tile):
        sl = pl.ds(h_start, h_tile)
        v = jax.nn.relu(x_block_ref[:, sl].astype(jnp.float32))
        y_block_ref[:, sl] = (v * v).astype(out_dtype)


def _prefix_relu2_kernel(
    valid_count_ref: jax.Ref,
    x_hbm_ref: jax.Ref,
    y_hbm_ref: jax.Ref,
    *,
    hidden_size: int,
    block_m: int,
    h_tile: int,
) -> None:
    valid_count = valid_count_ref[0]
    num_blocks = jnp.maximum(1, pl.cdiv(valid_count, block_m))
    x_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2, use_lookahead=True),
        memory_space=pltpu.VMEM,
    )
    y_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2),
        memory_space=pltpu.VMEM,
    )
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(
            _prefix_relu2_pipeline_body,
            hidden_size=hidden_size,
            h_tile=h_tile,
        ),
        grid=(num_blocks,),
        in_specs=(x_spec,),
        out_specs=(y_spec,),
        dimension_semantics=("arbitrary",),
    )
    pipeline_fn(x_hbm_ref, y_hbm_ref)


def _prefix_relu2(x: jax.Array, group_sizes: jax.Array) -> jax.Array:
    """Apply FP32 ReLU² -> ``x.dtype`` on only the valid ``group_sizes.sum()`` prefix.

    Under EP=32, 31/32 of ``gmm1_res`` rows are uninitialized tail capacity. On
    TPU this Pallas kernel streams only the valid prefix blocks, skipping the
    padded tail; on CPU or unaligned shapes it falls back to plain JAX.
    """
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        tpu_info = None

    if tpu_info is not None and x.ndim == 2:
        num_rows, hidden_size = x.shape
        sublane = tpu_info.get_sublane_tiling(x.dtype)
        block_m = _select_prefix_block_m(num_rows, sublane)
        if block_m is not None and hidden_size % tpu_info.num_lanes == 0:
            h_tile = _select_h_tile(hidden_size, tpu_info.num_lanes)
            vmem_limit = int(tpu_info.vmem_capacity_bytes * 0.85)
            elem_bytes = x.dtype.itemsize
            required_vmem = 4 * block_m * hidden_size * elem_bytes + 4 * 1024 * 1024
            if required_vmem <= vmem_limit:
                valid_count = jnp.minimum(
                    group_sizes.sum(dtype=jnp.int32), jnp.int32(num_rows)
                )[None]
                return pl.pallas_call(
                    functools.partial(
                        _prefix_relu2_kernel,
                        hidden_size=hidden_size,
                        block_m=block_m,
                        h_tile=h_tile,
                    ),
                    out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1,
                        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                    ),
                    compiler_params=pltpu.CompilerParams(
                        vmem_limit_bytes=vmem_limit,
                        disable_bounds_checks=True,
                    ),
                    name=f"ergo_prefix_relu2_h{hidden_size}_bm{block_m}",
                )(valid_count, x)

    return jnp.square(jax.nn.relu(x.astype(jnp.float32))).astype(x.dtype)


def _expert_major_rms_norm_jax(
    x: jax.Array,
    scale: jax.Array,
    group_sizes: jax.Array,
    eps: float,
) -> jax.Array:
    """Pure-JAX per-expert FP32 RMSNorm + round-to-``x.dtype`` in sorted expert-major order."""
    num_rows, padded_h = x.shape
    hidden_size = scale.shape[1]
    group_ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    valid_count = group_ends[-1]
    row_idx = jnp.arange(num_rows, dtype=jnp.int32)
    expert_ids = jnp.clip(
        jnp.searchsorted(group_ends, row_idx, side="right"),
        0,
        scale.shape[0] - 1,
    )
    valid = row_idx < valid_count

    x_valid = jnp.where(valid[:, None], x[:, :hidden_size], 0).astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(x_valid * x_valid, axis=-1, keepdims=True) + eps)
    row_scale = scale[expert_ids].astype(jnp.float32)
    y = (x_valid * rstd * row_scale).astype(x.dtype)
    if hidden_size < padded_h:
        y = jnp.pad(y, ((0, 0), (0, padded_h - hidden_size)))
    return jnp.where(valid[:, None], y, jnp.zeros_like(y))


def _rms_norm_pipeline_body(
    x_block_ref: jax.Ref,
    y_block_ref: jax.Ref,
    *,
    group_bounds_ref: jax.Ref,
    scale_vmem_ref: jax.Ref,
    num_experts: int,
    hidden_size: int,
    block_m: int,
    h_tile: int,
    eps: float,
) -> None:
    """Per-expert FP32 RMSNorm on one ``[block_m, hidden_size]`` sorted row tile."""
    block_id = pl.program_id(0)
    r_start = block_id * block_m
    r_end = r_start + block_m
    inv_h = 1.0 / float(hidden_size)

    def _find_first(e, acc):
        return jnp.where(
            jnp.logical_and(acc == num_experts, group_bounds_ref[e + 1] > r_start),
            e,
            acc,
        )

    e_first = lax.fori_loop(0, num_experts, _find_first, jnp.int32(num_experts))

    def _find_last_excl(e, acc):
        return jnp.where(
            jnp.logical_and(acc == num_experts, group_bounds_ref[e] >= r_end),
            e,
            acc,
        )

    e_last_excl = lax.fori_loop(
        0, num_experts, _find_last_excl, jnp.int32(num_experts)
    )
    e_last_excl = jnp.maximum(e_first, e_last_excl)

    safe_e_first = jnp.minimum(e_first, num_experts - 1)
    is_single_expert = jnp.logical_and(
        e_first < num_experts,
        jnp.logical_and(
            group_bounds_ref[safe_e_first] <= r_start,
            group_bounds_ref[safe_e_first + 1] >= r_end,
        ),
    )

    h_slices = [pl.ds(h, h_tile) for h in range(0, hidden_size, h_tile)]
    sum_sq = sum(
        jnp.sum(
            jnp.square(x_block_ref[:, sl].astype(jnp.float32)),
            axis=-1,
            keepdims=True,
        )
        for sl in h_slices
    )
    rstd = lax.rsqrt(sum_sq * inv_h + eps)
    out_dtype = x_block_ref.dtype

    @pl.when(is_single_expert)
    def _single_block():
        for sl in h_slices:
            x_norm = x_block_ref[:, sl].astype(jnp.float32) * rstd
            y_block_ref[:, sl] = (
                x_norm * scale_vmem_ref[safe_e_first, :, sl]
            ).astype(out_dtype)

    @pl.when(jnp.logical_not(is_single_expert))
    def _multi_block():
        row_idx_2d = r_start + lax.broadcasted_iota(jnp.int32, (block_m, h_tile), 0)
        for sl in h_slices:
            x_norm = x_block_ref[:, sl].astype(jnp.float32) * rstd

            def _expert_step(e, acc, _xn=x_norm, _sl=sl):
                e_start = group_bounds_ref[e]
                e_end = group_bounds_ref[e + 1]
                in_e = jnp.logical_and(row_idx_2d >= e_start, row_idx_2d < e_end)
                return jnp.where(in_e, _xn * scale_vmem_ref[e, :, _sl], acc)

            y_chunk = lax.fori_loop(
                e_first, e_last_excl, _expert_step, jnp.zeros_like(x_norm)
            )
            y_block_ref[:, sl] = y_chunk.astype(out_dtype)


def _rms_norm_kernel(
    group_bounds_ref: jax.Ref,
    scale_vmem_ref: jax.Ref,
    x_hbm_ref: jax.Ref,
    y_hbm_ref: jax.Ref,
    *,
    num_experts: int,
    hidden_size: int,
    block_m: int,
    h_tile: int,
    eps: float,
) -> None:
    valid_count = group_bounds_ref[num_experts]
    num_blocks = jnp.maximum(1, pl.cdiv(valid_count, block_m))
    x_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2, use_lookahead=True),
        memory_space=pltpu.VMEM,
    )
    y_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2),
        memory_space=pltpu.VMEM,
    )
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(
            _rms_norm_pipeline_body,
            group_bounds_ref=group_bounds_ref,
            scale_vmem_ref=scale_vmem_ref,
            num_experts=num_experts,
            hidden_size=hidden_size,
            block_m=block_m,
            h_tile=h_tile,
            eps=eps,
        ),
        grid=(num_blocks,),
        in_specs=(x_spec,),
        out_specs=(y_spec,),
        dimension_semantics=("arbitrary",),
    )
    pipeline_fn(x_hbm_ref, y_hbm_ref)


def _expert_major_rms_norm_pallas(
    x: jax.Array,
    scale: jax.Array,
    group_sizes: jax.Array,
    eps: float,
    *,
    block_m: int,
    h_tile: int,
    vmem_limit_bytes: int,
) -> jax.Array:
    """TPU Pallas kernel for per-expert FP32 RMSNorm on the valid prefix of ``x``."""
    num_rows = x.shape[0]
    num_experts, hidden_size = scale.shape
    group_bounds = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.minimum(
                jnp.cumsum(group_sizes, dtype=jnp.int32), jnp.int32(num_rows)
            ),
        ]
    )
    # 3D (E_local, 1, H) makes axis 0 an untiled major dim in Mosaic VMEM so
    # dynamic scalar indexing scale_vmem_ref[e, :, sl] is always aligned.
    scale_3d = scale.astype(jnp.float32)[:, None, :]
    return pl.pallas_call(
        functools.partial(
            _rms_norm_kernel,
            num_experts=num_experts,
            hidden_size=hidden_size,
            block_m=block_m,
            h_tile=h_tile,
            eps=float(eps),
        ),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=f"ergo_expert_major_rms_norm_e{num_experts}_h{hidden_size}_bm{block_m}",
    )(group_bounds, scale_3d, x)


def expert_major_rms_norm(
    x: jax.Array,
    scale: jax.Array,
    group_sizes: jax.Array,
    eps: float = 1e-12,
) -> jax.Array:
    """Apply per-expert FP32 RMSNorm + round to ``x.dtype`` on sorted expert-major rows.

    Uses the VMEM-resident TPU Pallas kernel (processing only the valid
    ``group_sizes.sum()`` prefix and skipping the padded tail) when running on
    TPU with compatible alignment and VMEM budget; falls back to pure JAX on
    CPU or non-aligned/huge-expert shapes.
    """
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        tpu_info = None

    if tpu_info is not None and x.ndim == 2 and scale.ndim == 2:
        num_rows, padded_h = x.shape
        num_experts, hidden_size = scale.shape
        if padded_h == hidden_size and hidden_size % tpu_info.num_lanes == 0:
            sublane = tpu_info.get_sublane_tiling(x.dtype)
            block_m = _select_prefix_block_m(num_rows, sublane)
            if block_m is not None:
                h_tile = _select_h_tile(hidden_size, tpu_info.num_lanes)
                f32_sublane = tpu_info.get_sublane_tiling(jnp.float32)
                # (E_local, 1, H) fp32 pads axis 1 to f32_sublane in VMEM.
                scale_vmem_bytes = num_experts * f32_sublane * hidden_size * 4
                io_vmem_bytes = 4 * block_m * hidden_size * x.dtype.itemsize
                vmem_limit = int(tpu_info.vmem_capacity_bytes * 0.85)
                if scale_vmem_bytes + io_vmem_bytes + 4 * 1024 * 1024 <= vmem_limit:
                    return _expert_major_rms_norm_pallas(
                        x,
                        scale,
                        group_sizes,
                        eps,
                        block_m=block_m,
                        h_tile=h_tile,
                        vmem_limit_bytes=vmem_limit,
                    )

    return _expert_major_rms_norm_jax(x, scale, group_sizes, eps)


_ERGO_SMALL_BATCH_VMEM_MOE = os.environ.get(
    "ERGO_SMALL_BATCH_VMEM_MOE", "0"
).strip().lower() not in ("0", "false", "no", "off")
# Intermediate block streamed per DMA step. With next-expert prefetch on, 512
# and 1024 measure the same on TPU v7x MXFP4; 1024 is slightly faster at T=1.
_ERGO_VMEM_MOE_IB = int(os.environ.get("ERGO_VMEM_MOE_IB", "1024"))
# Largest token count routed to the VMEM kernel (rounded up to 16 rows inside).
_ERGO_VMEM_MOE_MAX_TOKENS = int(os.environ.get("ERGO_VMEM_MOE_MAX_TOKENS", "16"))
# Inner register sub-tile for W1/W2 inside ib=1024 VMEM MoE (1024 measured 42.3us
# vs 256 45.3us on TPU v7x wave2b/wave2c; override to sweep 256|512|1024).
_ERGO_VMEM_MOE_SUBTILE = int(os.environ.get("ERGO_VMEM_MOE_SUBTILE", "1024"))
# Largest token count using orthogonal load-balanced replicated experts (when
# ERGO_EXPERT_REPLICAS > 1); larger buckets slice primary [:n_prim] experts.
_ERGO_EXPERT_REPLICAS_MAX_TOKENS = int(
    os.environ.get("ERGO_EXPERT_REPLICAS_MAX_TOKENS", "64")
)


def _env_ergo_ep_submesh_r2() -> bool:
    """True when ``ERGO_EP_SUBMESH_R2=1`` (opt-in Z-half mirrored EP=16 cubes on 2x2x4)."""
    return os.environ.get("ERGO_EP_SUBMESH_R2", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def build_ergo_replica_shifts(
    num_experts: int,
    ep_size: int,
    num_replicas: int,
    *,
    submesh_r2: bool | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Build orthogonal cyclic rank shifts ``[num_replicas, n_prim]`` for EP replication.

    Primary expert ``e = r0 * n_prim + j`` lives on EP rank ``r0`` at local slot ``j``
    (``shift[0][j] == 0``). Replica ``k`` lives on rank ``(r0 + shift[k][j]) % ep_size``
    at local slot ``k * n_prim + j``. For ``ep_size=32, n_prim=8``, ``k=1`` uses
    ``(1, 5, 9, 13, 17, 21, 25, 29)`` (all ``1 mod 4`` -> zero 2-cycles across all
    256 experts, no pair of experts shares the same two owner ranks).

    When ``submesh_r2=True`` (or ``ERGO_EP_SUBMESH_R2=1``) with ``num_replicas=2``
    and even ``ep_size``, uses shift ``ep_size // 2`` so each half-slice (e.g. each
    ``2x2x2`` cube on unwrapped ``2x2x4``) holds a complete copy of all experts and
    ``RAGGED_A2A`` crosses 0 links across the unwrapped center Z-cut!
    """
    if ep_size < 1 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})."
        )
    if not (1 <= num_replicas <= ep_size):
        raise ValueError(
            f"num_replicas ({num_replicas}) must be in [1, ep_size={ep_size}]."
        )
    n_prim = num_experts // ep_size
    shifts: list[tuple[int, ...]] = [(0,) * n_prim]
    if num_replicas == 1:
        return tuple(shifts)
    use_submesh = _env_ergo_ep_submesh_r2() if submesh_r2 is None else bool(submesh_r2)
    if use_submesh and num_replicas == 2 and ep_size % 2 == 0:
        return ((0,) * n_prim, (ep_size // 2,) * n_prim)

    step = max(1, ep_size // n_prim)
    # Odd offsets first so k=1 avoids s_a + s_b == 0 (mod ep_size) 2-cycles.
    offsets = [o for o in range(1, step) if o % 2 == 1] + [
        o for o in range(1, step) if o % 2 == 0
    ]
    pool: list[int] = []
    seen_pool: set[int] = {0}
    for o in offsets:
        for j in range(n_prim):
            s = (o + j * step) % ep_size
            if s not in seen_pool:
                pool.append(s)
                seen_pool.add(s)
    for s in range(1, ep_size):
        if s not in seen_pool:
            pool.append(s)
            seen_pool.add(s)

    used_global: set[int] = {0}
    idx = 0
    for k in range(1, num_replicas):
        row: list[int] = []
        for j in range(n_prim):
            used_j = {shifts[kk][j] for kk in range(k)}
            picked: int | None = None
            for _ in range(len(pool)):
                cand = pool[idx % len(pool)]
                idx += 1
                if cand not in used_global and cand not in used_j:
                    picked = cand
                    break
            if picked is None:
                for cand in pool:
                    if cand not in used_j:
                        picked = cand
                        break
            assert picked is not None
            used_global.add(picked)
            row.append(picked)
        shifts.append(tuple(row))
    return tuple(shifts)


def build_ergo_replica_owners(
    num_experts: int, ep_size: int, num_replicas: int
) -> tuple[tuple[int, ...], ...]:
    """Return owner EP rank table ``[num_experts, num_replicas]``."""
    n_prim = num_experts // ep_size
    shifts = build_ergo_replica_shifts(num_experts, ep_size, num_replicas)
    return tuple(
        tuple((e // n_prim + shifts[k][e % n_prim]) % ep_size for k in range(num_replicas))
        for e in range(num_experts)
    )


def assign_replicated_experts_jax(
    global_active: jax.Array,
    owners: jax.Array,
    my_ep_rank: jax.Array,
    *,
    ep_size: int,
    n_prim: int,
) -> jax.Array:
    """Pure-JAX 2-pass deterministic R-choice assignment matching the TPU SMEM kernel.

    Returns ``local_active`` ``[n_prim * R]`` int32 (1 if local slot is assigned
    to ``my_ep_rank``, 0 otherwise). Every active global expert is assigned to
    exactly one of its ``R`` owner ranks with zero communication.
    """
    e_tot, r_cnt = owners.shape
    loads = jnp.zeros((ep_size,), dtype=jnp.int32)
    act_e = jnp.zeros((e_tot,), dtype=jnp.int32)
    act_k = jnp.zeros((e_tot,), dtype=jnp.int32)

    def _pass1(e, state):
        loads_, act_e_, act_k_, n_act = state
        is_act = global_active[e] != 0

        def _do(st):
            l_, ae_, ak_, na_ = st
            best_k = jnp.int32(0)
            best_r = owners[e, 0]
            best_l = l_[best_r]
            for k in range(1, r_cnt):
                rk = owners[e, k]
                lk = l_[rk]
                take = lk < best_l
                best_k = jnp.where(take, jnp.int32(k), best_k)
                best_r = jnp.where(take, rk, best_r)
                best_l = jnp.where(take, lk, best_l)
            l_ = l_.at[best_r].set(best_l + jnp.int32(1))
            ae_ = ae_.at[na_].set(jnp.int32(e))
            ak_ = ak_.at[na_].set(best_k)
            return (l_, ae_, ak_, na_ + jnp.int32(1))

        return lax.cond(is_act, _do, lambda st: st, (loads_, act_e_, act_k_, n_act))

    loads, act_e, act_k, n_act = lax.fori_loop(
        0, e_tot, _pass1, (loads, act_e, act_k, jnp.int32(0))
    )

    def _pass2(i, state):
        l_, ak_ = state
        e = act_e[i]
        ck = ak_[i]
        cr = owners[e, ck]
        best_k = ck
        best_r = cr
        best_l = l_[cr] - jnp.int32(1)
        for k in range(r_cnt):
            rk = owners[e, k]
            lk = l_[rk]
            take = (jnp.int32(k) != ck) & (lk < best_l)
            best_k = jnp.where(take, jnp.int32(k), best_k)
            best_r = jnp.where(take, rk, best_r)
            best_l = jnp.where(take, lk, best_l)

        def _move(st):
            ll, aa = st
            ll = ll.at[cr].set(ll[cr] - jnp.int32(1))
            ll = ll.at[best_r].set(ll[best_r] + jnp.int32(1))
            aa = aa.at[i].set(best_k)
            return (ll, aa)

        return lax.cond(best_k != ck, _move, lambda st: st, (l_, ak_))

    loads, act_k = lax.fori_loop(0, n_act, _pass2, (loads, act_k))

    my_r = my_ep_rank.reshape(()).astype(jnp.int32)
    local_active = jnp.zeros((n_prim * r_cnt,), dtype=jnp.int32)

    def _collect(i, la):
        e = act_e[i]
        ck = act_k[i]
        slot = ck * n_prim + (e - (e // n_prim) * n_prim)
        return lax.cond(
            owners[e, ck] == my_r,
            lambda a: a.at[slot].set(jnp.int32(1)),
            lambda a: a,
            la,
        )

    return lax.fori_loop(0, n_act, _collect, local_active)


def _decode_ue8m0_bf16(scale_u8: jax.Array) -> jax.Array:
    """Decode compact UE8M0 uint8 bytes ``[blocks, tn]`` to ``[blocks, 1, tn]`` bf16.

    BF16 shares FP32's top 16 bits ([1 sign | 8 exp | 7 mant]), so shifting in
    packed uint16 is bit-identical to uint32->fp32->bf16 for all 256 byte values
    (including subnormal 0 -> 0x0040 = 2^-127) at 2x VPU width.
    """
    u16 = scale_u8.astype(jnp.uint16)
    bits = jnp.where(
        u16 == 0,
        jnp.uint16(1 << 6),
        lax.shift_left(u16, jnp.uint16(7)),
    )
    return lax.bitcast_convert_type(bits, jnp.bfloat16)[:, None, :]


def _run_vmem_moe_active_loop(
    count: jax.Array,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    active_ids_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    m: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
) -> None:
    """Shared cross-expert double-buffered VMEM MoE inner loop for ``count`` experts."""
    expert_columns = lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)
    inv_h = 1.0 / float(h)
    n_blocks = inter // ib
    k_blocks = tk // 32
    ib_blocks = ib // 32
    # Prefetch the next active expert's block 0 during the current expert's
    # last block. The prefetch is unconditional (index clamped to the last
    # active expert) and the one dangling copy is drained after the loop, so
    # every DMA start has exactly one matching wait on every path. Needs an
    # even block count so the prefetch lands in slot 0, where block 0 reads.
    cross_expert_prefetch = n_blocks % 2 == 0

    def _block_copies(e, b_idx: int, slot: int):
        ib_sl = pl.ds(b_idx * ib, ib)
        s2_sl = pl.ds(b_idx * ib_blocks, ib_blocks)
        return (
            pltpu.make_async_copy(
                w1_hbm.at[e, :, ib_sl], w1_buf.at[slot], sem_ref.at[slot, 0]
            ),
            pltpu.make_async_copy(
                s1_hbm.at[e, :, ib_sl], s1_buf.at[slot], sem_ref.at[slot, 1]
            ),
            pltpu.make_async_copy(
                w2_hbm.at[e, ib_sl, :], w2_buf.at[slot], sem_ref.at[slot, 2]
            ),
            pltpu.make_async_copy(
                s2_hbm.at[e, s2_sl, :], s2_buf.at[slot], sem_ref.at[slot, 3]
            ),
        )

    def _run_one_expert(step, _):
        e = active_ids_ref[step]
        coeff = jnp.sum(
            jnp.where(expert_columns == e, coeff_ref[...], 0.0),
            axis=1,
            keepdims=True,
        )

        if not cross_expert_prefetch:
            for c in _block_copies(e, 0, 0):
                c.start()

        sum_sq = jnp.zeros((m, 1), dtype=jnp.float32)
        for b_idx in range(n_blocks):
            slot = b_idx & 1
            if b_idx + 1 < n_blocks:
                for c in _block_copies(e, b_idx + 1, slot ^ 1):
                    c.start()
            elif cross_expert_prefetch:
                # Overlap expert e's last block + RMSNorm with the next expert's
                # block 0 DMA (clamped; the extra copy is drained after the loop).
                e_next = active_ids_ref[jnp.minimum(step + 1, count - 1)]
                for c in _block_copies(e_next, 0, slot ^ 1):
                    c.start()

            for c in _block_copies(e, b_idx, slot):
                c.wait()

            # W1 block: configurable inner sub-tile (default 1024 measured 42.3us vs
            # 256 45.3us on wave2b/2c; override ERGO_VMEM_MOE_SUBTILE=256|512|1024).
            # Scale loads stay at tk=1024 (32 uint8 rows) to satisfy TPU uint8 sublane tiling.
            tib = min(_ERGO_VMEM_MOE_SUBTILE, ib)
            tk_sub = min(_ERGO_VMEM_MOE_SUBTILE, tk)
            tk_sub_blocks = tk_sub // 32
            n_tib = ib // tib
            act_subs = []
            for ji in range(n_tib):
                j_sl = pl.ds(ji * tib, tib)
                acc1 = jnp.zeros((m, tib), dtype=jnp.float32)
                for k in range(0, h, tk):
                    s_sl = pl.ds(k // 32, k_blocks)
                    s1_blk = _decode_ue8m0_bf16(s1_buf[slot, s_sl, j_sl])
                    for kk in range(0, tk, tk_sub):
                        k_sl = pl.ds(k + kk, tk_sub)
                        sb = kk // 32
                        w1_deq = (
                            w1_buf[slot, k_sl, j_sl]
                            .astype(jnp.bfloat16)
                            .reshape(tk_sub_blocks, 32, tib)
                            * s1_blk[sb : sb + tk_sub_blocks]
                        ).reshape(tk_sub, tib)
                        acc1 = acc1 + jnp.matmul(
                            x_ref[:, k_sl], w1_deq, preferred_element_type=jnp.float32
                        )
                act_subs.append(
                    jnp.square(
                        jax.nn.relu(acc1.astype(jnp.bfloat16).astype(jnp.float32))
                    ).astype(jnp.bfloat16)
                )

            # W2 block: skip y_e_ref zero-fill/read on b_idx==0 (-1 MB VMEM/exp) and
            # fuse BF16 round + RMSNorm sum_sq into last block (-0.5 MB/exp).
            is_first = b_idx == 0
            is_last = b_idx == n_blocks - 1
            tib_blocks = tib // 32
            tn2_sub = min(_ERGO_VMEM_MOE_SUBTILE, tn2)
            for n in range(0, h, tn2_sub):
                n_sl = pl.ds(n, tn2_sub)
                s2_blk = _decode_ue8m0_bf16(s2_buf[slot, :, n_sl])
                acc_n = (
                    jnp.zeros((m, tn2_sub), dtype=jnp.float32)
                    if is_first
                    else y_e_ref[:, n_sl]
                )
                for ji in range(n_tib):
                    j_sl = pl.ds(ji * tib, tib)
                    sb = ji * tib_blocks
                    w2_deq = (
                        w2_buf[slot, j_sl, n_sl]
                        .astype(jnp.bfloat16)
                        .reshape(tib_blocks, 32, tn2_sub)
                        * s2_blk[sb : sb + tib_blocks]
                    ).reshape(tib, tn2_sub)
                    acc_n = acc_n + jnp.matmul(
                        act_subs[ji], w2_deq, preferred_element_type=jnp.float32
                    )
                if is_last:
                    y_bf16_f32 = acc_n.astype(jnp.bfloat16).astype(jnp.float32)
                    y_e_ref[:, n_sl] = y_bf16_f32
                    sum_sq = sum_sq + jnp.sum(
                        jnp.square(y_bf16_f32), axis=-1, keepdims=True
                    )
                else:
                    y_e_ref[:, n_sl] = acc_n

        # Per-expert FP32 RMSNorm (y_e_ref already BF16-rounded) + weighted sum.
        rstd = lax.rsqrt(sum_sq * inv_h + eps)
        for n in range(0, h, tn2):
            n_sl = pl.ds(n, tn2)
            y_norm = (
                y_e_ref[:, n_sl] * rstd * norm_scale_ref[pl.ds(e, 1), n_sl]
            ).astype(jnp.bfloat16)
            out_acc_ref[:, n_sl] = out_acc_ref[:, n_sl] + jnp.where(
                coeff != 0.0, y_norm.astype(jnp.float32) * coeff, 0.0
            )
        return None

    def _run_active():
        out_acc_ref[...] = jnp.zeros((m, h), dtype=jnp.float32)
        if cross_expert_prefetch:
            e0 = active_ids_ref[0]
            for c in _block_copies(e0, 0, 0):
                c.start()
        lax.fori_loop(0, count, _run_one_expert, None)
        if cross_expert_prefetch:
            # Drain the clamped prefetch issued by the last active expert.
            e_last = active_ids_ref[count - 1]
            for c in _block_copies(e_last, 0, 0):
                c.wait()
        out_ref[...] = out_acc_ref[...].astype(jnp.bfloat16)

    def _run_empty():
        out_ref[...] = jnp.zeros((m, h), dtype=jnp.bfloat16)

    lax.cond(count > 0, _run_active, _run_empty)


def _ergo_small_batch_vmem_moe_kernel(
    active_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    active_ids_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    m: int,
    h: int,
    inter: int,
    experts: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
) -> None:
    """Cross-expert double-buffered VMEM MoE for Ergo MXFP8/MXFP4 (R=1)."""

    def compact(e, count):
        @pl.when(active_ref[e] != 0)
        def record():
            active_ids_ref[count] = e

        return count + (active_ref[e] != 0).astype(jnp.int32)

    count = lax.fori_loop(0, experts, compact, jnp.int32(0))
    _run_vmem_moe_active_loop(
        count,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        y_e_ref,
        out_acc_ref,
        active_ids_ref,
        sem_ref,
        m=m,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
    )


def _ergo_replicated_vmem_moe_kernel(
    global_active_ref: jax.Ref,
    owners_flat_ref: jax.Ref,
    rank_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    active_ids_ref: jax.Ref,
    sem_ref: jax.Ref,
    loads_ref: jax.Ref,
    act_e_ref: jax.Ref,
    act_k_ref: jax.Ref,
    *,
    m: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    ep_size: int,
    n_prim: int,
    r_cnt: int,
) -> None:
    """In-kernel 2-pass SMEM deterministic R-choice load balancer + VMEM MoE.

    Runs on the TPU scalar core (~0.5 us) with zero extra ICI or kernel launch.
    Pass 1 assigns each active global expert to its least-loaded owner rank;
    Pass 2 performs one local-swap refinement over active experts only (cutting
    EP=32 R=2 max_act from 3.58 -> 2.03 vs theoretical floor ceil(39/32) = 2).
    """
    e_tot = ep_size * n_prim
    my_rank = rank_ref[0]

    def _zero_load(r, _):
        loads_ref[r] = jnp.int32(0)
        return None

    lax.fori_loop(0, ep_size, _zero_load, None)

    def _pass1(e, n_act):
        is_act = global_active_ref[e] != 0

        @pl.when(is_act)
        def _assign():
            base = e * r_cnt
            best_k = jnp.int32(0)
            best_r = owners_flat_ref[base]
            best_l = loads_ref[best_r]
            for k in range(1, r_cnt):
                rk = owners_flat_ref[base + k]
                lk = loads_ref[rk]
                take = lk < best_l
                best_k = jnp.where(take, jnp.int32(k), best_k)
                best_r = jnp.where(take, rk, best_r)
                best_l = jnp.where(take, lk, best_l)
            loads_ref[best_r] = best_l + jnp.int32(1)
            act_e_ref[n_act] = e
            act_k_ref[n_act] = best_k

        return n_act + is_act.astype(jnp.int32)

    n_act = lax.fori_loop(0, e_tot, _pass1, jnp.int32(0))

    def _pass2(i, _):
        e = act_e_ref[i]
        ck = act_k_ref[i]
        base = e * r_cnt
        cr = owners_flat_ref[base + ck]
        best_k = ck
        best_r = cr
        best_l = loads_ref[cr] - jnp.int32(1)
        for k in range(r_cnt):
            rk = owners_flat_ref[base + k]
            lk = loads_ref[rk]
            take = (jnp.int32(k) != ck) & (lk < best_l)
            best_k = jnp.where(take, jnp.int32(k), best_k)
            best_r = jnp.where(take, rk, best_r)
            best_l = jnp.where(take, lk, best_l)

        @pl.when(best_k != ck)
        def _move():
            loads_ref[cr] = loads_ref[cr] - jnp.int32(1)
            loads_ref[best_r] = loads_ref[best_r] + jnp.int32(1)
            act_k_ref[i] = best_k

        return None

    def _collect(i, cnt):
        e = act_e_ref[i]
        ck = act_k_ref[i]
        is_mine = owners_flat_ref[e * r_cnt + ck] == my_rank

        @pl.when(is_mine)
        def _rec():
            active_ids_ref[cnt] = ck * n_prim + (e - (e // n_prim) * n_prim)

        return cnt + is_mine.astype(jnp.int32)

    def _run_pass2_and_collect():
        lax.fori_loop(0, n_act, _pass2, None)
        return lax.fori_loop(0, n_act, _collect, jnp.int32(0))

    count = lax.cond(
        n_act > 0, _run_pass2_and_collect, lambda: jnp.int32(0)
    )
    _run_vmem_moe_active_loop(
        count,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        y_e_ref,
        out_acc_ref,
        active_ids_ref,
        sem_ref,
        m=m,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
    )


def can_use_ergo_small_batch_vmem_moe(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    *,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None,
) -> bool:
    """Check whether Ergo small-batch VMEM MoE (T <= 16, MXFP8/MXFP4) applies."""
    if not _ERGO_SMALL_BATCH_VMEM_MOE:
        return False
    if activation != "relu2_no_mul" or expert_output_norm_scale is None:
        return False
    if w1_bias is not None or w2_bias is not None:
        return False
    if w1_scale is None or w2_scale is None:
        return False
    if w1_scale.dtype != jnp.uint8 or w2_scale.dtype != jnp.uint8:
        return False
    if w1_scale.ndim != 3 or w2_scale.ndim != 3:
        return False
    if hidden_states.dtype != jnp.bfloat16 or hidden_states.ndim != 2:
        return False
    if rhs_quant_dtype not in (None, jnp.float8_e4m3fn, jnp.float4_e2m1fn):
        return False
    if w1.dtype not in (jnp.float8_e4m3fn, jnp.float4_e2m1fn) or w2.dtype != w1.dtype:
        return False
    m, h = hidden_states.shape
    e, k1, inter = w1.shape
    if not (0 < m <= _ERGO_VMEM_MOE_MAX_TOKENS and 0 < e <= 128):
        return False
    if k1 != h or w2.shape != (e, inter, h):
        return False
    if expert_output_norm_scale.shape != (e, h):
        return False
    if h % 1024 != 0 or inter % 1024 != 0:
        return False
    if w1_scale.shape != (e, h // 32, inter) or w2_scale.shape != (e, inter // 32, h):
        return False
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        return False
    w_bits = jax.dtypes.itemsize_bits(w1.dtype)
    ib = min(_ERGO_VMEM_MOE_IB, inter)
    if inter % ib != 0 or ib % 32 != 0:
        return False
    m_pad = max(16, -(-m // 16) * 16)
    # 2-slot ring: 2 * (w1[H,ib] + w2[ib,H] + s1[H/32,ib] + s2[ib/32,H])
    # + [E,H] f32 norm scale + per-row x/y/out_acc + 6 MB headroom.
    req = (
        2 * (h * ib + ib * h) * w_bits // 8
        + 2 * ((h // 32) * ib + (ib // 32) * h)
        + e * h * 4
        + m_pad * (h * 10)
        + 6 * 1024 * 1024
    )
    return req <= int(tpu_info.vmem_capacity_bytes * 0.85)


def ergo_small_batch_vmem_moe(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    local_ids: jax.Array,
    expert_output_norm_scale: jax.Array,
    eps: float,
    *,
    interpret: bool = False,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    my_ep_rank: jax.Array | None = None,
) -> jax.Array:
    """Execute Ergo small-batch VMEM MoE (MXFP8/MXFP4) without permutation.

    When ``ep_num_replicas > 1``, ``local_ids`` must carry **global** expert IDs
    ``[0, ep_size * n_prim)`` (identical across all EP ranks), ``my_ep_rank``
    carries this rank's traced scalar EP rank, and ``w1/w2/scales/norm_scale``
    hold ``n_prim * ep_num_replicas`` orthogonal replicated experts. Every rank
    runs an identical 2-pass SMEM deterministic R-choice assignment inside the
    kernel (~0.5 us scalar core, zero extra ICI).
    """
    num_tokens, h = hidden_states.shape
    experts, _, inter = w1.shape
    m = max(16, -(-num_tokens // 16) * 16)
    e_pad = 128
    ib = min(_ERGO_VMEM_MOE_IB, inter)
    tk = min(1024, h)
    tn2 = min(1024, h)

    x_pad = jnp.pad(hidden_states, ((0, m - num_tokens), (0, 0)))
    # 2D [E_pad, H] f32: E rows padded to sublane multiple of 8 for Mosaic VMEM
    # alignment (no-op for E=8, 16, 24, 32).
    norm_scale_2d = expert_output_norm_scale.astype(jnp.float32)
    e_norm_pad = max(8, -(-experts // 8) * 8)
    if e_norm_pad > experts:
        norm_scale_2d = jnp.pad(norm_scale_2d, ((0, e_norm_pad - experts), (0, 0)))

    if interpret:
        vmem_limit = None
    else:
        vmem_limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.85)

    compiler_params = (
        pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
        )
        if vmem_limit is not None
        else None
    )
    base_in_specs = [
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    base_scratch = [
        pltpu.VMEM((2, h, ib), w1.dtype),
        pltpu.VMEM((2, h // 32, ib), jnp.uint8),
        pltpu.VMEM((2, ib, h), w2.dtype),
        pltpu.VMEM((2, ib // 32, h), jnp.uint8),
        pltpu.VMEM((m, h), jnp.float32),
        pltpu.VMEM((m, h), jnp.float32),
        pltpu.SMEM((experts,), jnp.int32),
        pltpu.SemaphoreType.DMA((2, 4)),
    ]

    if ep_num_replicas > 1:
        assert my_ep_rank is not None
        assert experts % ep_num_replicas == 0
        n_prim = experts // ep_num_replicas
        e_tot = n_prim * ep_size
        shifts = build_ergo_replica_shifts(e_tot, ep_size, ep_num_replicas)
        owners = build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas)
        owners_flat = jnp.asarray(
            [owners[e][k] for e in range(e_tot) for k in range(ep_num_replicas)],
            dtype=jnp.int32,
        )
        shifts_flat = jnp.asarray(
            [shifts[k][j] for k in range(ep_num_replicas) for j in range(n_prim)],
            dtype=jnp.int32,
        )
        j_flat = jnp.asarray(
            [j for _ in range(ep_num_replicas) for j in range(n_prim)],
            dtype=jnp.int32,
        )
        rank_scalar = my_ep_rank.reshape(()).astype(jnp.int32)
        rank_1d = rank_scalar[None]
        my_expert_ids = (
            (rank_scalar + ep_size - shifts_flat) % ep_size
        ) * n_prim + j_flat

        valid = (local_ids >= 0) & (local_ids < e_tot) & (topk_weights != 0)
        safe_ids = jnp.where(valid, local_ids, 0)
        safe_w = jnp.where(valid, topk_weights.astype(jnp.float32), 0.0)
        match = valid[:, :, None] & (
            safe_ids[:, :, None] == my_expert_ids[None, None, :]
        )
        coeff = jnp.sum(jnp.where(match, safe_w[:, :, None], 0.0), axis=1)
        global_active = jnp.any(
            valid[:, :, None]
            & (
                safe_ids[:, :, None]
                == jnp.arange(e_tot, dtype=jnp.int32)[None, None, :]
            ),
            axis=(0, 1),
        ).astype(jnp.int32)
        coeff_pad = jnp.pad(coeff, ((0, m - num_tokens), (0, e_pad - experts)))
        out_pad = pl.pallas_call(
            functools.partial(
                _ergo_replicated_vmem_moe_kernel,
                m=m,
                h=h,
                inter=inter,
                ib=ib,
                tk=tk,
                tn2=tn2,
                eps=float(eps),
                ep_size=ep_size,
                n_prim=n_prim,
                r_cnt=ep_num_replicas,
            ),
            out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                in_specs=base_in_specs,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    *base_scratch,
                    pltpu.SMEM((ep_size,), jnp.int32),
                    pltpu.SMEM((e_tot,), jnp.int32),
                    pltpu.SMEM((e_tot,), jnp.int32),
                ],
            ),
            compiler_params=compiler_params,
            interpret=interpret,
            name=(
                f"ergo_rep_vmem_moe_r{ep_num_replicas}_ep{ep_size}"
                f"_e{experts}_h{h}_i{inter}"
            ),
        )(
            global_active,
            owners_flat,
            rank_1d,
            x_pad,
            coeff_pad,
            norm_scale_2d,
            w1,
            w1_scale,
            w2,
            w2_scale,
        )
        return out_pad[:num_tokens]

    valid = (local_ids >= 0) & (local_ids < experts) & (topk_weights != 0)
    safe_ids = jnp.where(valid, local_ids, 0)
    safe_w = jnp.where(valid, topk_weights.astype(jnp.float32), 0.0)
    onehot = jax.nn.one_hot(safe_ids, experts, dtype=jnp.float32)
    coeff = (onehot * safe_w[..., None]).sum(axis=1)  # [num_tokens, experts]
    active = jnp.any(
        valid[:, :, None]
        & (safe_ids[:, :, None] == jnp.arange(experts, dtype=jnp.int32)[None, None, :]),
        axis=(0, 1),
    ).astype(jnp.int32)
    coeff_pad = jnp.pad(coeff, ((0, m - num_tokens), (0, e_pad - experts)))

    out_pad = pl.pallas_call(
        functools.partial(
            _ergo_small_batch_vmem_moe_kernel,
            m=m,
            h=h,
            inter=inter,
            experts=experts,
            ib=ib,
            tk=tk,
            tn2=tn2,
            eps=float(eps),
        ),
        out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=base_in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=base_scratch,
        ),
        compiler_params=compiler_params,
        interpret=interpret,
        name=f"ergo_small_batch_vmem_moe_e{experts}_h{h}_i{inter}",
    )(active, x_pad, coeff_pad, norm_scale_2d, w1, w1_scale, w2, w2_scale)
    return out_pad[:num_tokens]


def moe_gmm(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    group_sizes: jax.Array,
    argsort_revert_indices: jax.Array,
    topk_weights_flat: jax.Array,
    valid_mask_flat: jax.Array,
    token_indices_sorted: jax.Array,
    *,
    activation: str,
    num_tokens: int,
    topk: int,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    expert_output_norm_eps: float = 1e-12,
    expected_m: int | None = None,
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    The valid-mask gating below is a no-op for non-EP runs without
    padded-token skipping (mask is all True); with skipping it also zeroes
    the contributions of the dropped padded routes. It keeps the single code
    path uniform for both EP and non-EP.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)

    if activation == "relu2_no_mul":
        gmm1_res = gmm_wrapper(
            x,
            w1,
            w1_scale,
            w1_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            preferred_element_type=x.dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            expected_m=expected_m,
        )
    else:
        gmm1_res = gmm_wrapper(
            x,
            w1,
            w1_scale,
            w1_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            expected_m=expected_m,
        )
    packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)
    gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))

    gmm2_res = gmm_wrapper(
        gmm1_res,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        expected_m=expected_m,
    )
    if expert_output_norm_scale is not None:
        gmm2_res = expert_major_rms_norm(
            gmm2_res,
            expert_output_norm_scale,
            group_sizes,
            expert_output_norm_eps,
        )
    # The destination-major kernel packs source indices into 20 bits and
    # processes 16-lane SparseCore tiles.
    use_local_ragged_combine = (
        # Local SparseCore path; route-pair metadata needs at least two routes.
        use_sparse_core
        and not use_ep
        and topk >= 2
        # TensorCore combine handles top-8 batches.
        and topk != 8
        # Honor the configured SparseCore dispatch cutoff.
        and argsort_revert_indices.size > onehot_moe_permute_threshold
        # BF16 kernel input.
        and gmm2_res.dtype == jnp.bfloat16
        # Packed source-index capacity.
        and gmm2_res.shape[0] <= 1 << 20
    )
    if use_local_ragged_combine:
        try:
            tpu_info = pltpu.get_tpu_info()
        except ValueError:
            # get_tpu_info raises for unsupported device kinds (e.g. CPU hosts).
            tpu_info = None
        sc_info = get_sparse_core_info(tpu_info)
        # Lane-aligned width, 16-lane SparseCore, and v3's own cutoff (two
        # BF16 buffers use at least 60% of VMEM).
        if (
            sc_info is not None
            and sc_info.num_lanes == 16
            and gmm2_res.shape[-1] % tpu_info.num_lanes == 0
            and gmm2_res.size * 4 >= tpu_info.vmem_capacity_bytes * 0.6
        ):
            # The kernel pads destination tokens to one 64-token block per
            # SparseCore row partition: require at least one full block and
            # padding of at most half the batch.
            alignment = token_block_alignment(gmm2_res.shape[-1], tpu_info)
            padded_tokens = -(-num_tokens // alignment) * alignment
            if num_tokens >= alignment and padded_tokens * 2 <= num_tokens * 3:
                return ragged_gather_reduce_v3(
                    gmm2_res,
                    argsort_revert_indices,
                    topk_weights_flat,
                    valid_mask_flat,
                    reduce_group_size=topk,
                ).astype(x.dtype)
    if use_ep and use_sparse_core:
        if argsort_revert_indices.size <= onehot_moe_permute_threshold:
            # Use onehot + matmul for unpermutation, which can be faster
            # for small batch size.
            # `argsort_revert_indices` is the inverse of the sort, so scattering
            # through it is the gather by the (unmaterialised) forward one.
            topk_weights_sorted = (
                jnp.zeros_like(topk_weights_flat)
                .at[argsort_revert_indices]
                .set(topk_weights_flat)
            )
            valid_count = group_sizes.sum(dtype=jnp.int32)[None]
            if (
                envs.TPU_MOE_OWNER_OUTPUT_MODE.lower() == "on"
                and can_use_blockwise_onehot_unpermute(
                    gmm2_res,
                    token_indices_sorted,
                    topk_weights_sorted,
                    valid_count,
                    num_tokens=num_tokens,
                )
            ):
                logger.info_once(
                    "Selected owner_output blockwise one-hot unpermute: "
                    "routes=%d hidden=%d tokens=%d",
                    gmm2_res.shape[0],
                    gmm2_res.shape[1],
                    num_tokens,
                )
                return blockwise_onehot_unpermute(
                    gmm2_res,
                    token_indices_sorted,
                    topk_weights_sorted,
                    valid_count,
                    num_tokens=num_tokens,
                ).astype(x.dtype)
            # Rows past the computed prefix (non-local experts under EP,
            # skipped padded tokens) are never written by the GMM; zero them
            # so stale NaNs cannot spread through the matmul (0 * NaN == NaN).
            computed = jnp.arange(gmm2_res.shape[0], dtype=jnp.int32) < group_sizes.sum(
                dtype=jnp.int32
            )
            gmm2_res = jnp.where(computed[:, None], gmm2_res, 0)
            revert_indices = argsort_revert_indices.reshape(num_tokens, topk)
            onehot = jax.nn.one_hot(
                revert_indices, argsort_revert_indices.size, dtype=gmm2_res.dtype
            )
            combine = (onehot * topk_weights[..., None] * valid_mask[..., None]).sum(
                axis=1
            )
            return (combine @ gmm2_res).astype(x.dtype)
        return ragged_gather_reduce(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
        ).astype(x.dtype)

    token_hidden = gmm2_res[argsort_revert_indices]
    token_topk_hidden = token_hidden.reshape((num_tokens, topk, gmm2_res.shape[-1]))
    token_topk_hidden = token_topk_hidden * jnp.expand_dims(topk_weights, axis=-1)
    token_topk_hidden = jnp.where(valid_mask[:, :, None], token_topk_hidden, 0)
    # FP32 top-k weights can promote BF16 outputs; keep the custom-op dtype.
    return token_topk_hidden.sum(axis=1).astype(x.dtype)


def moe_gmm_rows(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    group_sizes: jax.Array,
    argsort_revert_indices: jax.Array,
    valid_mask_flat: jax.Array,
    *,
    activation: str,
    num_tokens: int,
    topk: int,
    rhs_quant_dtype: jnp.dtype | None = None,
) -> jax.Array:
    """Run grouped GEMM and return one row per token and selected expert.

    The rows are [num_tokens, topk, N] before the weighted sum, so a model can
    transform each expert's output first. The activation runs in FP32 between
    the two GEMMs, whose outputs round to the activation dtype.
    """
    if activation not in ("silu", "relu2_no_mul"):
        raise NotImplementedError(
            f"Expert rows support silu and relu2_no_mul, got {activation}"
        )
    group_offset = jnp.array([0], dtype=jnp.int32)
    gmm1_out = gmm_wrapper(
        x,
        w1,
        w1_scale,
        w1_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    if activation == "silu":
        gate, up = jnp.split(gmm1_out, 2, axis=-1)
        activated = (
            jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)
        ).astype(x.dtype)
    else:
        activated = jnp.square(jax.nn.relu(gmm1_out.astype(jnp.float32))).astype(
            x.dtype
        )
    rows = gmm_wrapper(
        activated,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    rows = jnp.where(valid_mask_flat[:, None], rows[argsort_revert_indices], 0)
    return rows.reshape(num_tokens, topk, rows.shape[-1])


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "activation",
        "use_ep",
        "use_sparse_core",
        "onehot_moe_permute_threshold",
        "rhs_quant_dtype",
        "skip_padded_tokens",
        "topk_weights_float32",
        "return_rows",
        "expert_output_norm_eps",
        "ep_num_replicas",
        "ep_size",
    ),
)
def fused_moe_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    row_info: jax.Array | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
) -> jax.Array:
    """Run MoE with precomputed expert ids and weights.

    For linear EP placement, ``experts_start`` is the first global expert id
    owned by this shard, passed as a 0-d int32 array (real traced data, not a
    Python int/compile-time constant -- every EP rank owns a different value,
    and binding it as a constant would make each rank JIT-compile a
    structurally different program under the same custom-op name, which
    desyncs the in-graph EP collectives). The kernel remaps global ids to
    local ids with an elementwise subtract and masks non-local experts.
    ``use_ep`` is a static flag enabling EP routing (identical across ranks,
    safe to bind as a compile-time constant); ``use_sparse_core`` is a static
    flag selecting the #193 SparseCore ragged gather/gather-reduce (vs the
    pre-#193 plain-JAX path).

    For packed weights, `rhs_quant_dtype` is used to specify the logical dtype of the
    weights. Currently, only INT4 logical weights packed inside INT32 or UINT32 carrier
    containers are supported. Weights must be packed along the contracting dimension
    (K-axis) in LSB-first order.

    With ``return_rows``, the result is the unweighted expert rows
    [num_tokens, topk, hidden] (see ``moe_gmm_rows``) instead of their
    weighted sum.
    """

    # Convert 3D scale [experts, blocks, N] to 4D [experts, blocks, 1, N]
    # expected by gmm_v2, except compact uint8 scales which stay 3D.
    if w1_scale is not None and w1_scale.ndim == 3 and w1_scale.dtype != jnp.uint8:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3 and w2_scale.dtype != jnp.uint8:
        w2_scale = jnp.expand_dims(w2_scale, 2)

    num_tokens, hidden_size = hidden_states.shape

    # NVFP4 weights arrive as native float4_e2m1fn in gmm_v2's K-major layout
    # (unpacked once at load; see fused_moe.load_kmajor_fp4). gmm_v2 picks the
    # regime from the block size: block-16 -> W4A16, block >= MXU -> W4A8.
    _, padded_hidden_size, _ = w1.shape
    packing_factor = get_packing_factor(w1.dtype, rhs_quant_dtype)
    padded_hidden_size *= packing_factor

    assert topk_weights.shape == (num_tokens, topk)
    assert topk_ids.shape == (num_tokens, topk)

    # Pin topk_weights to hidden_states.dtype (or float32 under
    # additional_config["tpu_moe_topk_weights_float32"]) so the EP mask, GMM
    # reduce, and `where` propagate appropriately.
    topk_weights = topk_weights.astype(
        jnp.float32 if topk_weights_float32 else hidden_states.dtype
    )

    if use_ep and use_sparse_core and num_tokens * topk <= onehot_moe_permute_threshold:
        # The one-hot permute and unpermute are matmuls across all tokens, and
        # 0 * NaN == NaN: one token with a non-finite hidden state or routing
        # weight would turn every token's output into NaN. Zero those values
        # so the damage stays with that token.
        hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0)
        topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)

    if (
        ep_num_replicas > 1
        and use_ep
        and experts_start is not None
        and ep_size > 1
    ):
        n_prim = w1.shape[0] // ep_num_replicas
        if (
            row_info is None
            and not return_rows
            and expert_output_norm_scale is not None
            and num_tokens <= _ERGO_EXPERT_REPLICAS_MAX_TOKENS
            and can_use_ergo_small_batch_vmem_moe(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                w1_bias,
                w2_bias,
                expert_output_norm_scale,
                activation=activation,
                rhs_quant_dtype=rhs_quant_dtype,
            )
        ):
            logger.info_once(
                "Selected Ergo replicated load-balanced VMEM MoE kernel "
                "(replicas=%d, ep_size=%d, local_e=%d)",
                ep_num_replicas,
                ep_size,
                w1.shape[0],
            )
            assert w1_scale is not None and w2_scale is not None
            my_ep_rank = experts_start // jnp.int32(n_prim)
            return ergo_small_batch_vmem_moe(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                expert_output_norm_scale,
                expert_output_norm_eps,
                ep_num_replicas=ep_num_replicas,
                ep_size=ep_size,
                my_ep_rank=my_ep_rank,
            )
        # Large buckets route ONLY to primary [0..n_prim) experts without slicing
        # w1/w2 (XLA materializes w1[:n_prim] as a 59.4 ms/step 18 GB HBM copy!).
        # Replica slots [n_prim..n_prim*R) receive group_sizes==0 and are skipped
        # with zero DMA and zero compute by vmem_moe, gmm_v2, and expert_major_rms_norm.
        active_local_experts = n_prim
    else:
        active_local_experts = w1.shape[0]

    if use_ep and experts_start is not None:
        local_ids = topk_ids - experts_start
        valid = (local_ids >= 0) & (local_ids < active_local_experts)
        topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
        topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    # The row-count filter (``row_info``) is implemented only in the routed
    # path below; BF16 does not reach the dense-expert kernel today (it admits
    # FP8 weights only), and the first condition keeps it that way if that
    # changes.
    if (
        row_info is None
        and not return_rows
        and expert_output_norm_scale is not None
        and can_use_ergo_small_batch_vmem_moe(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            w1_bias,
            w2_bias,
            expert_output_norm_scale,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
        )
    ):
        logger.info_once("Selected Ergo small-batch no-permute VMEM MoE kernel")
        assert w1_scale is not None and w2_scale is not None
        return ergo_small_batch_vmem_moe(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_norm_scale,
            expert_output_norm_eps,
        )

    if (
        row_info is None
        and not return_rows
        and expert_output_norm_scale is None
        and 0 < num_tokens <= _DENSE_EXPERT_THRESHOLD
        and can_use_dense_expert(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            w1_bias,
            w2_bias,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
        )
    ):
        logger.info_once("Selected experimental dense-expert decode MoE")
        return dense_expert_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
        )

    (
        x,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
    ) = prepare_routed_gmm_inputs(
        hidden_states,
        topk_ids,
        topk_weights,
        local_num_experts=active_local_experts,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        skip_padded_tokens=skip_padded_tokens,
        row_info=row_info,
    )
    if active_local_experts < w1.shape[0]:
        group_sizes = jnp.pad(group_sizes, (0, w1.shape[0] - active_local_experts))
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    if return_rows:
        rows = moe_gmm_rows(
            x,
            w1,
            w1_scale,
            w1_bias,
            w2,
            w2_scale,
            w2_bias,
            group_sizes,
            argsort_revert_indices,
            valid_mask,
            activation=activation,
            num_tokens=num_tokens,
            topk=topk,
            rhs_quant_dtype=rhs_quant_dtype,
        )
        return rows[..., :hidden_size]
    expected_m = (
        max(1, (num_tokens * topk + ep_size - 1) // ep_size)
        if use_ep and ep_size > 1
        else None
    )
    if expected_m is not None and active_local_experts < w1.shape[0]:
        # Prefill routes only to primary [0..active_local_experts) experts while
        # w1 retains [n_prim * R] shape to avoid a 59ms slice copy. Scale
        # expected_m by R so gmm_v2's avg_g = eff_m / size_group matches R=1
        # (preserving tile_m=64 and full-K prefill regime instead of decode!).
        expected_m = min(
            x.shape[0], expected_m * (w1.shape[0] // active_local_experts)
        )
    x = moe_gmm(
        x,
        w1,
        w1_scale,
        w1_bias,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
        activation=activation,
        num_tokens=num_tokens,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        expert_output_norm_scale=expert_output_norm_scale,
        expert_output_norm_eps=expert_output_norm_eps,
        expected_m=expected_m,
    )
    return x[:num_tokens, :hidden_size]


def _quantize_rows_fp8_block(
    x: jax.Array, block_size: int = 128
) -> tuple[jax.Array, jax.Array]:
    """Quantize ``[M, H]`` BF16 rows into blockwise E4M3 (bitcast ``int8``) + BF16 scales."""
    m, h = x.shape
    nb = h // block_size
    xb = x.reshape(m, nb, block_size).astype(jnp.float32)
    amax = jnp.max(jnp.abs(xb), axis=-1)
    fp8_max = jnp.float32(jnp.finfo(jnp.float8_e4m3fn).max)
    scale = jnp.maximum(amax / fp8_max, jnp.float32(1e-12)).astype(jnp.bfloat16)
    inv_scale = (jnp.float32(1.0) / scale.astype(jnp.float32))[..., None]
    q = jnp.clip(xb * inv_scale, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
    return lax.bitcast_convert_type(q.reshape(m, h), jnp.int8), scale


def _dequantize_rows_fp8_block(
    q_i8: jax.Array,
    scale: jax.Array,
    out_dtype: jnp.dtype,
    block_size: int = 128,
) -> jax.Array:
    """Inverse of ``_quantize_rows_fp8_block``."""
    m, h = q_i8.shape
    nb = h // block_size
    q_f32 = lax.bitcast_convert_type(q_i8, jnp.float8_e4m3fn).astype(jnp.float32)
    return (
        q_f32.reshape(m, nb, block_size) * scale.astype(jnp.float32)[..., None]
    ).reshape(m, h).astype(out_dtype)


def _quantize_prefix_fp8_block(
    x: jax.Array,
    valid_count: jax.Array,
    block_size: int = 128,
    block_m: int = 256,
) -> tuple[jax.Array, jax.Array]:
    """Quantize only the first ``valid_count`` rows of ``x`` to blockwise E4M3.

    Avoids spending VPU/HBM bandwidth on the padded tail of ``[cap, H]``
    ``ragged_all_to_all`` buffers when ``total_recv << cap`` (e.g. 4K of 32K).
    Rows at index ``>= ceil(valid_count / block_m) * block_m`` stay zero/one
    and are never read by ``ragged_all_to_all``.
    """
    m, h = x.shape
    if m <= block_m or m % block_m != 0:
        return _quantize_rows_fp8_block(x, block_size=block_size)
    nb = h // block_size
    vc = jnp.clip(valid_count.reshape(()).astype(jnp.int32), 0, m)
    nblk = (vc + jnp.int32(block_m - 1)) // jnp.int32(block_m)
    q0 = jnp.zeros((m, h), dtype=jnp.int8)
    s0 = jnp.ones((m, nb), dtype=jnp.bfloat16)

    def _body(bi, carry):
        q_acc, s_acc = carry
        row = bi * jnp.int32(block_m)
        xb = lax.dynamic_slice(x, (row, 0), (block_m, h))
        qb, sb = _quantize_rows_fp8_block(xb, block_size=block_size)
        q_acc = lax.dynamic_update_slice(q_acc, qb, (row, 0))
        s_acc = lax.dynamic_update_slice(s_acc, sb, (row, 0))
        return q_acc, s_acc

    return lax.fori_loop(jnp.int32(0), nblk, _body, (q0, s0))


def _dequantize_prefix_fp8_block(
    q_i8: jax.Array,
    scale: jax.Array,
    valid_count: jax.Array,
    out_dtype: jnp.dtype,
    block_size: int = 128,
    block_m: int = 256,
) -> jax.Array:
    """Dequantize only the first ``valid_count`` rows of ``(q_i8, scale)``."""
    m, h = q_i8.shape
    if m <= block_m or m % block_m != 0:
        return _dequantize_rows_fp8_block(
            q_i8, scale, out_dtype, block_size=block_size
        )
    nb = h // block_size
    vc = jnp.clip(valid_count.reshape(()).astype(jnp.int32), 0, m)
    nblk = (vc + jnp.int32(block_m - 1)) // jnp.int32(block_m)
    out0 = jnp.zeros((m, h), dtype=out_dtype)

    def _body(bi, out_acc):
        row = bi * jnp.int32(block_m)
        qb = lax.dynamic_slice(q_i8, (row, 0), (block_m, h))
        sb = lax.dynamic_slice(scale, (row, 0), (block_m, nb))
        ob = _dequantize_rows_fp8_block(qb, sb, out_dtype, block_size=block_size)
        return lax.dynamic_update_slice(out_acc, ob, (row, 0))

    return lax.fori_loop(jnp.int32(0), nblk, _body, out0)


_ERGO_HIST_STATE: dict[str, Any] = {}


def _maybe_log_ergo_expert_hist(
    all_e_counts: jax.Array | None,
    ep_to_mesh_arr: jax.Array,
    my_ep_rank: jax.Array | None,
    *,
    t_sp: int,
    e_tot: int,
    ep_num_replicas: int,
    chunks_per_layer: int = 1,
) -> None:
    """Opt-in per-layer global expert routing histogram logger for static EPLB.

    Active ONLY when ``ERGO_LOG_EXPERT_HIST_DIR`` is non-empty and
    ``t_sp >= ERGO_LOG_EXPERT_HIST_MIN_T`` (default 64) with ``ep_num_replicas == 1``.
    Zero ops are emitted into the JAX graph when disabled.

    Touch ``<dir>/RESET`` at any time (e.g., right after precompile finishes)
    to zero accumulators and collect pure AgentX prefill statistics.
    """
    hist_dir = os.environ.get("ERGO_LOG_EXPERT_HIST_DIR", "").strip()
    if not hist_dir or all_e_counts is None or ep_num_replicas != 1:
        return
    min_t = int(os.environ.get("ERGO_LOG_EXPERT_HIST_MIN_T", "64"))
    if t_sp < min_t:
        return

    num_moe_layers = int(os.environ.get("ERGO_LOG_EXPERT_HIST_NUM_LAYERS", "63"))
    first_layer = int(os.environ.get("ERGO_LOG_EXPERT_HIST_FIRST_LAYER", "1"))
    flush_every = max(1, int(os.environ.get("ERGO_LOG_EXPERT_HIST_FLUSH_STEPS", "20")))

    # all_e_counts is [grp, grp, local_e] (or [2, grp, grp, local_e] for tbo2)
    # where the destination axis is indexed by mesh slot. Re-index by
    # ep_to_mesh_arr so the flattened [e_tot] vector is in exact logical
    # checkpoint expert order 0..e_tot-1.
    if all_e_counts.ndim == 4:
        counts_by_slot = jnp.sum(all_e_counts, axis=(0, 1), dtype=jnp.int32)
    else:
        counts_by_slot = jnp.sum(all_e_counts, axis=0, dtype=jnp.int32)
    logical_counts = counts_by_slot[ep_to_mesh_arr].reshape(-1)
    rank_val = (
        my_ep_rank.reshape(()).astype(jnp.int32)
        if my_ep_rank is not None
        else jnp.int32(0)
    )

    def _host_record(counts_np, rank_np):
        if int(rank_np) != 0:
            return
        total = int(counts_np.sum())
        if total <= 0:
            return
        import json as _json
        from pathlib import Path as _Path

        d = _Path(hist_dir)
        state = _ERGO_HIST_STATE.get(hist_dir)
        reset_flag = d / "RESET"
        if state is None or reset_flag.exists():
            d.mkdir(parents=True, exist_ok=True)
            if reset_flag.exists():
                try:
                    reset_flag.unlink()
                except OSError:
                    pass
            state = {
                "call_idx": 0,
                "steps": 0,
                "num_experts": int(e_tot),
                "layers": {
                    str(first_layer + i): [0] * int(e_tot)
                    for i in range(num_moe_layers)
                },
            }
            _ERGO_HIST_STATE[hist_dir] = state

        layer_offset = (state["call_idx"] // chunks_per_layer) % num_moe_layers
        layer_key = str(first_layer + layer_offset)
        acc = state["layers"][layer_key]
        vals = counts_np.tolist()
        for i in range(len(vals)):
            acc[i] += int(vals[i])
        state["call_idx"] += 1
        if state["call_idx"] % (num_moe_layers * chunks_per_layer) == 0:
            state["steps"] += 1
            if state["steps"] % flush_every == 0 or state["steps"] in (1, 5, 10):
                out_path = d / "hist_rank0.json"
                tmp_path = d / "hist_rank0.json.tmp"
                tmp_path.write_text(
                    _json.dumps(
                        {
                            "num_experts": state["num_experts"],
                            "num_moe_layers": num_moe_layers,
                            "first_moe_layer": first_layer,
                            "steps": state["steps"],
                            "layers": state["layers"],
                        },
                        separators=(",", ":"),
                    )
                )
                os.replace(tmp_path, out_path)

    jax.debug.callback(_host_record, logical_counts, rank_val)


def ergo_ep_ragged_a2a_moe_body(
    x_sp: jax.Array,
    w_sp: jax.Array,
    ids_sp: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    norm_scale: jax.Array,
    *,
    axis_name: str,
    ep_size: int,
    ep_to_mesh: tuple[int, ...],
    eps: float = 1e-12,
    cap_factor: int = 8,
    use_sparse_core: bool = True,
    fp8_mode: int = 0,
    fp8_block_size: int = 128,
    ep_num_replicas: int = 1,
    my_ep_rank: jax.Array | None = None,
    submesh_r2: bool | None = None,
) -> jax.Array:
    """Token-routed EP MoE via symmetric ``jax.lax.ragged_all_to_all``.

    Designed to be wrapped in ``jax.shard_map(..., mesh=ep_mesh)`` over all
    ``ep_size`` ranks with sequence-parallel token slices ``x_sp [t_sp, H]``
    (zero duplicate tokens across TP ranks). Cuts ``DP=16 x TP=2`` prefill ICI
    bytes by ~3.87x in BF16 (``fp8_mode=0``); ``fp8_mode=1`` adds block-128
    E4M3 dispatch (-24% total bytes); ``fp8_mode=2`` adds E4M3 dispatch +
    combine (-48.5% total bytes).
    """
    if w1_scale is not None and w1_scale.ndim == 3 and w1_scale.dtype != jnp.uint8:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3 and w2_scale.dtype != jnp.uint8:
        w2_scale = jnp.expand_dims(w2_scale, 2)

    t_sp, hidden_size = x_sp.shape
    use_fp8_dispatch = (
        fp8_mode >= 1
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    use_fp8_combine = (
        fp8_mode >= 2
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    top_k = ids_sp.shape[1]
    local_e = w1.shape[0]
    n_prim = local_e // ep_num_replicas
    e_tot = ep_size * n_prim
    m_local = t_sp * top_k
    use_submesh_r2 = (
        ep_num_replicas == 2
        and ep_size >= 2
        and ep_size % 2 == 0
        and my_ep_rank is not None
        and (_env_ergo_ep_submesh_r2() if submesh_r2 is None else bool(submesh_r2))
    )
    grp_size = ep_size // 2 if use_submesh_r2 else ep_size
    # Respect explicit cap_factor on both EP=16 and EP=32 (avoid clamping up to
    # ep_size * t_sp = 4 * m_local on EP=32 when the caller requests cap_factor=2..3).
    cap = min(grp_size * m_local, max(cap_factor * m_local, m_local))

    ids_flat = ids_sp.reshape(-1).astype(jnp.int32)
    w_flat = w_sp.reshape(-1).astype(jnp.float32)
    valid = (ids_flat >= 0) & (ids_flat < e_tot) & (w_flat != 0.0)
    safe_ids = jnp.where(valid, ids_flat, 0)

    ep_to_mesh_arr = jnp.asarray(ep_to_mesh, dtype=jnp.int32)
    a2a_groups: list[list[int]] | None = None
    if use_submesh_r2:
        # Mirror-replicated half-cubes (e.g. two 2x2x2 EP=16 cubes inside 2x2x4):
        # 100% of routes stay inside the caller's own half-cube -> 0 bytes and
        # 0 collective barriers cross the unwrapped center Z-cut (2x bisection BW!).
        half_ep = grp_size
        g0 = sorted(ep_to_mesh[r] for r in range(half_ep))
        g1 = sorted(ep_to_mesh[r] for r in range(half_ep, ep_size))
        a2a_groups = [g0, g1]
        mesh_to_slot = {m: i for i, m in enumerate(g0)}
        mesh_to_slot.update({m: i for i, m in enumerate(g1)})
        ep_to_slot_arr = jnp.asarray(
            [mesh_to_slot[ep_to_mesh[r]] for r in range(ep_size)], dtype=jnp.int32
        )
        r_me = my_ep_rank.reshape(()).astype(jnp.int32)
        my_half = r_me // jnp.int32(half_ep)
        my_slot = ep_to_slot_arr[r_me]
        prim_owner = safe_ids // jnp.int32(n_prim)
        in_my_half = (prim_owner // jnp.int32(half_ep)) == my_half
        target_ep = jnp.where(
            in_my_half, prim_owner, (prim_owner + jnp.int32(half_ep)) % jnp.int32(ep_size)
        )
        dst_slot = ep_to_slot_arr[target_ep]
        dst_local_e = jnp.where(
            in_my_half, safe_ids % n_prim, n_prim + (safe_ids % n_prim)
        )
    elif ep_num_replicas > 1:
        # Deterministic 1/R hot-expert load split across orthogonal owner ranks
        # (zero extra ICI; cuts 23x prefill hot-expert skew by R and allows
        # smaller CAP_FACTOR with exact per-token RMSNorm semantics!).
        rank_off = (
            my_ep_rank.reshape(()).astype(jnp.int32)
            if my_ep_rank is not None
            else jnp.int32(0)
        )
        rep_k = (
            (jnp.arange(m_local, dtype=jnp.int32) // top_k) + rank_off
        ) % ep_num_replicas
        owners_arr = jnp.asarray(
            build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas), dtype=jnp.int32
        )
        dst_slot = ep_to_mesh_arr[owners_arr[safe_ids, rep_k]]
        dst_local_e = rep_k * n_prim + (safe_ids % n_prim)
    else:
        dst_slot = ep_to_mesh_arr[safe_ids // local_e]
        dst_local_e = safe_ids % local_e

    use_no_local_e_ra2a = os.environ.get(
        "ERGO_EP_RAGGED_A2A_NO_LOCAL_E_RA2A", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")

    # 1. Sort local routes by destination rank slot (and local expert when
    # eliminating the 1D dispatch_local_e ragged_all_to_all, which XLA pads
    # 128x to s32[cap,1,128]); invalid/padded routes go last.
    if use_no_local_e_ra2a:
        num_slot_e = grp_size * local_e
        pair_key = dst_slot * local_e + dst_local_e
        sort_key = jnp.where(valid, pair_key, num_slot_e)
        perm = jnp.argsort(sort_key, stable=False)
        src_tok = perm // top_k
        safe_pair = jnp.where(valid, pair_key, 0)
        send_e_counts = (
            jnp.zeros((num_slot_e,), dtype=jnp.int32)
            .at[safe_pair]
            .add(valid.astype(jnp.int32))
            .reshape(grp_size, local_e)
        )
        send_sizes = jnp.sum(send_e_counts, axis=1, dtype=jnp.int32)
    else:
        sort_key = jnp.where(valid, dst_slot, grp_size)
        perm = jnp.argsort(sort_key, stable=False)
        src_tok = perm // top_k
        send_local_e = dst_local_e[perm]
        send_sizes = jnp.sum(
            jax.nn.one_hot(dst_slot, grp_size, dtype=jnp.int32)
            * valid[:, None].astype(jnp.int32),
            axis=0,
        )
    input_offsets = jnp.cumsum(send_sizes, dtype=jnp.int32) - send_sizes

    # 2. Single metadata all_gather replacing 4 dependent all_to_all barriers
    # (and, when use_no_local_e_ra2a=True, also replacing the 128x-padded
    # s32[cap,1,128] dispatch_local_e ragged_all_to_all + slice_reduce_fusion).
    # Avoid jax.lax.axis_index (emits partitionId, unsupported by torch_tpu SPMD).
    if not use_submesh_r2:
        if my_ep_rank is not None:
            my_slot = ep_to_mesh_arr[my_ep_rank.reshape(()).astype(jnp.int32)]
        else:
            my_slot = jax.lax.axis_index(axis_name)
    if use_no_local_e_ra2a:
        if a2a_groups is not None:
            all_e_counts = jax.lax.all_gather(
                send_e_counts,
                axis_name=axis_name,
                axis=0,
                axis_index_groups=a2a_groups,
            )
        else:
            all_e_counts = jax.lax.all_gather(
                send_e_counts, axis_name=axis_name, axis=0
            )
        all_send = jnp.sum(all_e_counts, axis=2, dtype=jnp.int32)
    elif a2a_groups is not None:
        all_send = jax.lax.all_gather(
            send_sizes, axis_name=axis_name, axis=0, axis_index_groups=a2a_groups
        )
    else:
        all_send = jax.lax.all_gather(send_sizes, axis_name=axis_name, axis=0)
    all_in_off = jnp.cumsum(all_send, axis=1, dtype=jnp.int32) - all_send

    def _ra2a(op, out, io, ss, oo, rs):
        if a2a_groups is not None:
            return jax.lax.ragged_all_to_all(
                op, out, io, ss, oo, rs, axis_name=axis_name, axis_index_groups=a2a_groups
            )
        return jax.lax.ragged_all_to_all(op, out, io, ss, oo, rs, axis_name=axis_name)

    _maybe_log_ergo_expert_hist(
        all_e_counts if use_no_local_e_ra2a else None,
        ep_to_mesh_arr,
        my_ep_rank,
        t_sp=t_sp,
        e_tot=e_tot,
        ep_num_replicas=ep_num_replicas,
    )

    # 3. Prepare local dispatch buffer once (reused across any overflow waves).
    # Silicon crossover on TPU v7x (H=8192): TC gather stays in VMEM up to
    # m_local=4096 (47us vs 101us SC), then spills HBM at m_local>=8192
    # (418us TC vs 11.7-194.6us SC = 2.15x-35.8x faster, +14..25.6 ms/63L).
    use_sc_gather = (
        use_sparse_core
        and m_local >= 8192
        and hidden_size >= 128
        and hidden_size % 128 == 0
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_GATHER", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    total_send = jnp.sum(send_sizes, dtype=jnp.int32)
    nb = hidden_size // fp8_block_size if (use_fp8_dispatch or use_fp8_combine) else 0
    if use_fp8_dispatch:
        # Quantize once per unique token (t_sp) before top-k gather (8x less work).
        x_q, x_s = _quantize_rows_fp8_block(x_sp, block_size=fp8_block_size)
        if use_sc_gather:
            send_x_q = ragged_gather_v2(
                x_q, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
            )
        else:
            send_x_q = x_q[src_tok]
        send_x_s = x_s[src_tok]
        send_x = None
    else:
        if use_sc_gather and x_sp.dtype in (jnp.bfloat16, jnp.float32):
            send_x = ragged_gather_v2(
                x_sp, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
            )
        else:
            send_x = x_sp[src_tok]
        send_x_q = None
        send_x_s = None

    cap_iota = jnp.arange(cap, dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)
    if use_no_local_e_ra2a:
        my_in_e = all_e_counts[:, my_slot, :]  # [grp_size, local_e]
        in_e_end = jnp.cumsum(my_in_e, axis=1, dtype=jnp.int32)
        in_e_start = in_e_end - my_in_e
        all_recv_me = all_send[:, my_slot]
    else:
        in_e_end = None
        in_e_start = None
        all_recv_me = None

    def _run_wave(rem_in_off, rem_send, ret_state, *, fast_onewave: bool = False):
        if fast_onewave:
            step_recv_off = jnp.cumsum(rem_send, axis=0, dtype=jnp.int32) - rem_send
            step_safe = rem_send
        else:
            step_recv_off_raw = (
                jnp.cumsum(rem_send, axis=0, dtype=jnp.int32) - rem_send
            )
            step_recv_off = jnp.minimum(step_recv_off_raw, jnp.int32(cap))
            step_safe = jnp.maximum(
                jnp.int32(0), jnp.minimum(rem_send, jnp.int32(cap) - step_recv_off)
            )
        step_send_sizes = step_safe[my_slot, :]
        step_recv_sizes = step_safe[:, my_slot]
        step_in_off = jnp.where(
            step_send_sizes > 0, rem_in_off[my_slot, :], jnp.int32(0)
        )
        step_out_off = jnp.where(
            step_send_sizes > 0, step_recv_off[my_slot, :], jnp.int32(0)
        )
        step_recv_off_me = jnp.where(
            step_recv_sizes > 0, step_recv_off[:, my_slot], jnp.int32(0)
        )
        step_comb_out_off = jnp.where(
            step_recv_sizes > 0, rem_in_off[:, my_slot], jnp.int32(0)
        )
        step_total_recv = jnp.sum(step_recv_sizes, dtype=jnp.int32)

        if use_fp8_dispatch:
            recv_x_q = _ra2a(
                send_x_q,
                jnp.zeros((cap, hidden_size), dtype=jnp.int8),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_x_s = _ra2a(
                send_x_s,
                jnp.ones((cap, nb), dtype=jnp.bfloat16),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_x = _dequantize_prefix_fp8_block(
                recv_x_q,
                recv_x_s,
                step_total_recv,
                x_sp.dtype,
                block_size=fp8_block_size,
            )
        else:
            recv_x = _ra2a(
                send_x,
                jnp.zeros((cap, hidden_size), dtype=x_sp.dtype),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        recv_valid = cap_iota < step_total_recv
        if use_no_local_e_ra2a:
            if fast_onewave:
                ends_flat = jnp.cumsum(my_in_e.reshape(-1), dtype=jnp.int32)
            else:
                # Reconstruct exact expert ids for this wave's [lo, hi) slice per
                # sender purely locally from the Step-2 [grp, local_e] counts.
                lo = all_recv_me - rem_send[:, my_slot]
                hi = lo + step_recv_sizes
                step_in_e = jnp.maximum(
                    jnp.int32(0),
                    jnp.minimum(in_e_end, hi[:, None])
                    - jnp.maximum(in_e_start, lo[:, None]),
                )
                ends_flat = jnp.cumsum(step_in_e.reshape(-1), dtype=jnp.int32)
            seg = jnp.searchsorted(ends_flat, cap_iota, side="right")
            recv_local_e = seg % jnp.int32(local_e)
        else:
            recv_local_e = _ra2a(
                send_local_e,
                jnp.full((cap,), local_e, dtype=jnp.int32),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        # 4. Sort received rows by local expert [0..local_e), run GMM1(relu2)+GMM2+RMSNorm.
        e_key = jnp.where(recv_valid, recv_local_e, local_e)

        revert_e, counts_e = _counting_sort_positions(e_key, local_e + 1)
        if revert_e is not None and counts_e is not None:
            group_sizes = counts_e[:local_e]
            fwd_e = jnp.zeros((cap,), dtype=jnp.int32).at[revert_e].set(
                cap_iota, unique_indices=True
            )
        else:
            fwd_e = jnp.argsort(e_key, stable=False)
            revert_e = jnp.zeros((cap,), dtype=jnp.int32).at[fwd_e].set(
                cap_iota, unique_indices=True
            )
            safe_e = jnp.where(recv_valid, recv_local_e, 0)
            group_sizes = (
                jax.nn.one_hot(safe_e, local_e, dtype=jnp.int32)
                * recv_valid[:, None].astype(jnp.int32)
            ).sum(axis=0)

        if use_sparse_core:
            sorted_x = ragged_gather_v2(
                recv_x, fwd_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            sorted_x = recv_x[fwd_e]

        # sorted_x is statically sized to `cap = cap_factor * m_local`, while the
        # expected valid row count per EP rank is `m_local = t_sp * top_k`. Pass
        # `expected_m=m_local` so gmm_v2 picks decode bucket_base & streamed dequant
        # for the true avg_g rather than the 3-8x inflated capacity pad.
        gmm1_res = gmm_wrapper(
            sorted_x,
            w1,
            w1_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            preferred_element_type=x_sp.dtype,
            expected_m=m_local,
        )
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=x_sp.dtype,
            expected_m=m_local,
        )
        normed = expert_major_rms_norm(gmm2_res, norm_scale, group_sizes, eps)

        if use_sparse_core:
            out_recv = ragged_gather_v2(
                normed, revert_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            out_recv = normed[revert_e]

        # 5. Combine: transpose of dispatch ragged_all_to_all into disjoint slices
        # of `ret_state`, preserving rows written by earlier overflow waves.
        if use_fp8_combine:
            ret_q_acc, ret_s_acc = ret_state
            out_q, out_s = _quantize_prefix_fp8_block(
                out_recv,
                step_total_recv,
                block_size=fp8_block_size,
            )
            ret_q_next = _ra2a(
                out_q,
                ret_q_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            ret_s_next = _ra2a(
                out_s,
                ret_s_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            next_ret = (ret_q_next, ret_s_next)
        else:
            next_ret = _ra2a(
                out_recv,
                ret_state,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
        return (rem_in_off + step_safe, rem_send - step_safe, next_ret)

    def _make_ret_init():
        if use_fp8_combine:
            return (
                jnp.zeros((m_local, hidden_size), dtype=jnp.int8),
                jnp.ones((m_local, nb), dtype=jnp.bfloat16),
            )
        return jnp.zeros((m_local, hidden_size), dtype=x_sp.dtype)

    # Strictly dropless MoE routing (default ON): whenever any EP rank receives
    # more than `cap = cap_factor * m_local` rows, drain remaining slices in
    # lockstep waves using the identical global `rem_send` matrix (0 extra
    # metadata collectives, 1 wave in 99.5%+ common case, 0.0 dropped pairs!).
    # At decode buckets (m_local <= 1024, ERGO_EP_RAGGED_A2A_FAST_ONEWAVE=auto),
    # guard a straight-line 1-wave fast path under `lax.cond(all_fit, ...)` to
    # eliminate ~18ms/63L of %while loop-carried copies/fusions (#570) while
    # falling back to `while_loop` whenever any rank overflows `cap`.
    use_dropless = os.environ.get(
        "ERGO_EP_RAGGED_A2A_DROPLESS", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    unroll_w0 = os.environ.get(
        "ERGO_EP_RAGGED_A2A_UNROLL_W0", "0"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    fast_onewave_env = os.environ.get(
        "ERGO_EP_RAGGED_A2A_FAST_ONEWAVE", "auto"
    ).strip().lower()
    use_fast_onewave = fast_onewave_env in ("1", "true", "yes", "always") or (
        fast_onewave_env == "auto" and m_local <= 1024
    )
    if use_dropless and cap < grp_size * m_local:
        if unroll_w0:
            rem_io0, rem_s0, ret_w0 = _run_wave(
                all_in_off, all_send, _make_ret_init()
            )
            _, _, ret_final = jax.lax.cond(
                jnp.any(rem_s0 > 0),
                lambda s: jax.lax.while_loop(
                    lambda st: jnp.any(st[1] > 0),
                    lambda st: _run_wave(st[0], st[1], st[2]),
                    s,
                ),
                lambda s: s,
                (rem_io0, rem_s0, ret_w0),
            )
        elif use_fast_onewave:
            all_fit = jnp.all(
                jnp.sum(all_send, axis=0, dtype=jnp.int32) <= jnp.int32(cap)
            )
            ret_final = jax.lax.cond(
                all_fit,
                lambda _: _run_wave(
                    all_in_off, all_send, _make_ret_init(), fast_onewave=True
                )[2],
                lambda _: jax.lax.while_loop(
                    lambda s: jnp.any(s[1] > 0),
                    lambda s: _run_wave(s[0], s[1], s[2]),
                    (all_in_off, all_send, _make_ret_init()),
                )[2],
                operand=None,
            )
        else:
            _, _, ret_final = jax.lax.while_loop(
                lambda s: jnp.any(s[1] > 0),
                lambda s: _run_wave(s[0], s[1], s[2]),
                (all_in_off, all_send, _make_ret_init()),
            )
    else:
        _, _, ret_final = _run_wave(
            all_in_off, all_send, _make_ret_init(), fast_onewave=True
        )

    if use_fp8_combine:
        returned = _dequantize_rows_fp8_block(
            ret_final[0], ret_final[1], x_sp.dtype, block_size=fp8_block_size
        )
    else:
        returned = ret_final

    # 6. Restore [t_sp, top_k, H] on owner rank and perform FP32 weighted sum.
    inv_perm = jnp.zeros((m_local,), dtype=jnp.int32).at[perm].set(
        jnp.arange(m_local, dtype=jnp.int32), unique_indices=True
    )
    use_sc_combine = (
        use_sparse_core
        and returned.dtype == jnp.bfloat16
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_COMBINE", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    if use_sc_combine:
        try:
            tpu_info = pltpu.get_tpu_info()
        except Exception:
            tpu_info = None
        sc_info = get_sparse_core_info(tpu_info)
        if (
            sc_info is not None
            and sc_info.num_lanes == 16
            and returned.shape[-1] % tpu_info.num_lanes == 0
            and returned.size * 4 >= tpu_info.vmem_capacity_bytes * 0.6
        ):
            alignment = token_block_alignment(returned.shape[-1], tpu_info)
            padded_tokens = -(-t_sp // alignment) * alignment
            if t_sp >= alignment and padded_tokens * 2 <= t_sp * 3:
                return ragged_gather_reduce_v3(
                    returned,
                    inv_perm,
                    w_flat,
                    valid,
                    reduce_group_size=top_k,
                ).astype(x_sp.dtype)
    rows_bf16 = returned[inv_perm].reshape(t_sp, top_k, hidden_size)
    valid_2d = valid.reshape(t_sp, top_k)
    weighted = jnp.where(
        valid_2d[:, :, None],
        rows_bf16.astype(jnp.float32) * w_sp[:, :, None].astype(jnp.float32),
        0.0,
    )
    return jnp.sum(weighted, axis=1).astype(x_sp.dtype)


def ergo_ep_ragged_a2a_moe_body_tbo2(
    x_sp: jax.Array,
    w_sp: jax.Array,
    ids_sp: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    norm_scale: jax.Array,
    *,
    axis_name: str,
    ep_size: int,
    ep_to_mesh: tuple[int, ...],
    eps: float = 1e-12,
    cap_factor: int = 8,
    use_sparse_core: bool = True,
    fp8_mode: int = 0,
    fp8_block_size: int = 128,
    ep_num_replicas: int = 1,
    my_ep_rank: jax.Array | None = None,
    submesh_r2: bool | None = None,
) -> jax.Array:
    """Two-Batch Overlap (TBO-2) ping-pong ``ragged_all_to_all`` MoE body.

    Splits ``x_sp [t_sp, H]`` into two equal microbatches ``c0, c1`` of length
    ``t_half = t_sp // 2`` and explicitly interleaves their Wave-0 collectives
    and GMM compute so XLA's Latency Hiding Scheduler overlaps:
      - ONE fused metadata ``all_gather`` for both chunks (1 barrier vs 2),
      - ``dispatch_ra2a(c1)`` in parallel with ``gmm1+gmm2+norm(c0)``,
      - ``combine_ra2a(c0)`` in parallel with ``gmm1+gmm2+norm(c1)``,
      - ``combine_ra2a(c1)`` in parallel with ``sc_combine/weighted_sum(c0)``.

    Strictly 100% dropless: any overflow beyond ``cap = cap_factor * m_half``
    in either microbatch is drained via lockstep ``jax.lax.cond(..., while_loop)``
    with zero dropped pairs (bit-exact parity with ``ergo_ep_ragged_a2a_moe_body``).
    """
    if w1_scale is not None and w1_scale.ndim == 3 and w1_scale.dtype != jnp.uint8:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3 and w2_scale.dtype != jnp.uint8:
        w2_scale = jnp.expand_dims(w2_scale, 2)

    t_total, hidden_size = x_sp.shape
    assert t_total % 2 == 0 and t_total >= 2
    t_half = t_total // 2
    top_k = ids_sp.shape[1]
    local_e = w1.shape[0]
    n_prim = local_e // ep_num_replicas
    e_tot = ep_size * n_prim
    m_half = t_half * top_k

    use_fp8_dispatch = (
        fp8_mode >= 1
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    use_fp8_combine = (
        fp8_mode >= 2
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    use_submesh_r2 = (
        ep_num_replicas == 2
        and ep_size >= 2
        and ep_size % 2 == 0
        and my_ep_rank is not None
        and (_env_ergo_ep_submesh_r2() if submesh_r2 is None else bool(submesh_r2))
    )
    grp_size = ep_size // 2 if use_submesh_r2 else ep_size
    cap = min(grp_size * m_half, max(cap_factor * m_half, m_half))
    ep_to_mesh_arr = jnp.asarray(ep_to_mesh, dtype=jnp.int32)
    a2a_groups: list[list[int]] | None = None
    if use_submesh_r2:
        half_ep = grp_size
        g0 = sorted(ep_to_mesh[r] for r in range(half_ep))
        g1 = sorted(ep_to_mesh[r] for r in range(half_ep, ep_size))
        a2a_groups = [g0, g1]
        mesh_to_slot = {m: i for i, m in enumerate(g0)}
        mesh_to_slot.update({m: i for i, m in enumerate(g1)})
        ep_to_slot_arr = jnp.asarray(
            [mesh_to_slot[ep_to_mesh[r]] for r in range(ep_size)], dtype=jnp.int32
        )
        r_me = my_ep_rank.reshape(()).astype(jnp.int32)
        my_half = r_me // jnp.int32(half_ep)
        my_slot = ep_to_slot_arr[r_me]
    else:
        if my_ep_rank is not None:
            my_slot = ep_to_mesh_arr[my_ep_rank.reshape(()).astype(jnp.int32)]
        else:
            my_slot = jax.lax.axis_index(axis_name)
        ep_to_slot_arr = None
        my_half = None

    use_no_local_e_ra2a = os.environ.get(
        "ERGO_EP_RAGGED_A2A_NO_LOCAL_E_RA2A", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    use_sc_gather = (
        use_sparse_core
        and m_half >= 8192
        and hidden_size >= 128
        and hidden_size % 128 == 0
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_GATHER", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    nb = hidden_size // fp8_block_size if (use_fp8_dispatch or use_fp8_combine) else 0
    owners_arr = (
        jnp.asarray(
            build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas), dtype=jnp.int32
        )
        if (ep_num_replicas > 1 and not use_submesh_r2)
        else None
    )

    def _ra2a(op, out, io, ss, oo, rs):
        if a2a_groups is not None:
            return jax.lax.ragged_all_to_all(
                op, out, io, ss, oo, rs, axis_name=axis_name, axis_index_groups=a2a_groups
            )
        return jax.lax.ragged_all_to_all(op, out, io, ss, oo, rs, axis_name=axis_name)

    def _prep_chunk(xc, wc, idsc, chunk_idx: int):
        ids_flat = idsc.reshape(-1).astype(jnp.int32)
        w_flat = wc.reshape(-1).astype(jnp.float32)
        valid = (ids_flat >= 0) & (ids_flat < e_tot) & (w_flat != 0.0)
        safe_ids = jnp.where(valid, ids_flat, 0)
        if use_submesh_r2:
            assert ep_to_slot_arr is not None and my_half is not None
            prim_owner = safe_ids // jnp.int32(n_prim)
            in_my_half = (prim_owner // jnp.int32(grp_size)) == my_half
            target_ep = jnp.where(
                in_my_half,
                prim_owner,
                (prim_owner + jnp.int32(grp_size)) % jnp.int32(ep_size),
            )
            dst_slot = ep_to_slot_arr[target_ep]
            dst_local_e = jnp.where(
                in_my_half, safe_ids % n_prim, n_prim + (safe_ids % n_prim)
            )
        elif ep_num_replicas > 1:
            assert owners_arr is not None
            rank_off = (
                my_ep_rank.reshape(()).astype(jnp.int32)
                if my_ep_rank is not None
                else jnp.int32(0)
            )
            tok_off = jnp.int32(chunk_idx * t_half)
            rep_k = (
                (tok_off + (jnp.arange(m_half, dtype=jnp.int32) // top_k)) + rank_off
            ) % ep_num_replicas
            dst_slot = ep_to_mesh_arr[owners_arr[safe_ids, rep_k]]
            dst_local_e = rep_k * n_prim + (safe_ids % n_prim)
        else:
            dst_slot = ep_to_mesh_arr[safe_ids // local_e]
            dst_local_e = safe_ids % local_e

        if use_no_local_e_ra2a:
            num_slot_e = grp_size * local_e
            pair_key = dst_slot * local_e + dst_local_e
            sort_key = jnp.where(valid, pair_key, num_slot_e)
            perm = jnp.argsort(sort_key, stable=False)
            src_tok = perm // top_k
            safe_pair = jnp.where(valid, pair_key, 0)
            send_e_counts = (
                jnp.zeros((num_slot_e,), dtype=jnp.int32)
                .at[safe_pair]
                .add(valid.astype(jnp.int32))
                .reshape(grp_size, local_e)
            )
            send_sizes = jnp.sum(send_e_counts, axis=1, dtype=jnp.int32)
            send_local_e = None
        else:
            sort_key = jnp.where(valid, dst_slot, grp_size)
            perm = jnp.argsort(sort_key, stable=False)
            src_tok = perm // top_k
            send_local_e = dst_local_e[perm]
            send_e_counts = None
            send_sizes = jnp.sum(
                jax.nn.one_hot(dst_slot, grp_size, dtype=jnp.int32)
                * valid[:, None].astype(jnp.int32),
                axis=0,
            )

        total_send = jnp.sum(send_sizes, dtype=jnp.int32)
        if use_fp8_dispatch:
            x_q, x_s = _quantize_rows_fp8_block(xc, block_size=fp8_block_size)
            if use_sc_gather:
                send_x_q = ragged_gather_v2(
                    x_q, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
                )
            else:
                send_x_q = x_q[src_tok]
            send_x_s = x_s[src_tok]
            send_x = None
        else:
            if use_sc_gather and xc.dtype in (jnp.bfloat16, jnp.float32):
                send_x = ragged_gather_v2(
                    xc, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
                )
            else:
                send_x = xc[src_tok]
            send_x_q = None
            send_x_s = None

        return {
            "w_sp": wc,
            "w_flat": w_flat,
            "valid": valid,
            "perm": perm,
            "send_e_counts": send_e_counts,
            "send_sizes": send_sizes,
            "send_local_e": send_local_e,
            "send_x": send_x,
            "send_x_q": send_x_q,
            "send_x_s": send_x_s,
        }

    p0 = _prep_chunk(x_sp[:t_half], w_sp[:t_half], ids_sp[:t_half], 0)
    p1 = _prep_chunk(x_sp[t_half:], w_sp[t_half:], ids_sp[t_half:], 1)

    # Single fused metadata all_gather for BOTH chunks (1 collective barrier).
    if use_no_local_e_ra2a:
        both_e = jnp.stack([p0["send_e_counts"], p1["send_e_counts"]], axis=0)
        if a2a_groups is not None:
            all_both_e = jax.lax.all_gather(
                both_e,
                axis_name=axis_name,
                axis=1,
                axis_index_groups=a2a_groups,
            )
        else:
            all_both_e = jax.lax.all_gather(both_e, axis_name=axis_name, axis=1)
        _maybe_log_ergo_expert_hist(
            all_both_e,
            ep_to_mesh_arr,
            my_ep_rank,
            t_sp=t_total,
            e_tot=e_tot,
            ep_num_replicas=ep_num_replicas,
            chunks_per_layer=1,
        )
        all_e_0, all_e_1 = all_both_e[0], all_both_e[1]
        all_send_0 = jnp.sum(all_e_0, axis=2, dtype=jnp.int32)
        all_send_1 = jnp.sum(all_e_1, axis=2, dtype=jnp.int32)
    else:
        both_s = jnp.stack([p0["send_sizes"], p1["send_sizes"]], axis=0)
        if a2a_groups is not None:
            all_both_s = jax.lax.all_gather(
                both_s,
                axis_name=axis_name,
                axis=1,
                axis_index_groups=a2a_groups,
            )
        else:
            all_both_s = jax.lax.all_gather(both_s, axis_name=axis_name, axis=1)
        all_e_0 = all_e_1 = None
        all_send_0, all_send_1 = all_both_s[0], all_both_s[1]

    for p, all_e, all_send in ((p0, all_e_0, all_send_0), (p1, all_e_1, all_send_1)):
        p["all_send"] = all_send
        p["all_in_off"] = jnp.cumsum(all_send, axis=1, dtype=jnp.int32) - all_send
        if use_no_local_e_ra2a:
            my_in_e = all_e[:, my_slot, :]
            in_e_end = jnp.cumsum(my_in_e, axis=1, dtype=jnp.int32)
            p["in_e_end"] = in_e_end
            p["in_e_start"] = in_e_end - my_in_e
            p["all_recv_me"] = all_send[:, my_slot]
        else:
            p["in_e_end"] = p["in_e_start"] = p["all_recv_me"] = None

    cap_iota = jnp.arange(cap, dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)

    def _wave_dispatch(p, rem_in_off, rem_send):
        step_recv_off_raw = jnp.cumsum(rem_send, axis=0, dtype=jnp.int32) - rem_send
        step_recv_off = jnp.minimum(step_recv_off_raw, jnp.int32(cap))
        step_safe = jnp.maximum(
            jnp.int32(0), jnp.minimum(rem_send, jnp.int32(cap) - step_recv_off)
        )
        step_send_sizes = step_safe[my_slot, :]
        step_recv_sizes = step_safe[:, my_slot]
        step_in_off = jnp.where(
            step_send_sizes > 0, rem_in_off[my_slot, :], jnp.int32(0)
        )
        step_out_off = jnp.where(
            step_send_sizes > 0, step_recv_off[my_slot, :], jnp.int32(0)
        )
        step_recv_off_me = jnp.where(
            step_recv_sizes > 0, step_recv_off[:, my_slot], jnp.int32(0)
        )
        step_comb_out_off = jnp.where(
            step_recv_sizes > 0, rem_in_off[:, my_slot], jnp.int32(0)
        )
        step_total_recv = jnp.sum(step_recv_sizes, dtype=jnp.int32)

        if use_fp8_dispatch:
            recv_q = _ra2a(
                p["send_x_q"],
                jnp.zeros((cap, hidden_size), dtype=jnp.int8),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_s = _ra2a(
                p["send_x_s"],
                jnp.ones((cap, nb), dtype=jnp.bfloat16),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_payload = (recv_q, recv_s)
        else:
            recv_payload = _ra2a(
                p["send_x"],
                jnp.zeros((cap, hidden_size), dtype=x_sp.dtype),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        recv_local_e_ra2a = None
        if not use_no_local_e_ra2a:
            recv_local_e_ra2a = _ra2a(
                p["send_local_e"],
                jnp.full((cap,), local_e, dtype=jnp.int32),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        meta = (
            step_safe,
            step_send_sizes,
            step_recv_sizes,
            step_recv_off_me,
            step_comb_out_off,
            step_total_recv,
            rem_send[:, my_slot],
            recv_local_e_ra2a,
        )
        return recv_payload, meta

    def _wave_compute(p, recv_payload, meta):
        (
            _step_safe,
            _step_send_sizes,
            step_recv_sizes,
            _step_recv_off_me,
            _step_comb_out_off,
            step_total_recv,
            rem_recv_me,
            recv_local_e_ra2a,
        ) = meta
        if use_fp8_dispatch:
            recv_x = _dequantize_prefix_fp8_block(
                recv_payload[0],
                recv_payload[1],
                step_total_recv,
                x_sp.dtype,
                block_size=fp8_block_size,
            )
        else:
            recv_x = recv_payload

        recv_valid = cap_iota < step_total_recv
        if use_no_local_e_ra2a:
            lo = p["all_recv_me"] - rem_recv_me
            hi = lo + step_recv_sizes
            step_in_e = jnp.maximum(
                jnp.int32(0),
                jnp.minimum(p["in_e_end"], hi[:, None])
                - jnp.maximum(p["in_e_start"], lo[:, None]),
            )
            ends_flat = jnp.cumsum(step_in_e.reshape(-1), dtype=jnp.int32)
            seg = jnp.searchsorted(ends_flat, cap_iota, side="right")
            recv_local_e = seg % jnp.int32(local_e)
        else:
            recv_local_e = recv_local_e_ra2a

        e_key = jnp.where(recv_valid, recv_local_e, local_e)
        revert_e, counts_e = _counting_sort_positions(e_key, local_e + 1)
        if revert_e is not None and counts_e is not None:
            group_sizes = counts_e[:local_e]
            fwd_e = jnp.zeros((cap,), dtype=jnp.int32).at[revert_e].set(
                cap_iota, unique_indices=True
            )
        else:
            fwd_e = jnp.argsort(e_key, stable=False)
            revert_e = jnp.zeros((cap,), dtype=jnp.int32).at[fwd_e].set(
                cap_iota, unique_indices=True
            )
            safe_e = jnp.where(recv_valid, recv_local_e, 0)
            group_sizes = (
                jax.nn.one_hot(safe_e, local_e, dtype=jnp.int32)
                * recv_valid[:, None].astype(jnp.int32)
            ).sum(axis=0)

        if use_sparse_core:
            sorted_x = ragged_gather_v2(
                recv_x, fwd_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            sorted_x = recv_x[fwd_e]

        gmm1_res = gmm_wrapper(
            sorted_x,
            w1,
            w1_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            preferred_element_type=x_sp.dtype,
            expected_m=m_half,
        )
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=x_sp.dtype,
            expected_m=m_half,
        )
        normed = expert_major_rms_norm(gmm2_res, norm_scale, group_sizes, eps)
        if use_sparse_core:
            out_recv = ragged_gather_v2(
                normed, revert_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            out_recv = normed[revert_e]
        return out_recv

    def _wave_combine(out_recv, rem_in_off, rem_send, ret_state, meta):
        (
            step_safe,
            step_send_sizes,
            step_recv_sizes,
            step_recv_off_me,
            step_comb_out_off,
            step_total_recv,
            _rem_recv_me,
            _recv_local_e_ra2a,
        ) = meta
        if use_fp8_combine:
            ret_q_acc, ret_s_acc = ret_state
            out_q, out_s = _quantize_prefix_fp8_block(
                out_recv, step_total_recv, block_size=fp8_block_size
            )
            ret_q_next = _ra2a(
                out_q,
                ret_q_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            ret_s_next = _ra2a(
                out_s,
                ret_s_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            next_ret = (ret_q_next, ret_s_next)
        else:
            next_ret = _ra2a(
                out_recv,
                ret_state,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
        return (rem_in_off + step_safe, rem_send - step_safe, next_ret)

    def _run_full_wave(p, st):
        rem_io, rem_s, ret_st = st
        recv_p, meta = _wave_dispatch(p, rem_io, rem_s)
        out_r = _wave_compute(p, recv_p, meta)
        return _wave_combine(out_r, rem_io, rem_s, ret_st, meta)

    def _make_ret_init():
        if use_fp8_combine:
            return (
                jnp.zeros((m_half, hidden_size), dtype=jnp.int8),
                jnp.ones((m_half, nb), dtype=jnp.bfloat16),
            )
        return jnp.zeros((m_half, hidden_size), dtype=x_sp.dtype)

    # Wave 0: explicit ping-pong interleave exposing independent collectives
    # and GMM compute to XLA's Latency Hiding Scheduler:
    #   dispatch(c0) -> [dispatch(c1) || compute(c0)]
    #                -> [combine(c0)  || compute(c1)]
    #                -> [combine(c1)  || finalize(c0)]
    ret0_init = _make_ret_init()
    ret1_init = _make_ret_init()
    recv0, meta0 = _wave_dispatch(p0, p0["all_in_off"], p0["all_send"])
    recv1, meta1 = _wave_dispatch(p1, p1["all_in_off"], p1["all_send"])
    out_recv0 = _wave_compute(p0, recv0, meta0)
    st0 = _wave_combine(out_recv0, p0["all_in_off"], p0["all_send"], ret0_init, meta0)
    out_recv1 = _wave_compute(p1, recv1, meta1)
    st1 = _wave_combine(out_recv1, p1["all_in_off"], p1["all_send"], ret1_init, meta1)

    # Strictly 100% dropless overflow draining for either microbatch.
    use_dropless = os.environ.get(
        "ERGO_EP_RAGGED_A2A_DROPLESS", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    if use_dropless and cap < grp_size * m_half:
        st0 = jax.lax.cond(
            jnp.any(st0[1] > 0),
            lambda s: jax.lax.while_loop(
                lambda cur: jnp.any(cur[1] > 0),
                lambda cur: _run_full_wave(p0, cur),
                s,
            ),
            lambda s: s,
            st0,
        )
        st1 = jax.lax.cond(
            jnp.any(st1[1] > 0),
            lambda s: jax.lax.while_loop(
                lambda cur: jnp.any(cur[1] > 0),
                lambda cur: _run_full_wave(p1, cur),
                s,
            ),
            lambda s: s,
            st1,
        )

    use_sc_combine = (
        use_sparse_core
        and x_sp.dtype == jnp.bfloat16
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_COMBINE", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    try:
        tpu_info = pltpu.get_tpu_info() if use_sc_combine else None
    except Exception:
        tpu_info = None
    sc_info = get_sparse_core_info(tpu_info) if tpu_info is not None else None

    def _finalize(p, ret_final):
        if use_fp8_combine:
            returned = _dequantize_rows_fp8_block(
                ret_final[0], ret_final[1], x_sp.dtype, block_size=fp8_block_size
            )
        else:
            returned = ret_final
        inv_perm = jnp.zeros((m_half,), dtype=jnp.int32).at[p["perm"]].set(
            jnp.arange(m_half, dtype=jnp.int32), unique_indices=True
        )
        if (
            use_sc_combine
            and sc_info is not None
            and sc_info.num_lanes == 16
            and returned.shape[-1] % tpu_info.num_lanes == 0
            and returned.size * 4 >= tpu_info.vmem_capacity_bytes * 0.6
        ):
            alignment = token_block_alignment(returned.shape[-1], tpu_info)
            padded_tokens = -(-t_half // alignment) * alignment
            if t_half >= alignment and padded_tokens * 2 <= t_half * 3:
                return ragged_gather_reduce_v3(
                    returned,
                    inv_perm,
                    p["w_flat"],
                    p["valid"],
                    reduce_group_size=top_k,
                ).astype(x_sp.dtype)
        rows_bf16 = returned[inv_perm].reshape(t_half, top_k, hidden_size)
        valid_2d = p["valid"].reshape(t_half, top_k)
        weighted = jnp.where(
            valid_2d[:, :, None],
            rows_bf16.astype(jnp.float32) * p["w_sp"][:, :, None].astype(jnp.float32),
            0.0,
        )
        return jnp.sum(weighted, axis=1).astype(x_sp.dtype)

    out0 = _finalize(p0, st0[2])
    out1 = _finalize(p1, st1[2])
    return jnp.concatenate([out0, out1], axis=0)
