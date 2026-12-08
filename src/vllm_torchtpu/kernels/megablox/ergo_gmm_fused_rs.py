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
"""Post-GMM direct-write EP combine kernel for Ergo SP prefill (Stage A P-GMM-RS).

Replaces BOTH SparseCore ``ragged_gather_reduce`` AND the routed MoE
``ErgoSPHierReduceScatter`` collective on SP prefill with a single communicating
Pallas kernel:

1. Each EP rank holds its normed, expert-sorted valid prefix rows
   ``sorted_rows[:local_count]`` (output of ``gmm_v2`` + ``expert_major_rms_norm``)
   along with ``route_ids[:local_count]`` (``flat_route = tok * top_k + k``).
2. Each valid row is sent directly via HBM -> remote-HBM DMA (or double-buffered
   VMEM-staged per-row ``float8_e4m3fn`` + ``float32`` scale DMA when
   ``fp8_wire=True``) into the destination owner rank's
   ``out_buf[local_tok * top_k + k]`` landing slot.
3. Each destination rank reduces its own ``[T_sp, top_k, H]`` landing slots in
   FP32 with ``weights_sp`` (masking padded/zero-weight slots with ``jnp.where``
   so unwritten HBM slots never leak NaNs) and casts once to ``bfloat16``.

Ownership matches ``ErgoSPHierReduceScatter`` identically: mesh position ``m``
owns logical token shard ``order[m]`` (tokens
``[order[m] * T_sp, (order[m] + 1) * T_sp)``), so logical token ``tok`` routes
to mesh device ``inv_order[tok // T_sp]``.

Receive counts ``total_recv`` are computed dynamically via a single 64-byte
``jax.lax.psum(send_counts, axis_name)`` across the EP mesh, making the kernel
deadlock-free under any ``ERGO_EXPERT_PLACEMENT``, ``skip_padded_tokens``, or
``ERGO_R2_PREFILL_BALANCE`` routing policy without needing an expert-owner table.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Collective IDs 0, 3, 4, 5 are used by other in-repo kernels.
_COLLECTIVE_ID = 7
# SMEM cap for packed_meta int32[m_pad]: 65536 * 4 B = 256 KiB (<= 1 MiB TPU7x SMEM).
MAX_DIRECT_WRITE_M_PAD = 65536
_LANE_DIM = 128
# Sublane alignment: 32 satisfies both bf16 (16) and float8_e4m3fn (32) tiles.
_SUBLANE_ALIGN = 32
_DST_ROW_BITS = 20
_DST_ROW_MASK = (1 << _DST_ROW_BITS) - 1
_FP8_E4M3_MAX = 448.0


def invert_rank_order(order: tuple[int, ...]) -> tuple[int, ...]:
    """Return ``inv_order`` such that ``inv_order[order[m]] == m``."""
    ep_size = len(order)
    inv = [0] * ep_size
    for mesh_pos, logical_rank in enumerate(order):
        inv[int(logical_rank)] = int(mesh_pos)
    return tuple(inv)


def supports_direct_write_combine(
    m_pad: int,
    chunk_size: int,
    top_k: int,
    hidden: int,
    ep_size: int,
) -> bool:
    """Check whether a shape satisfies all TPU7x tile, SMEM, and packing limits."""
    if ep_size < 2 or ep_size > 64:
        return False
    if chunk_size < 1 or top_k < 1:
        return False
    if m_pad < 1 or m_pad > MAX_DIRECT_WRITE_M_PAD:
        return False
    if m_pad != chunk_size * ep_size * top_k:
        return False
    if chunk_size * top_k >= (1 << _DST_ROW_BITS):
        return False
    if hidden % _LANE_DIM != 0:
        return False
    sublanes = hidden // _LANE_DIM
    if sublanes < _SUBLANE_ALIGN or sublanes % _SUBLANE_ALIGN != 0:
        return False
    return True


def _all_pairs_barrier(ep_size: int) -> None:
    """All-to-all mesh barrier (barrier semaphore + scoped regular semaphore).

    Mirrors ``kernels/fused_moe/v2/kernel.py:_all_pairs_barrier`` so back-to-back
    communicating Pallas calls cannot race on the shared barrier semaphore.
    """
    barrier_sem = pltpu.get_barrier_semaphore()
    for peer in range(ep_size):
        pl.semaphore_signal(
            barrier_sem,
            inc=1,
            device_id=(jnp.int32(peer),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier_sem, ep_size)

    @functools.partial(pl.run_scoped, second=pltpu.SemaphoreType.REGULAR)
    def _scoped(second):
        for peer in range(ep_size):
            pl.semaphore_signal(
                second,
                inc=1,
                device_id=(jnp.int32(peer),),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(second, ep_size)


def _rows_wait(sem, ref, count) -> None:
    """Block until ``count`` leading axis-0 slices have landed on ``sem``."""

    @pl.when(count > 0)
    def _():
        pltpu.make_async_copy(
            ref.at[pl.ds(0, count)],
            ref.at[pl.ds(0, count)],
            sem,
        ).wait()


def compute_direct_write_metadata(
    route_ids: jax.Array,
    local_count: jax.Array,
    *,
    inv_order: tuple[int, ...],
    chunk_size: int,
    top_k: int,
    axis_name: str,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute packed routing metadata and exact remote ``total_recv`` count.

    Args:
        route_ids: ``[m_pad]`` int32 flat route index ``tok * top_k + k`` for
            each sorted row on this shard (valid on ``[:local_count[0]]``).
        local_count: ``[1]`` int32 number of valid sorted rows on this shard.
        inv_order: ``inv_order[logical_rank] == mesh_pos``.
        chunk_size: Tokens owned per SP shard (``T_sp = T // ep_size``).
        top_k: Experts selected per token.
        axis_name: Mesh axis name for the EP group.

    Returns:
        ``(packed_meta [m_pad] int32, local_count_1d [1] int32, total_recv_1d [1] int32)``
        where ``packed_meta[i] = (dst_mesh << 20) | dst_row``.
    """
    ep_size = len(inv_order)
    m_pad = route_ids.shape[0]
    my_pos = lax.axis_index(axis_name).astype(jnp.int32)
    local_cnt = jnp.clip(
        local_count.reshape(-1)[0].astype(jnp.int32),
        jnp.int32(0),
        jnp.int32(m_pad),
    )

    valid = jnp.arange(m_pad, dtype=jnp.int32) < local_cnt
    safe_route = jnp.where(valid, route_ids.astype(jnp.int32), jnp.int32(0))
    tok = safe_route // jnp.int32(top_k)
    k_idx = safe_route - tok * jnp.int32(top_k)
    dst_rank = tok // jnp.int32(chunk_size)
    local_tok = tok - dst_rank * jnp.int32(chunk_size)
    dst_row = local_tok * jnp.int32(top_k) + k_idx

    inv_arr = jnp.asarray(inv_order, dtype=jnp.int32)
    dst_mesh = inv_arr[jnp.clip(dst_rank, jnp.int32(0), jnp.int32(ep_size - 1))]
    packed_meta = jnp.left_shift(dst_mesh, jnp.int32(_DST_ROW_BITS)) | dst_row

    # Count outgoing remote rows per destination mesh device and sum across the
    # EP mesh (16 int32s = 64 bytes) so every receiver knows its exact remote
    # arrival count regardless of expert placement or token skew.
    peers = jnp.arange(ep_size, dtype=jnp.int32)[None, :]
    eq = (dst_mesh[:, None] == peers) & valid[:, None]
    send_counts = jnp.sum(eq.astype(jnp.int32), axis=0)
    send_counts = send_counts.at[my_pos].set(jnp.int32(0))
    all_recv = lax.psum(send_counts, axis_name=axis_name)
    total_recv = all_recv[my_pos][None]
    return packed_meta, local_cnt[None], total_recv


def _bf16_direct_write_kernel(
    packed_meta_sm,
    local_cnt_sm,
    recv_cnt_sm,
    rows_hbm,
    out_hbm,
    send_sem,
    recv_sem,
    loc_sem,
    *,
    ep_size: int,
    axis_name: str,
) -> None:
    """HBM -> remote-HBM BF16 per-row direct write kernel."""
    my_pos = lax.axis_index(axis_name)
    _all_pairs_barrier(ep_size)

    n_rows = local_cnt_sm[0]
    send_s = send_sem.at[0]
    recv_s = recv_sem.at[0]
    loc_s = loc_sem.at[0]

    def _issue_one(idx, ns, nl):
        m = packed_meta_sm[idx]
        dst_id = lax.shift_right_logical(m, jnp.int32(_DST_ROW_BITS))
        dst_row = m & jnp.int32(_DST_ROW_MASK)
        is_local = dst_id == my_pos

        @pl.when(is_local)
        def _():
            pltpu.make_async_copy(
                rows_hbm.at[pl.ds(idx, 1)],
                out_hbm.at[pl.ds(dst_row, 1)],
                loc_s,
            ).start()

        @pl.when(jnp.logical_not(is_local))
        def _():
            pltpu.make_async_remote_copy(
                src_ref=rows_hbm.at[pl.ds(idx, 1)],
                dst_ref=out_hbm.at[pl.ds(dst_row, 1)],
                send_sem=send_s,
                recv_sem=recv_s,
                device_id=(dst_id,),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()

        return (
            ns + jnp.where(is_local, jnp.int32(0), jnp.int32(1)),
            nl + jnp.where(is_local, jnp.int32(1), jnp.int32(0)),
        )

    # Unroll main loop x4 (Muse row_loop_unroll pattern) to cut scalar overhead.
    n_vec = n_rows // jnp.int32(4)

    def _vec_step(g, carry):
        ns, nl = carry
        base = g * jnp.int32(4)
        for offset in range(4):
            ns, nl = _issue_one(base + jnp.int32(offset), ns, nl)
        return (ns, nl)

    n_send, n_loc = lax.fori_loop(
        jnp.int32(0), n_vec, _vec_step, (jnp.int32(0), jnp.int32(0))
    )

    def _tail_step(idx, carry):
        ns, nl = carry
        return _issue_one(idx, ns, nl)

    n_send, n_loc = lax.fori_loop(n_vec * jnp.int32(4), n_rows, _tail_step, (n_send, n_loc))

    # O(1) drains: n_send <= m_pad == rows_hbm.shape[0]; n_loc, n_recv <= out_hbm.shape[0].
    _rows_wait(loc_s, out_hbm, n_loc)
    _rows_wait(send_s, rows_hbm, n_send)
    _rows_wait(recv_s, out_hbm, recv_cnt_sm[0])
    _all_pairs_barrier(ep_size)


def _fp8_direct_write_kernel(
    packed_meta_sm,
    local_cnt_sm,
    recv_cnt_sm,
    rows_hbm,
    out_q_hbm,
    out_sc_hbm,
    in_vm,
    q_vm,
    sc_vm,
    load_sem,
    send_q_sem,
    send_sc_sem,
    loc_q_sem,
    loc_sc_sem,
    recv_q_sem,
    recv_sc_sem,
    *,
    ep_size: int,
    axis_name: str,
    b_pipe: int,
    m_pad: int,
) -> None:
    """Double-buffered VMEM-staged per-row E4M3FN + FP32-scale direct-write kernel."""
    my_pos = lax.axis_index(axis_name)
    _all_pairs_barrier(ep_size)

    n_rows = local_cnt_sm[0]
    n_chunks = pl.cdiv(n_rows, b_pipe)
    fp8_max = jnp.float32(_FP8_E4M3_MAX)
    min_scale = jnp.float32(1e-12)
    last_idx = jnp.int32(m_pad - 1)

    def _drain_slot(sl, ns, nl):
        _rows_wait(loc_q_sem.at[sl], out_q_hbm, nl)
        _rows_wait(loc_sc_sem.at[sl], out_sc_hbm, nl)
        _rows_wait(send_q_sem.at[sl], out_q_hbm, ns)
        _rows_wait(send_sc_sem.at[sl], out_sc_hbm, ns)

    @pl.when(n_chunks > 0)
    def _():
        pltpu.make_async_copy(
            rows_hbm.at[pl.ds(0, b_pipe)],
            in_vm.at[0],
            load_sem.at[0],
        ).start()

    def _chunk_step(c, carry):
        ns0, nl0, ns1, nl1 = carry
        sl = c & jnp.int32(1)
        nxt = sl ^ jnp.int32(1)

        # Prefetch chunk c+1 into in_vm[nxt] (free since quant of c-1 finished reading it).
        @pl.when(c + jnp.int32(1) < n_chunks)
        def _():
            pltpu.make_async_copy(
                rows_hbm.at[pl.ds((c + jnp.int32(1)) * jnp.int32(b_pipe), b_pipe)],
                in_vm.at[nxt],
                load_sem.at[nxt],
            ).start()

        pltpu.make_async_copy(
            rows_hbm.at[pl.ds(c * jnp.int32(b_pipe), b_pipe)],
            in_vm.at[sl],
            load_sem.at[sl],
        ).wait()

        # Drain previous slot sl sends before overwriting q_vm[sl]/sc_vm[sl].
        prev_ns = jnp.where(sl == 0, ns0, ns1)
        prev_nl = jnp.where(sl == 0, nl0, nl1)
        _drain_slot(sl, prev_ns, prev_nl)

        # Vectorized per-row E4M3 quantization over all b_pipe rows in VMEM.
        x_f32 = in_vm[sl].astype(jnp.float32)
        amax = jnp.max(jnp.abs(x_f32), axis=(1, 2), keepdims=True)
        scale = jnp.maximum(amax / fp8_max, min_scale)
        q_vm[sl] = jnp.clip(x_f32 / scale, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
        sc_vm[sl] = jnp.broadcast_to(scale, (b_pipe, 1, _LANE_DIM))

        base = c * jnp.int32(b_pipe)
        ns_cur = jnp.int32(0)
        nl_cur = jnp.int32(0)
        for b in range(b_pipe):
            idx = base + jnp.int32(b)
            in_bounds = idx < n_rows
            m = packed_meta_sm[jnp.minimum(idx, last_idx)]
            dst_id = lax.shift_right_logical(m, jnp.int32(_DST_ROW_BITS))
            dst_row = m & jnp.int32(_DST_ROW_MASK)
            is_local = dst_id == my_pos

            @pl.when(jnp.logical_and(in_bounds, is_local))
            def _():
                pltpu.make_async_copy(
                    q_vm.at[sl, pl.ds(b, 1)],
                    out_q_hbm.at[pl.ds(dst_row, 1)],
                    loc_q_sem.at[sl],
                ).start()
                pltpu.make_async_copy(
                    sc_vm.at[sl, pl.ds(b, 1)],
                    out_sc_hbm.at[pl.ds(dst_row, 1)],
                    loc_sc_sem.at[sl],
                ).start()

            @pl.when(jnp.logical_and(in_bounds, jnp.logical_not(is_local)))
            def _():
                pltpu.make_async_remote_copy(
                    src_ref=q_vm.at[sl, pl.ds(b, 1)],
                    dst_ref=out_q_hbm.at[pl.ds(dst_row, 1)],
                    send_sem=send_q_sem.at[sl],
                    recv_sem=recv_q_sem.at[0],
                    device_id=(dst_id,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()
                pltpu.make_async_remote_copy(
                    src_ref=sc_vm.at[sl, pl.ds(b, 1)],
                    dst_ref=out_sc_hbm.at[pl.ds(dst_row, 1)],
                    send_sem=send_sc_sem.at[sl],
                    recv_sem=recv_sc_sem.at[0],
                    device_id=(dst_id,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

            ns_cur = ns_cur + jnp.where(
                jnp.logical_and(in_bounds, jnp.logical_not(is_local)),
                jnp.int32(1),
                jnp.int32(0),
            )
            nl_cur = nl_cur + jnp.where(
                jnp.logical_and(in_bounds, is_local), jnp.int32(1), jnp.int32(0)
            )

        return (
            jnp.where(sl == 0, ns_cur, ns0),
            jnp.where(sl == 0, nl_cur, nl0),
            jnp.where(sl == 1, ns_cur, ns1),
            jnp.where(sl == 1, nl_cur, nl1),
        )

    ns0, nl0, ns1, nl1 = lax.fori_loop(
        jnp.int32(0),
        n_chunks,
        _chunk_step,
        (jnp.int32(0), jnp.int32(0), jnp.int32(0), jnp.int32(0)),
    )
    _drain_slot(jnp.int32(0), ns0, nl0)
    _drain_slot(jnp.int32(1), ns1, nl1)

    n_recv = recv_cnt_sm[0]
    _rows_wait(recv_q_sem.at[0], out_q_hbm, n_recv)
    _rows_wait(recv_sc_sem.at[0], out_sc_hbm, n_recv)
    _all_pairs_barrier(ep_size)


def direct_write_combine_bf16_local(
    sorted_rows: jax.Array,
    route_ids: jax.Array,
    local_count: jax.Array,
    weights_sp: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...],
) -> jax.Array:
    """In-``shard_map`` BF16 HBM->remote-HBM direct-write + FP32 weighted combine."""
    m_pad, hidden = sorted_rows.shape
    chunk_size, top_k = weights_sp.shape
    ep_size = len(order)
    if not supports_direct_write_combine(m_pad, chunk_size, top_k, hidden, ep_size):
        raise ValueError(
            "Unsupported direct_write_combine_bf16 shape: "
            f"m_pad={m_pad}, chunk_size={chunk_size}, top_k={top_k}, "
            f"hidden={hidden}, ep_size={ep_size}"
        )
    sublanes = hidden // _LANE_DIM
    inv_order = invert_rank_order(order)
    packed_meta, local_cnt_1d, total_recv_1d = compute_direct_write_metadata(
        route_ids,
        local_count,
        inv_order=inv_order,
        chunk_size=chunk_size,
        top_k=top_k,
        axis_name=axis_name,
    )
    rows_3d = sorted_rows.reshape(m_pad, sublanes, _LANE_DIM)
    out_slots = chunk_size * top_k
    out_3d = pl.pallas_call(
        functools.partial(
            _bf16_direct_write_kernel,
            ep_size=ep_size,
            axis_name=axis_name,
        ),
        out_shape=jax.ShapeDtypeStruct((out_slots, sublanes, _LANE_DIM), sorted_rows.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID,
            has_side_effects=True,
            disable_bounds_checks=True,
        ),
        name=f"ergo_ep_direct_write_bf16_ep{ep_size}_t{chunk_size * ep_size}_h{hidden}",
    )(packed_meta, local_cnt_1d, total_recv_1d, rows_3d)

    y_f32 = out_3d.reshape(chunk_size, top_k, hidden).astype(jnp.float32)
    w_f32 = weights_sp.astype(jnp.float32)
    # Mask with jnp.where (never multiply) so unwritten padded HBM NaNs never leak.
    y_f32 = jnp.where((w_f32 != 0)[..., None], y_f32, jnp.float32(0.0))
    return jnp.sum(y_f32 * w_f32[..., None], axis=1).astype(sorted_rows.dtype)


def direct_write_combine_fp8_local(
    sorted_rows: jax.Array,
    route_ids: jax.Array,
    local_count: jax.Array,
    weights_sp: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...],
) -> jax.Array:
    """In-``shard_map`` VMEM-staged E4M3FN + FP32-scale direct-write combine (lossy)."""
    m_pad, hidden = sorted_rows.shape
    chunk_size, top_k = weights_sp.shape
    ep_size = len(order)
    if not supports_direct_write_combine(m_pad, chunk_size, top_k, hidden, ep_size):
        raise ValueError(
            "Unsupported direct_write_combine_fp8 shape: "
            f"m_pad={m_pad}, chunk_size={chunk_size}, top_k={top_k}, "
            f"hidden={hidden}, ep_size={ep_size}"
        )
    sublanes = hidden // _LANE_DIM
    b_pipe = 8 if (m_pad % 8 == 0 and chunk_size * top_k >= 8) else 1
    inv_order = invert_rank_order(order)
    packed_meta, local_cnt_1d, total_recv_1d = compute_direct_write_metadata(
        route_ids,
        local_count,
        inv_order=inv_order,
        chunk_size=chunk_size,
        top_k=top_k,
        axis_name=axis_name,
    )
    rows_3d = sorted_rows.reshape(m_pad, sublanes, _LANE_DIM)
    out_slots = chunk_size * top_k
    out_q_3d, out_sc_3d = pl.pallas_call(
        functools.partial(
            _fp8_direct_write_kernel,
            ep_size=ep_size,
            axis_name=axis_name,
            b_pipe=b_pipe,
            m_pad=m_pad,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((out_slots, sublanes, _LANE_DIM), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((out_slots, 1, _LANE_DIM), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            scratch_shapes=[
                pltpu.VMEM((2, b_pipe, sublanes, _LANE_DIM), sorted_rows.dtype),
                pltpu.VMEM((2, b_pipe, sublanes, _LANE_DIM), jnp.float8_e4m3fn),
                pltpu.VMEM((2, b_pipe, 1, _LANE_DIM), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),  # load_sem
                pltpu.SemaphoreType.DMA((2,)),  # send_q_sem
                pltpu.SemaphoreType.DMA((2,)),  # send_sc_sem
                pltpu.SemaphoreType.DMA((2,)),  # loc_q_sem
                pltpu.SemaphoreType.DMA((2,)),  # loc_sc_sem
                pltpu.SemaphoreType.DMA((1,)),  # recv_q_sem
                pltpu.SemaphoreType.DMA((1,)),  # recv_sc_sem
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID,
            has_side_effects=True,
            disable_bounds_checks=True,
        ),
        name=f"ergo_ep_direct_write_fp8_ep{ep_size}_t{chunk_size * ep_size}_h{hidden}",
    )(packed_meta, local_cnt_1d, total_recv_1d, rows_3d)

    w_f32 = weights_sp.astype(jnp.float32)
    valid_sp = (w_f32 != 0)[..., None]
    # Guard both quantized payload and scale BEFORE multiply to block HBM NaNs.
    q_f32 = jnp.where(
        valid_sp,
        out_q_3d.reshape(chunk_size, top_k, hidden).astype(jnp.float32),
        jnp.float32(0.0),
    )
    sc_f32 = jnp.where(
        valid_sp,
        out_sc_3d[:, 0, 0].reshape(chunk_size, top_k, 1),
        jnp.float32(0.0),
    )
    y_f32 = q_f32 * sc_f32
    return jnp.sum(y_f32 * w_f32[..., None], axis=1).astype(sorted_rows.dtype)


def ergo_ep_direct_write_combine_local(
    sorted_rows: jax.Array,
    route_ids: jax.Array,
    local_count: jax.Array,
    weights_sp: jax.Array,
    *,
    axis_name: str,
    order: tuple[int, ...],
    fp8_wire: bool = False,
) -> jax.Array:
    """In-``shard_map`` entry point dispatching BF16 or FP8 direct-write combine."""
    if fp8_wire:
        return direct_write_combine_fp8_local(
            sorted_rows,
            route_ids,
            local_count,
            weights_sp,
            axis_name=axis_name,
            order=order,
        )
    return direct_write_combine_bf16_local(
        sorted_rows,
        route_ids,
        local_count,
        weights_sp,
        axis_name=axis_name,
        order=order,
    )


def ergo_ep_direct_write_combine_ref(
    sorted_rows_all: jax.Array,
    route_ids_all: jax.Array,
    local_counts_all: jax.Array,
    weights_sp_all: jax.Array,
    *,
    order: tuple[int, ...],
    fp8_wire: bool = False,
    poison_unwritten_nan: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX multi-rank reference for CPU tests (exact routing + math).

    Args:
        sorted_rows_all: ``[ep, m_pad, H]`` bf16 per-mesh-rank sorted rows.
        route_ids_all: ``[ep, m_pad]`` int32 per-mesh-rank route ids.
        local_counts_all: ``[ep]`` int32 valid row counts per mesh rank.
        weights_sp_all: ``[ep, T_sp, top_k]`` fp32 routing weights per mesh rank
            (where mesh rank ``m`` owns logical token shard ``order[m]``).
        order: Logical TP/EP rank at each mesh position.
        fp8_wire: Simulate per-row ``float8_e4m3fn`` + ``float32`` scale wire.
        poison_unwritten_nan: Initialize landing buffers to ``NaN`` to prove
            padded/unwritten slots never leak into outputs.

    Returns:
        ``(routed_sp_all [ep, T_sp, H], total_recv_all [ep] int32)``.
    """
    ep_size, m_pad, hidden = sorted_rows_all.shape
    chunk_size, top_k = weights_sp_all.shape[1], weights_sp_all.shape[2]
    inv_order = invert_rank_order(order)
    out_slots = chunk_size * top_k

    init_val = jnp.nan if poison_unwritten_nan else 0.0
    out_buf = jnp.full((ep_size, out_slots, hidden), init_val, dtype=jnp.float32)
    recv_counts = jnp.zeros((ep_size,), dtype=jnp.int32)

    fp8_max = jnp.float32(_FP8_E4M3_MAX)
    min_scale = jnp.float32(1e-12)

    for src_m in range(ep_size):
        cnt = int(local_counts_all[src_m])
        if cnt <= 0:
            continue
        rids = route_ids_all[src_m, :cnt]
        rows = sorted_rows_all[src_m, :cnt].astype(jnp.float32)
        if fp8_wire:
            amax = jnp.max(jnp.abs(rows), axis=-1, keepdims=True)
            scale = jnp.maximum(amax / fp8_max, min_scale)
            q = jnp.clip(rows / scale, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
            rows = q.astype(jnp.float32) * scale
        else:
            rows = rows.astype(sorted_rows_all.dtype).astype(jnp.float32)

        tok = rids // top_k
        k_idx = rids - tok * top_k
        dst_rank = tok // chunk_size
        local_tok = tok - dst_rank * chunk_size
        dst_row = local_tok * top_k + k_idx
        inv_arr = jnp.asarray(inv_order, dtype=jnp.int32)
        dst_mesh = inv_arr[dst_rank]

        out_buf = out_buf.at[dst_mesh, dst_row].set(rows)
        is_remote = dst_mesh != src_m
        for dst_m in range(ep_size):
            add = jnp.sum((dst_mesh == dst_m) & is_remote, dtype=jnp.int32)
            recv_counts = recv_counts.at[dst_m].add(add)

    y_f32 = out_buf.reshape(ep_size, chunk_size, top_k, hidden)
    w_f32 = weights_sp_all.astype(jnp.float32)
    y_f32 = jnp.where((w_f32 != 0)[..., None], y_f32, jnp.float32(0.0))
    routed_sp = jnp.sum(y_f32 * w_f32[..., None], axis=2).astype(sorted_rows_all.dtype)
    return routed_sp, recv_counts
