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
"""Row-streaming hierarchical reduce-scatter over 16 devices (tpu7x 2x2x2).

Streams row tiles through VMEM in a 4-slot software pipeline overlapping
intra-chip phase 1 (HBM load + D2D), all three 3D-hypercube inter-chip steps
(s0, s1, s2), and HBM output stores simultaneously:

- Grid step r finishes s2 + starts store of block r-3, issues phase 1 of block
  r+1, finishes phase 1 and issues s0 of block r, finishes s0 and issues s1 of
  block r-1, and finishes s1 and issues s2 of block r-2.
- Each block's hidden dimension is split natively inside VMEM into three
  128-lane-aligned column strips (e.g. H=8192 -> (2816, 2688, 2688) =
  (22, 21, 21) * 128), taking the three hypercube axes in cyclic orders
  (0,1,2), (1,2,0), (2,0,1). This keeps all 3 ICI axes active on every step
  with ZERO external padding/slicing HBM copy.
- Supports arbitrary chip-paired mesh permutations (e.g. DCP=2 Gray-code
  rank-ordered meshes) via `mesh_to_phys_chip`, keeping every remote DMA
  strictly 1-hop over physical ICI.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fp8_wire
from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
    _lookup_int,
    normalize_mesh_to_phys_chip,
)

_NUM_DEVICES = 16
_NUM_CHIPS = 8
_NUM_DIMS = 3
_SLOTS = 4
_LANE_ALIGN = 128
_SUBLANE_ALIGN = 8
_MAX_SUB_TILE = 16
_CANDIDATE_BLOCK_ROWS = (16, 32, 8)
_VMEM_LIMIT_BYTES = 56 << 20
_VMEM_HEADROOM_BYTES = 2 << 20


def col_splits_16(
    hidden: int,
    col_widths: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return `(starts, widths)` splitting `hidden` into 3 128-aligned strips."""
    if col_widths is None:
        if hidden % _LANE_ALIGN != 0 or hidden < _NUM_DIMS * _LANE_ALIGN:
            raise ValueError(
                f"hidden={hidden} must be a multiple of {_LANE_ALIGN} and >= "
                f"{_NUM_DIMS * _LANE_ALIGN}"
            )
        num_tiles = hidden // _LANE_ALIGN
        q, rem = divmod(num_tiles, _NUM_DIMS)
        widths = tuple(
            (q + (1 if h < rem else 0)) * _LANE_ALIGN for h in range(_NUM_DIMS)
        )
    else:
        widths = tuple(int(w) for w in col_widths)
        if (
            len(widths) != _NUM_DIMS
            or sum(widths) != hidden
            or any(w <= 0 or w % _LANE_ALIGN != 0 for w in widths)
        ):
            raise ValueError(
                f"col_widths={widths} must be 3 positive multiples of "
                f"{_LANE_ALIGN} summing to hidden={hidden}"
            )
    starts = (0, widths[0], widths[0] + widths[1])
    return starts, widths


def _vmem_buffers_16(
    hidden: int,
    block_rows: int,
    fp8_comm: bool,
    col_widths: tuple[int, int, int] | None = None,
) -> list[tuple[tuple[int, ...], str]]:
    """VMEM scratch buffers of `reduce_scatter_stream_16_local` as `(shape, kind)`.

    Order matches `_kernel`'s positional scratch arguments:
      sums, p1_recv_buf,
      s0_send_fp8_0..2, s0_recv_0..2,
      s1_send_fp8_0..2, s1_recv_0..2,
      s2_send_fp8_0..2, s2_recv_0..2.
    """
    _, widths = col_splits_16(hidden, col_widths)
    unused_4d = (1, 1, _SUBLANE_ALIGN, _LANE_ALIGN)
    unused_3d = (1, _SUBLANE_ALIGN, _LANE_ALIGN)
    bufs: list[tuple[tuple[int, ...], str]] = [
        ((_SLOTS, _NUM_CHIPS, block_rows, hidden), "x"),
        ((_SLOTS, _NUM_CHIPS, block_rows, hidden), "x"),
    ]
    for w in widths:
        bufs.append(((_SLOTS, 4, block_rows, w) if fp8_comm else unused_4d, "fp8"))
    for w in widths:
        bufs.append(((_SLOTS, 4, block_rows, w), "wire"))
    for w in widths:
        bufs.append(((_SLOTS, 2, block_rows, w) if fp8_comm else unused_4d, "fp8"))
    for w in widths:
        bufs.append(((_SLOTS, 2, block_rows, w), "wire"))
    for w in widths:
        bufs.append(((_SLOTS, block_rows, w) if fp8_comm else unused_3d, "fp8"))
    for w in widths:
        bufs.append(((_SLOTS, block_rows, w), "wire"))
    return bufs


def scratch_bytes_16(
    hidden: int,
    itemsize: int,
    block_rows: int,
    fp8_comm: bool = False,
    col_widths: tuple[int, int, int] | None = None,
) -> int:
    size = {"x": itemsize, "fp8": 1, "wire": 1 if fp8_comm else itemsize}
    return sum(
        math.prod(shape) * size[kind]
        for shape, kind in _vmem_buffers_16(hidden, block_rows, fp8_comm, col_widths)
    )


def pick_block_rows_16(
    rows: int,
    hidden: int,
    itemsize: int,
    fp8_comm: bool = False,
    col_widths: tuple[int, int, int] | None = None,
) -> int | None:
    """Pick the best `block_rows` for 16-device 3D VMEM streaming, or None."""
    chunk, rem = divmod(rows, _NUM_DEVICES)
    if (
        rem != 0
        or chunk < _SUBLANE_ALIGN
        or hidden % _LANE_ALIGN != 0
        or hidden < _NUM_DIMS * _LANE_ALIGN
    ):
        return None
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    # Prefer a tile size that fills all 4 pipeline slots (`num_blocks >= 4`)
    # with comfortable VMEM headroom (`16` -> 23 MiB at H=8192, `8` -> 11.5 MiB).
    for min_blocks in (_SLOTS, 1):
        for br in _CANDIDATE_BLOCK_ROWS:
            if (
                chunk % br == 0
                and chunk // br >= min_blocks
                and scratch_bytes_16(hidden, itemsize, br, fp8_comm, col_widths)
                <= budget
            ):
                return br
    return None


def supports_stream_16(
    rows: int,
    hidden: int,
    itemsize: int,
    *,
    block_rows: int | None = None,
    fp8_comm: bool = False,
    col_widths: tuple[int, int, int] | None = None,
) -> bool:
    """Whether `rows x hidden` per device fits the 16-device 3D streaming kernel."""
    chunk, rem = divmod(rows, _NUM_DEVICES)
    if (
        rem != 0
        or chunk < _SUBLANE_ALIGN
        or hidden % _LANE_ALIGN != 0
        or hidden < _NUM_DIMS * _LANE_ALIGN
    ):
        return False
    if col_widths is not None:
        try:
            col_splits_16(hidden, col_widths)
        except ValueError:
            return False
    if block_rows is None:
        return (
            pick_block_rows_16(rows, hidden, itemsize, fp8_comm, col_widths)
            is not None
        )
    if block_rows < _SUBLANE_ALIGN or block_rows % _SUBLANE_ALIGN != 0:
        return False
    if chunk % block_rows != 0:
        return False
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    return (
        scratch_bytes_16(hidden, itemsize, block_rows, fp8_comm, col_widths) <= budget
    )


def _kernel(
    x_ref,
    o_ref,
    sums,
    p1_recv_buf,
    s0_send_fp8_0,
    s0_send_fp8_1,
    s0_send_fp8_2,
    s0_recv_0,
    s0_recv_1,
    s0_recv_2,
    s1_send_fp8_0,
    s1_send_fp8_1,
    s1_send_fp8_2,
    s1_recv_0,
    s1_recv_1,
    s1_recv_2,
    s2_send_fp8_0,
    s2_send_fp8_1,
    s2_send_fp8_2,
    s2_recv_0,
    s2_recv_1,
    s2_recv_2,
    load_sem,
    p1_send_sem,
    p1_recv_sem,
    s0_send_sem,
    s0_recv_sem,
    s1_send_sem,
    s1_recv_sem,
    s2_send_sem,
    s2_recv_sem,
    store_sem,
    p1_slot_free,
    s0_slot_free,
    s1_slot_free,
    s2_slot_free,
    *,
    axis_name: str,
    chunk_rows: int,
    block_rows: int,
    num_blocks: int,
    col_starts: tuple[int, int, int],
    col_widths: tuple[int, int, int],
    fp8: bool,
    scale: float,
    inv_scale: float,
    kernel_order: tuple[int, ...],
    mesh_to_phys_chip: tuple[int, ...] | None,
):
    s0_send_fp8 = (s0_send_fp8_0, s0_send_fp8_1, s0_send_fp8_2)
    s0_recv_buf = (s0_recv_0, s0_recv_1, s0_recv_2)
    s1_send_fp8 = (s1_send_fp8_0, s1_send_fp8_1, s1_send_fp8_2)
    s1_recv_buf = (s1_recv_0, s1_recv_1, s1_recv_2)
    s2_send_fp8 = (s2_send_fp8_0, s2_send_fp8_1, s2_send_fp8_2)
    s2_recv_buf = (s2_recv_0, s2_recv_1, s2_recv_2)

    sub_tile = min(block_rows, _MAX_SUB_TILE)
    r = pl.program_id(0)
    me = jax.lax.axis_index(axis_name)
    bit = me % 2
    partner_bit = 1 - bit
    partner = me + 1 - 2 * bit
    logical = pl.DeviceIdType.LOGICAL

    if mesh_to_phys_chip is None:
        chip = me // 2
        neighbours = (
            (chip ^ 1) * 2 + bit,
            (chip ^ 2) * 2 + bit,
            (chip ^ 4) * 2 + bit,
        )
    else:
        inv_m2p = [0] * _NUM_CHIPS
        for mc, pc in enumerate(mesh_to_phys_chip):
            inv_m2p[pc] = mc
        inv_m2p_t = tuple(inv_m2p)
        chip = _lookup_int(mesh_to_phys_chip, me // 2)
        neighbours = tuple(
            _lookup_int(inv_m2p_t, chip ^ (1 << d)) * 2 + bit for d in range(_NUM_DIMS)
        )

    dim_bits = (chip & 1, (chip >> 1) & 1, (chip >> 2) & 1)

    # Column strip h reduces along hypercube dims (h, (h+1)%3, (h+2)%3).
    # After phase 1 each device holds 8 chip chunks:
    #   step 0 keeps the 4 chunks matching dim d0 = h,
    #   step 1 keeps the 2 chunks matching (d0, d1),
    #   step 2 keeps only its own chip's chunk.
    def step0_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        inv_b0 = (1 - dim_bits[d0]) * (1 << d0)
        return [
            inv_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def step0_keep_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        own_b0 = dim_bits[d0] * (1 << d0)
        return [
            own_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def step1_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + (1 - dim_bits[d1]) * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def step1_keep_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + dim_bits[d1] * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def step2_send_chip(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        return (
            dim_bits[d0] * (1 << d0)
            + dim_bits[d1] * (1 << d1)
            + (1 - dim_bits[d2]) * (1 << d2)
        )

    def strip(view, h: int):
        return view.at[:, pl.ds(col_starts[h], col_widths[h])]

    def rows(c: int, b, blk):
        src = jnp.where(
            b == 0,
            jnp.int32(kernel_order[2 * c]),
            jnp.int32(kernel_order[2 * c + 1]),
        )
        return pl.ds(src * chunk_rows + blk * block_rows, block_rows)

    def p1_send(blk, sl, c: int):
        return pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rows(c, partner_bit, blk), :],
            dst_ref=p1_recv_buf.at[sl, c],
            send_sem=p1_send_sem.at[sl, c],
            recv_sem=p1_recv_sem.at[sl, c],
            device_id=partner,
            device_id_type=logical,
        )

    def load(blk, sl, c: int):
        return pltpu.make_async_copy(
            x_ref.at[rows(c, bit, blk), :], sums.at[sl, c], load_sem.at[sl, c]
        )

    def s0_send(sl, h: int, j: int):
        src = (
            s0_send_fp8[h].at[sl, j]
            if fp8
            else strip(sums.at[sl, step0_send_chips(h)[j]], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s0_recv_buf[h].at[sl, j],
            send_sem=s0_send_sem.at[sl, h, j],
            recv_sem=s0_recv_sem.at[sl, h, j],
            device_id=neighbours[h],
            device_id_type=logical,
        )

    def s1_send(sl, h: int, j: int):
        src = (
            s1_send_fp8[h].at[sl, j]
            if fp8
            else strip(sums.at[sl, step1_send_chips(h)[j]], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s1_recv_buf[h].at[sl, j],
            send_sem=s1_send_sem.at[sl, h, j],
            recv_sem=s1_recv_sem.at[sl, h, j],
            device_id=neighbours[(h + 1) % 3],
            device_id_type=logical,
        )

    def s2_send(sl, h: int):
        src = (
            s2_send_fp8[h].at[sl]
            if fp8
            else strip(sums.at[sl, step2_send_chip(h)], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s2_recv_buf[h].at[sl],
            send_sem=s2_send_sem.at[sl, h],
            recv_sem=s2_recv_sem.at[sl, h],
            device_id=neighbours[(h + 2) % 3],
            device_id_type=logical,
        )

    def store(blk, sl):
        return pltpu.make_async_copy(
            sums.at[sl, chip],
            o_ref.at[pl.ds(blk * block_rows, block_rows), :],
            store_sem.at[sl],
        )

    def wait_recv(buf, sem):
        pltpu.make_async_copy(buf, buf, sem).wait()

    def add_into(dst, src):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dst[s, :] = dst[s, :] + src[s, :]

    def add_dequantized_into(dst, src):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dq = fp8_wire.dequantize_to_bf16(src[s, :], scale)
            dst[s, :] = dst[s, :] + dq

    def quantize(dst, src):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dst[s, :] = fp8_wire.quantize(src[s, :].astype(jnp.float32), inv_scale)

    add_received = add_dequantized_into if fp8 else add_into

    def signal_peers(sem, peers):
        for p in peers:
            pl.semaphore_signal(sem, 1, device_id=p, device_id_type=logical)

    def issue_p1(blk, sl):
        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(p1_slot_free.at[sl], 1)
            store(blk - _SLOTS, sl).wait()

        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).start()
            load(blk, sl, c).start()

    def finish_p1_issue_s0(blk, sl):
        for c in range(_NUM_CHIPS):
            load(blk, sl, c).wait()
            wait_recv(p1_recv_buf.at[sl, c], p1_recv_sem.at[sl, c])
            add_into(sums.at[sl, c], p1_recv_buf.at[sl, c])

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(p1_slot_free.at[sl], [partner])

        if fp8:
            for j in range(4):
                for h in range(_NUM_DIMS):
                    quantize(
                        s0_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step0_send_chips(h)[j]], h),
                    )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s0_slot_free.at[sl], _NUM_DIMS)

        # Interleave across h so all 3 ICI axes launch immediately on j=0.
        for j in range(4):
            for h in range(_NUM_DIMS):
                s0_send(sl, h, j).start()

    def finish_s0_issue_s1(blk, sl):
        for j in range(4):
            for h in range(_NUM_DIMS):
                wait_recv(s0_recv_buf[h].at[sl, j], s0_recv_sem.at[sl, h, j])
                add_received(
                    strip(sums.at[sl, step0_keep_chips(h)[j]], h),
                    s0_recv_buf[h].at[sl, j],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s0_slot_free.at[sl], list(neighbours))

        if fp8:
            for j in range(2):
                for h in range(_NUM_DIMS):
                    quantize(
                        s1_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step1_send_chips(h)[j]], h),
                    )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s1_slot_free.at[sl], _NUM_DIMS)

        for j in range(2):
            for h in range(_NUM_DIMS):
                s1_send(sl, h, j).start()

    def finish_s1_issue_s2(blk, sl):
        for j in range(2):
            for h in range(_NUM_DIMS):
                wait_recv(s1_recv_buf[h].at[sl, j], s1_recv_sem.at[sl, h, j])
                add_received(
                    strip(sums.at[sl, step1_keep_chips(h)[j]], h),
                    s1_recv_buf[h].at[sl, j],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s1_slot_free.at[sl], list(neighbours))

        if fp8:
            for h in range(_NUM_DIMS):
                quantize(
                    s2_send_fp8[h].at[sl],
                    strip(sums.at[sl, step2_send_chip(h)], h),
                )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s2_slot_free.at[sl], _NUM_DIMS)

        for h in range(_NUM_DIMS):
            s2_send(sl, h).start()

    def finish_s2_store(blk, sl):
        for h in range(_NUM_DIMS):
            wait_recv(s2_recv_buf[h].at[sl], s2_recv_sem.at[sl, h])
            add_received(strip(sums.at[sl, chip], h), s2_recv_buf[h].at[sl])

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s2_slot_free.at[sl], list(neighbours))

        store(blk, sl).start()
        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).wait_send()
        for h in range(_NUM_DIMS):
            for j in range(4):
                s0_send(sl, h, j).wait_send()
            for j in range(2):
                s1_send(sl, h, j).wait_send()
            s2_send(sl, h).wait_send()

    slot = r % _SLOTS

    # Block r - 3 shares its slot with block r + 1, so it is finished first.
    @pl.when(r == 0)
    def _():
        issue_p1(0, 0)

    @pl.when(r >= 3)
    def _():
        finish_s2_store(r - 3, (r + _SLOTS - 3) % _SLOTS)

    @pl.when(r + 1 < num_blocks)
    def _():
        issue_p1(r + 1, (r + 1) % _SLOTS)

    finish_p1_issue_s0(r, slot)

    @pl.when(r >= 1)
    def _():
        finish_s0_issue_s1(r - 1, (r + _SLOTS - 1) % _SLOTS)

    @pl.when(r >= 2)
    def _():
        finish_s1_issue_s2(r - 2, (r + _SLOTS - 2) % _SLOTS)

    @pl.when(r == num_blocks - 1)
    def _():
        finish_s0_issue_s1(r, slot)
        if num_blocks >= 2:
            finish_s1_issue_s2(r - 1, (r + _SLOTS - 1) % _SLOTS)
        if num_blocks >= 3:
            finish_s2_store(r - 2, (r + _SLOTS - 2) % _SLOTS)
        finish_s1_issue_s2(r, slot)
        if num_blocks >= 2:
            finish_s2_store(r - 1, (r + _SLOTS - 1) % _SLOTS)
        finish_s2_store(r, slot)
        for back in range(min(_SLOTS, num_blocks)):
            store(r - back, (r + _SLOTS - back) % _SLOTS).wait()


def reduce_scatter_stream_16_local(
    local_x: jax.Array,
    *,
    axis_name: str = "x",
    fp8_comm: bool = False,
    fp8_static_scale: float = 16.0,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    col_widths: tuple[int, int, int] | None = None,
) -> jax.Array:
    """16-device 3D-hypercube VMEM-streaming reduce-scatter (zero external pad).

    Mesh index `m` receives the sum of input row block `order[m]` (or `m` when
    `order` is None). Pass `mesh_to_phys_chip` when mesh indices are not in
    ascending physical chip-pair order (e.g. DCP=2 Gray-code meshes).
    """
    rows_per_device, hidden = local_x.shape
    dtype = local_x.dtype
    itemsize = jnp.dtype(dtype).itemsize
    if block_rows is None:
        block_rows = pick_block_rows_16(
            rows_per_device, hidden, itemsize, fp8_comm=fp8_comm, col_widths=col_widths
        )
        if block_rows is None:
            raise ValueError(
                f"reduce_scatter_stream_16_local does not support shape "
                f"{rows_per_device}x{hidden} (itemsize={itemsize})"
            )
    else:
        if not supports_stream_16(
            rows_per_device,
            hidden,
            itemsize,
            block_rows=block_rows,
            fp8_comm=fp8_comm,
            col_widths=col_widths,
        ):
            raise ValueError(
                f"reduce_scatter_stream_16_local does not support shape "
                f"{rows_per_device}x{hidden} with block_rows={block_rows}"
            )

    col_starts, resolved_widths = col_splits_16(hidden, col_widths)
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    raw_order = tuple(range(_NUM_DEVICES)) if order is None else tuple(order)
    if len(raw_order) != _NUM_DEVICES or sorted(raw_order) != list(range(_NUM_DEVICES)):
        raise ValueError(f"order must be a permutation of 0..15; got {raw_order}")
    if m2p is None:
        kernel_order = raw_order
    else:
        remapped = [0] * _NUM_DEVICES
        for mesh_idx, block_idx in enumerate(raw_order):
            phys_dev = m2p[mesh_idx // 2] * 2 + (mesh_idx % 2)
            remapped[phys_dev] = block_idx
        kernel_order = tuple(remapped)

    chunk_rows = rows_per_device // _NUM_DEVICES
    num_blocks = chunk_rows // block_rows
    fp8_dtype = jnp.float8_e4m3fn
    wire_dtype = fp8_dtype if fp8_comm else dtype
    kind_dtype = {"x": dtype, "fp8": fp8_dtype, "wire": wire_dtype}

    scratch = [
        *(
            pltpu.VMEM(shape, kind_dtype[kind])
            for shape, kind in _vmem_buffers_16(
                hidden, block_rows, fp8_comm, resolved_widths
            )
        ),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
    ]
    kernel = functools.partial(
        _kernel,
        axis_name=axis_name,
        chunk_rows=chunk_rows,
        block_rows=block_rows,
        num_blocks=num_blocks,
        col_starts=col_starts,
        col_widths=resolved_widths,
        fp8=fp8_comm,
        scale=1.0 / fp8_static_scale,
        inv_scale=fp8_static_scale,
        kernel_order=kernel_order,
        mesh_to_phys_chip=m2p,
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((chunk_rows, hidden), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=scratch,
            grid=(num_blocks,),
        ),
        name=f"hier_rs_stream16_r{block_rows}{'_fp8' if fp8_comm else ''}",
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
    )(local_x)
