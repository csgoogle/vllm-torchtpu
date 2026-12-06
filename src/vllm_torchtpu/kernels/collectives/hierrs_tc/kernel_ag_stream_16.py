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
"""0-ULP bit-exact row-streaming 3D All-Gather over 16 devices (tpu7x 2x2x2).

Pure-DMA dual of `kernel_stream_16.py` (zero VPU ops, zero rounding, zero
external padding/slicing):

- Input per device: `local_x` of shape `(chunk_rows, hidden)` in HBM
  (`bfloat16`, `uint8`, `float8_e4m3fn`, etc.).
- Output per device: `(16 * chunk_rows, hidden)` in HBM, where row block
  `order[m]` holds mesh device `m`'s `local_x` (default `order = 0..15`,
  bit-identical to `jax.lax.all_gather(local_x, axis_name, tiled=True)`).
- Streams `block_rows`-row tiles through a 4-slot VMEM buffer (`8 MiB` at
  `block_rows=16, H=8192, bf16`; `4 MiB` for `u8`/`fp8`), overlapping:
    - `g0` (1-chunk ICI exchange along dim `(h+2)%3`) on block `r`,
    - `g1` (2-chunk ICI exchange along dim `(h+1)%3`) on block `r-1`,
    - `g2` (4-chunk ICI exchange along dim `h`) on block `r-2`,
    - local HBM stores (`8` chunks) + intra-chip D2D writes directly into
      partner's HBM output (`8` chunks) on block `r-3`.
- Splits `hidden` natively into three 128-lane-aligned column strips
  (e.g. `H=8192 -> (2816, 2688, 2688)`) so all 3 ICI axes run concurrently on
  every step with zero external `jnp.pad`.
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

from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
    col_splits_16,
)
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
_VMEM_LIMIT_BYTES = 56 << 20
_VMEM_HEADROOM_BYTES = 2 << 20


def scratch_bytes_ag_16(hidden: int, itemsize: int, block_rows: int) -> int:
    """Total VMEM scratch bytes for `all_gather_stream_16_local`."""
    return _SLOTS * _NUM_CHIPS * block_rows * hidden * itemsize


def pick_block_rows_ag_16(
    chunk_rows: int,
    hidden: int,
    itemsize: int,
    col_widths: tuple[int, int, int] | None = None,
) -> int | None:
    """Pick the best `block_rows` for 16-device 3D VMEM streaming All-Gather."""
    if (
        chunk_rows < _SUBLANE_ALIGN
        or hidden % _LANE_ALIGN != 0
        or hidden < _NUM_DIMS * _LANE_ALIGN
    ):
        return None
    if col_widths is not None:
        try:
            col_splits_16(hidden, col_widths)
        except ValueError:
            return None
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    # 1-byte dtypes (u8/fp8) pack 4x8 sublanes per 32x128 tile, so prefer 32
    # rows when >=4 pipeline blocks fit; 2-byte bf16 prefers 16 (matching
    # kernel_stream_16's silicon-optimal tile).
    candidates = (32, 16, 8) if itemsize == 1 else (16, 32, 8)
    for min_blocks in (_SLOTS, 1):
        for br in candidates:
            if (
                chunk_rows % br == 0
                and chunk_rows // br >= min_blocks
                and scratch_bytes_ag_16(hidden, itemsize, br) <= budget
            ):
                return br
    return None


def supports_ag_stream_16(
    chunk_rows: int,
    hidden: int,
    itemsize: int,
    *,
    block_rows: int | None = None,
    col_widths: tuple[int, int, int] | None = None,
) -> bool:
    """Whether per-device `(chunk_rows, hidden)` fits 16-device 3D All-Gather."""
    if (
        chunk_rows < _SUBLANE_ALIGN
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
        return pick_block_rows_ag_16(chunk_rows, hidden, itemsize, col_widths) is not None
    if block_rows < _SUBLANE_ALIGN or block_rows % _SUBLANE_ALIGN != 0:
        return False
    if chunk_rows % block_rows != 0:
        return False
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    return scratch_bytes_ag_16(hidden, itemsize, block_rows) <= budget


def _kernel(
    x_ref,
    o_ref,
    buf,
    load_sem,
    g0_send_sem,
    g0_recv_sem,
    g1_send_sem,
    g1_recv_sem,
    g2_send_sem,
    g2_recv_sem,
    store_sem,
    p1_send_sem,
    p1_recv_sem,
    buf_slot_free,
    p1_slot_free,
    *,
    axis_name: str,
    chunk_rows: int,
    block_rows: int,
    num_blocks: int,
    col_starts: tuple[int, int, int],
    col_widths: tuple[int, int, int],
    kernel_out_order: tuple[int, ...],
    mesh_to_phys_chip: tuple[int, ...] | None,
):
    r = pl.program_id(0)
    me = jax.lax.axis_index(axis_name)
    bit = me % 2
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

    # Column strip h gathers along dims (d2, d1, d0) = ((h+2)%3, (h+1)%3, h),
    # exact reverse of kernel_stream_16:
    #   g0 (dim d2): send 1 chip (self), recv 1 chip (chip ^ (1<<d2))
    #   g1 (dim d1): send 2 chips matching (d0, d1), recv 2 chips flipping d1
    #   g2 (dim d0): send 4 chips matching d0, recv 4 chips flipping d0
    # Every incoming chip lands directly at its own chip index in `buf[sl, c]`,
    # so all 8 chip slots are pairwise disjoint across load/g0/g1/g2.
    def g0_recv_chip(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        return (
            dim_bits[d0] * (1 << d0)
            + dim_bits[d1] * (1 << d1)
            + (1 - dim_bits[d2]) * (1 << d2)
        )

    def g1_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + dim_bits[d1] * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def g1_recv_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + (1 - dim_bits[d1]) * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def g2_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        own_b0 = dim_bits[d0] * (1 << d0)
        return [
            own_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def g2_recv_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        inv_b0 = (1 - dim_bits[d0]) * (1 << d0)
        return [
            inv_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def strip(view, h: int):
        return view.at[:, pl.ds(col_starts[h], col_widths[h])]

    def out_rows(c: int, b, blk):
        dst_blk = jnp.where(
            b == 0,
            jnp.int32(kernel_out_order[2 * c]),
            jnp.int32(kernel_out_order[2 * c + 1]),
        )
        return pl.ds(dst_blk * chunk_rows + blk * block_rows, block_rows)

    def load(blk, sl):
        return pltpu.make_async_copy(
            x_ref.at[pl.ds(blk * block_rows, block_rows), :],
            buf.at[sl, chip],
            load_sem.at[sl],
        )

    def g0_send(sl, h: int):
        s = strip(buf.at[sl, chip], h)
        return pltpu.make_async_remote_copy(
            src_ref=s,
            dst_ref=s,
            send_sem=g0_send_sem.at[sl, h],
            recv_sem=g0_recv_sem.at[sl, h],
            device_id=neighbours[(h + 2) % 3],
            device_id_type=logical,
        )

    def g1_send(sl, h: int, j: int):
        s = strip(buf.at[sl, g1_send_chips(h)[j]], h)
        return pltpu.make_async_remote_copy(
            src_ref=s,
            dst_ref=s,
            send_sem=g1_send_sem.at[sl, h, j],
            recv_sem=g1_recv_sem.at[sl, h, j],
            device_id=neighbours[(h + 1) % 3],
            device_id_type=logical,
        )

    def g2_send(sl, h: int, j: int):
        s = strip(buf.at[sl, g2_send_chips(h)[j]], h)
        return pltpu.make_async_remote_copy(
            src_ref=s,
            dst_ref=s,
            send_sem=g2_send_sem.at[sl, h, j],
            recv_sem=g2_recv_sem.at[sl, h, j],
            device_id=neighbours[h],
            device_id_type=logical,
        )

    def store(blk, sl, c: int):
        return pltpu.make_async_copy(
            buf.at[sl, c],
            o_ref.at[out_rows(c, bit, blk), :],
            store_sem.at[sl, c],
        )

    def p1_send(blk, sl, c: int):
        # Send chip c (our chiplet `bit`) directly from VMEM into partner's HBM
        # output `o_ref` — zero intermediate partner VMEM buffer or HBM bounce.
        return pltpu.make_async_remote_copy(
            src_ref=buf.at[sl, c],
            dst_ref=o_ref.at[out_rows(c, bit, blk), :],
            send_sem=p1_send_sem.at[sl, c],
            recv_sem=p1_recv_sem.at[sl, c],
            device_id=partner,
            device_id_type=logical,
        )

    def wait_recv(vmem_ref, sem):
        pltpu.make_async_copy(vmem_ref, vmem_ref, sem).wait()

    def signal_peers(sem, peers):
        for p in peers:
            pl.semaphore_signal(sem, 1, device_id=p, device_id_type=logical)

    def drain_p1_store(blk, sl):
        # Wait on all reads from `buf[sl]` (local HBM stores + partner D2D +
        # inter-chip sends) and all partner D2D writes into our `o_ref[blk]`.
        for c in range(_NUM_CHIPS):
            store(blk, sl, c).wait()
            p1_send(blk, sl, c).wait_send()
            # `buf.at[sl, c]` matches exact byte size of partner's `o_ref` tile.
            wait_recv(buf.at[sl, c], p1_recv_sem.at[sl, c])
        for h in range(_NUM_DIMS):
            g0_send(sl, h).wait_send()
            for j in range(2):
                g1_send(sl, h, j).wait_send()
            for j in range(4):
                g2_send(sl, h, j).wait_send()

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(p1_slot_free.at[sl], [partner])
            signal_peers(buf_slot_free.at[sl], list(neighbours))

    def load_issue_g0(blk, sl):
        op = load(blk, sl)
        op.start()
        op.wait()

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(buf_slot_free.at[sl], _NUM_DIMS)

        for h in range(_NUM_DIMS):
            g0_send(sl, h).start()

    def finish_g0_issue_g1(blk, sl):
        for h in range(_NUM_DIMS):
            wait_recv(strip(buf.at[sl, g0_recv_chip(h)], h), g0_recv_sem.at[sl, h])
        for j in range(2):
            for h in range(_NUM_DIMS):
                g1_send(sl, h, j).start()

    def finish_g1_issue_g2(blk, sl):
        for j in range(2):
            for h in range(_NUM_DIMS):
                wait_recv(
                    strip(buf.at[sl, g1_recv_chips(h)[j]], h),
                    g1_recv_sem.at[sl, h, j],
                )
        for j in range(4):
            for h in range(_NUM_DIMS):
                g2_send(sl, h, j).start()

    def finish_g2_issue_p1_store(blk, sl):
        for j in range(4):
            for h in range(_NUM_DIMS):
                wait_recv(
                    strip(buf.at[sl, g2_recv_chips(h)[j]], h),
                    g2_recv_sem.at[sl, h, j],
                )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(p1_slot_free.at[sl], 1)

        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).start()
            store(blk, sl, c).start()

    slot = r % _SLOTS

    # Block r - 4 shares slot `r % 4` with block r; drain it first.
    @pl.when(r >= 4)
    def _():
        drain_p1_store(r - 4, slot)

    load_issue_g0(r, slot)

    @pl.when(r >= 1)
    def _():
        finish_g0_issue_g1(r - 1, (r + _SLOTS - 1) % _SLOTS)

    @pl.when(r >= 2)
    def _():
        finish_g1_issue_g2(r - 2, (r + _SLOTS - 2) % _SLOTS)

    @pl.when(r >= 3)
    def _():
        finish_g2_issue_p1_store(r - 3, (r + _SLOTS - 3) % _SLOTS)

    @pl.when(r == num_blocks - 1)
    def _():
        finish_g0_issue_g1(r, slot)
        if num_blocks >= 2:
            finish_g1_issue_g2(r - 1, (r + _SLOTS - 1) % _SLOTS)
        if num_blocks >= 3:
            finish_g2_issue_p1_store(r - 2, (r + _SLOTS - 2) % _SLOTS)
        if num_blocks >= 4:
            drain_p1_store(r - 3, (r + _SLOTS - 3) % _SLOTS)
        finish_g1_issue_g2(r, slot)
        if num_blocks >= 2:
            finish_g2_issue_p1_store(r - 1, (r + _SLOTS - 1) % _SLOTS)
        if num_blocks >= 3:
            drain_p1_store(r - 2, (r + _SLOTS - 2) % _SLOTS)
        finish_g2_issue_p1_store(r, slot)
        if num_blocks >= 2:
            drain_p1_store(r - 1, (r + _SLOTS - 1) % _SLOTS)
        drain_p1_store(r, slot)


def all_gather_stream_16_local(
    local_x: jax.Array,
    *,
    axis_name: str = "x",
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    col_widths: tuple[int, int, int] | None = None,
) -> jax.Array:
    """0-ULP bit-exact 16-device 3D-hypercube VMEM-streaming All-Gather.

    Gathers `local_x` of shape `(chunk_rows, hidden)` across 16 devices into
    `(16 * chunk_rows, hidden)`. Output row block `order[m]` holds mesh device
    `m`'s `local_x` (default `order = 0..15`, bit-identical to
    `jax.lax.all_gather(local_x, axis_name, tiled=True)`).
    """
    chunk_rows, hidden = local_x.shape
    dtype = local_x.dtype
    itemsize = jnp.dtype(dtype).itemsize
    if block_rows is None:
        block_rows = pick_block_rows_ag_16(
            chunk_rows, hidden, itemsize, col_widths=col_widths
        )
        if block_rows is None:
            raise ValueError(
                f"all_gather_stream_16_local does not support shape "
                f"{chunk_rows}x{hidden} (itemsize={itemsize})"
            )
    else:
        if not supports_ag_stream_16(
            chunk_rows,
            hidden,
            itemsize,
            block_rows=block_rows,
            col_widths=col_widths,
        ):
            raise ValueError(
                f"all_gather_stream_16_local does not support shape "
                f"{chunk_rows}x{hidden} with block_rows={block_rows}"
            )

    col_starts, resolved_widths = col_splits_16(hidden, col_widths)
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    raw_order = tuple(range(_NUM_DEVICES)) if order is None else tuple(order)
    if len(raw_order) != _NUM_DEVICES or sorted(raw_order) != list(range(_NUM_DEVICES)):
        raise ValueError(f"order must be a permutation of 0..15; got {raw_order}")
    if m2p is None:
        kernel_out_order = raw_order
    else:
        inv_m2p = [0] * _NUM_CHIPS
        for mc, pc in enumerate(m2p):
            inv_m2p[pc] = mc
        remapped = [0] * _NUM_DEVICES
        for phys_chip in range(_NUM_CHIPS):
            mesh_chip = inv_m2p[phys_chip]
            for b in range(2):
                remapped[2 * phys_chip + b] = raw_order[2 * mesh_chip + b]
        kernel_out_order = tuple(remapped)

    num_blocks = chunk_rows // block_rows
    scratch = [
        pltpu.VMEM((_SLOTS, _NUM_CHIPS, block_rows, hidden), dtype),
        pltpu.SemaphoreType.DMA((_SLOTS,)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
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
        kernel_out_order=kernel_out_order,
        mesh_to_phys_chip=m2p,
    )
    dtype_tag = "u8" if itemsize == 1 else "bf16"
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((_NUM_DEVICES * chunk_rows, hidden), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=scratch,
            grid=(num_blocks,),
        ),
        name=f"hier_ag_stream16_{dtype_tag}_r{block_rows}",
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
    )(local_x)
