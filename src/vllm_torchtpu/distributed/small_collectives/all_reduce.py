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
"""All-reduce of a small bf16 [rows, hidden] block as one Pallas kernel.

    one-shot      Every core pushes its whole block to every other core and
                  sums the arrivals locally (XOR static-slot addressing on 8
                  cores eliminates @pl.when branches and self-copies).
    hier-halves   On 8 cores (4 chips x 2 cores/chip), intra-chip reduce-scatter
                  of (rows, hidden/2) with twin `me ^ 1`, 4-chip all-reduce of
                  (rows, hidden/2) across `me ^ {2, 4, 6}`, then intra-chip
                  all-gather with `me ^ 1` (5 DMAs total, used at rows == 8).
    two-shot      Core j owns columns [j * own, (j + 1) * own). Every core
                  pushes each owner its columns; the owner sums them and pushes
                  the sum back to everyone (used for 8 < rows < 24).
    hier-2stage   On 8 cores (rows >= 24), 4-step hierarchical reduce-scatter +
                  all-gather: intra-chip RS (rows, hidden/2) with `me ^ 1` ->
                  4-chip RS (rows, hidden/8) with `me ^ {2, 4, 6}` -> 4-chip AG
                  -> intra-chip AG. Cuts inter-chip DMA count and inter-chip
                  bytes in half compared to flat two-shot.
    hier-3stage   On 32 cores (tpu7x 2x2x4, 16 chips), 6-step RS + AG over
                  three levels: intra-chip (`me ^ 1`) -> the 4 chips of one
                  host / z-plane (2x2 in x, y) -> the 4 z-planes. 14 DMAs per
                  core instead of hier-2stage's 32 at n=32, at the cost of two
                  more dependent rounds. Opt-in via ``FORM_32``.
"""

import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.distributed.small_collectives.common import (
    LANES,
    barrier,
    barrier_peers,
    call,
    push,
    split_rank,
    sum_slots,
    wait_bytes_of,
)

# One-shot up to this many bytes per core, two-shot above: one-shot transfers
# full buffers in a single round, whereas two-shot halves per-link volume across
# two rounds (crossing over near ~6 rows of H=4096 bf16 across 8 cores).
ONE_SHOT_MAX_BYTES = 32 * 1024
# Row threshold at and above which 8-core all-reduce switches from flat
# two-shot to 4-step topology-aware intra-chip/inter-chip hierarchical RS+AG.
HIER_2STAGE_MIN_ROWS = 24
# Barrier semaphore group. Every kernel compiled with the same id in one
# program shares it; the fused EP MoE kernels use 0.
COLLECTIVE_ID = 5
# Form used on 32 cores (tpu7x 2x2x4) above the one-shot size. Only reached
# when `small_all_reduce_op` arms 32 cores (TPU_SMALL_ALL_REDUCE_ALLOW_32=1);
# set from TPU_SMALL_ALL_REDUCE_FORM_32 there.
FORM_32 = "hier_2stage"
FORMS_32 = ("hier_2stage", "hier_3stage", "twoshot", "auto")
# FORM_32="auto": hier-3stage from this many rows up, hier-2stage below. On
# ergo-16c (2x2x4) silicon, hier-2stage won at rows 8..32 (23.1..32.1 us vs
# XLA 30.7..37.5) and hier-3stage at rows 64 (42.8 vs 49.5 us, XLA 52.4).
HIER_3STAGE_MIN_ROWS_32 = 48
# Chips per z-plane for hier-3stage: one tpu7x host is a 2x2x1 block of chips
# with consecutive device ids, so mesh index (ascending device id) gives
# chip = me >> 1, plane = chip >> 2.
PLANE_CHIPS = 4


def form_for(rows, hidden, itemsize):
    """The form for a block of rows x hidden elements of itemsize bytes."""
    return "oneshot" if rows * hidden * itemsize <= ONE_SHOT_MAX_BYTES else "twoshot"


def dispatch_form_for(rows, hidden, itemsize, num_cores=8):
    """Topology-aware form selector for `num_cores in (8, 16, 32)` (TPU v7x
    4c/8c/16c)."""
    if num_cores == 32 and hidden % (32 * LANES) == 0:
        # No one-shot on 32 cores: 31 full-block pushes measured 38 us at
        # rows 1-2 on 2x2x4 silicon, slower than XLA (28 us).
        if FORM_32 == "auto":
            return "hier_3stage" if rows >= HIER_3STAGE_MIN_ROWS_32 else "hier_2stage"
        return FORM_32
    if rows * hidden * itemsize <= ONE_SHOT_MAX_BYTES:
        return "oneshot_xor" if num_cores == 8 else "oneshot"
    if num_cores == 8:
        if rows == 8:
            return "hier_halves"
        if rows >= HIER_2STAGE_MIN_ROWS:
            return "hier_2stage"
    if num_cores == 16 and hidden % (16 * LANES) == 0:
        return "hier_2stage"
    return "twoshot"


form_for_8cores = dispatch_form_for


def reference(blocks):
    """The float32 sum over the cores' blocks [cores, rows, hidden], rounded
    once to the blocks' dtype."""
    return jnp.sum(blocks.astype(jnp.float32), axis=0).astype(blocks.dtype)


def _oneshot(x, n, axis, rank, collective_id):
    rows, hidden = x.shape
    dict_ids = rank is not None

    def kernel(*refs):
        me, (x_ref, o_ref, arrivals, send_sem, recv_sem) = split_rank(
            refs, dict_ids, axis
        )
        barrier(n, axis, dict_ids)
        for j in range(n):  # my block into slot `me` of every other core

            @pl.when(jnp.int32(j) != me)
            def _(j=j):
                push(x_ref, arrivals.at[me], send_sem, recv_sem, j, axis, dict_ids)

        arrivals[pl.ds(me, 1)] = x_ref[...][None]
        wait_bytes_of(arrivals.at[pl.ds(0, n - 1)], recv_sem)
        o_ref[...] = sum_slots(arrivals, n).astype(o_ref.dtype)
        wait_bytes_of(arrivals.at[pl.ds(0, n - 1)], send_sem)

    scratch = [
        pltpu.VMEM((n, rows, hidden), x.dtype),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_oneshot_r{rows}",
    )


def _oneshot_xor(x, n, axis, rank, collective_id):
    """1-stage flat all-reduce using XOR peer addressing (`me ^ k` for k in 1..n-1).
    Eliminates all @pl.when branches, dynamic VMEM slot offsets, and self-copies.
    """
    rows, hidden = x.shape
    dict_ids = rank is not None

    def kernel(*refs):
        me, (x_ref, o_ref, arrivals, send_sem, recv_sem) = split_rank(
            refs, dict_ids, axis
        )
        barrier(n, axis, dict_ids)
        for k in range(1, n):
            push(
                x_ref,
                arrivals.at[k - 1],
                send_sem,
                recv_sem,
                me ^ jnp.int32(k),
                axis,
                dict_ids,
            )
        acc = x_ref[...].astype(jnp.float32)
        wait_bytes_of(arrivals, recv_sem)
        for k in range(n - 1):
            acc = acc + arrivals[k].astype(jnp.float32)
        o_ref[...] = acc.astype(o_ref.dtype)
        wait_bytes_of(arrivals, send_sem)

    scratch = [
        pltpu.VMEM((n - 1, rows, hidden), x.dtype),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_oneshot_xor_r{rows}",
    )


def _hier_halves_col_zcopy(x, n, axis, rank, collective_id):
    """3-stage topology-aware column-half (rows, hidden // 2) all-reduce on 8 cores:
    Stage 1: Intra-chip RS of (rows, half) with `me ^ 1` directly from `x_ref`.
    Stage 2: Inter-chip 4-way all-reduce of (rows, half) across `me ^ {2, 4, 6}`.
    Stage 3: Intra-chip AG of (rows, half) with `me ^ 1` directly into `o_ref`.
    """
    rows, hidden = x.shape
    half = hidden // 2
    dict_ids = rank is not None

    def kernel(*refs):
        me, (
            x_ref,
            o_ref,
            s1_recv,
            s2_send,
            s2_recv,
            send1,
            recv1,
            send2,
            recv2,
            send3,
            recv3,
        ) = split_rank(refs, dict_ids, axis)
        barrier(n, axis, dict_ids)

        subcore = me & jnp.int32(1)
        partner = me ^ jnp.int32(1)

        @pl.when(subcore == 0)
        def _():
            push(
                x_ref.at[:, pl.ds(half, half)],
                s1_recv,
                send1,
                recv1,
                partner,
                axis,
                dict_ids,
            )

        @pl.when(subcore == 1)
        def _():
            push(
                x_ref.at[:, pl.ds(0, half)],
                s1_recv,
                send1,
                recv1,
                partner,
                axis,
                dict_ids,
            )

        wait_bytes_of(s1_recv, recv1)

        @pl.when(subcore == 0)
        def _():
            s2_send[...] = (
                x_ref[:, pl.ds(0, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _():
            s2_send[...] = (
                x_ref[:, pl.ds(half, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        for s in (1, 2, 3):
            push(
                s2_send,
                s2_recv.at[s - 1],
                send2,
                recv2,
                me ^ jnp.int32(2 * s),
                axis,
                dict_ids,
            )
        acc = s2_send[...].astype(jnp.float32)
        wait_bytes_of(s2_recv, recv2)
        for s in range(3):
            acc = acc + s2_recv[s].astype(jnp.float32)
        final_half = acc.astype(o_ref.dtype)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(0, half)] = final_half
            push(
                o_ref.at[:, pl.ds(0, half)],
                o_ref.at[:, pl.ds(0, half)],
                send3,
                recv3,
                partner,
                axis,
                dict_ids,
            )

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(half, half)] = final_half
            push(
                o_ref.at[:, pl.ds(half, half)],
                o_ref.at[:, pl.ds(half, half)],
                send3,
                recv3,
                partner,
                axis,
                dict_ids,
            )

        wait_bytes_of(s1_recv, recv3)
        wait_bytes_of(s1_recv, send1)
        wait_bytes_of(s2_recv, send2)
        wait_bytes_of(s1_recv, send3)

    scratch = [
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((3, rows, half), x.dtype),
        *[pltpu.SemaphoreType.DMA] * 6,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_hier_halves_r{rows}",
    )


def _twoshot(x, n, axis, rank, collective_id):
    rows, hidden = x.shape
    own = hidden // n
    dict_ids = rank is not None

    def kernel(*refs):
        me, refs = split_rank(refs, dict_ids, axis)
        x_ref, o_ref, mine, slices, gathered, send1, recv1, send2, recv2 = refs
        barrier(n, axis, dict_ids)
        for j in range(n):  # slot j: the columns core j owns
            mine[j] = x_ref[:, pl.ds(j * own, own)]
        # round 1: owner j's columns into slot `me` of its slices
        for j in range(n):

            @pl.when(jnp.int32(j) != me)
            def _(j=j):
                push(mine.at[j], slices.at[me], send1, recv1, j, axis, dict_ids)

        slices[pl.ds(me, 1)] = mine[pl.ds(me, 1)]
        wait_bytes_of(slices.at[pl.ds(0, n - 1)], recv1)
        gathered[pl.ds(me, 1)] = sum_slots(slices, n).astype(gathered.dtype)[None]
        # round 2: my summed columns into slot `me` of every other core
        for j in range(n):

            @pl.when(jnp.int32(j) != me)
            def _(j=j):
                push(gathered.at[me], gathered.at[me], send2, recv2, j, axis, dict_ids)

        wait_bytes_of(gathered.at[pl.ds(0, n - 1)], recv2)
        for j in range(n):
            o_ref[:, pl.ds(j * own, own)] = gathered[j]
        wait_bytes_of(slices.at[pl.ds(0, n - 1)], send1)
        wait_bytes_of(gathered.at[pl.ds(0, n - 1)], send2)

    scratch = [
        pltpu.VMEM((n, rows, own), x.dtype),
        pltpu.VMEM((n, rows, own), x.dtype),
        pltpu.VMEM((n, rows, own), x.dtype),
        *[pltpu.SemaphoreType.DMA] * 4,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_twoshot_r{rows}",
    )


def _hier_2stage_rs_ag(x, n, axis, rank, collective_id):
    """4-step hierarchical Reduce-Scatter + All-Gather on n in {8, 16} cores
    (n_chips = n // 2 chips x 2 cores/chip, verified (2k, 2k+1) intra-chip on v7x):
    Step 1 (Intra-chip RS): exchange (rows, hidden/2) with `me ^ 1` (0 off-chip hops).
    Step 2 (n_chips RS): split (rows, hidden/2) into n_chips x (rows, hidden/n),
      exchange (n_chips - 1) slices across chips -> sum (rows, hidden/n).
    Step 3 (n_chips AG): push (rows, hidden/n) to (n_chips - 1) peer chips -> assemble (rows, hidden/2).
    Step 4 (Intra-chip AG): push (rows, hidden/2) to `me ^ 1` -> write (rows, hidden).
    """
    if n < 4 or n % 2 != 0:
        raise ValueError(f"_hier_2stage_rs_ag requires even n >= 4, got {n}")
    n_chips = n // 2
    n_peers = n_chips - 1
    rows, hidden = x.shape
    half = hidden // 2
    own = hidden // n
    dict_ids = rank is not None

    def kernel(*refs):
        me, (
            x_ref,
            o_ref,
            s1_send,
            s1_recv,
            s1_sum,
            s2_mine,
            s2_slices,
            s3_gathered,
            s4_send,
            s4_recv,
            send1,
            recv1,
            send2,
            recv2,
            send3,
            recv3,
            send4,
            recv4,
        ) = split_rank(refs, dict_ids, axis)
        barrier(n, axis, dict_ids)

        subcore = me & jnp.int32(1)
        chip = me >> jnp.int32(1)
        partner = me ^ jnp.int32(1)

        # Step 1: Intra-chip RS of (rows, half)
        @pl.when(subcore == 0)
        def _():
            s1_send[...] = x_ref[:, pl.ds(half, half)]

        @pl.when(subcore == 1)
        def _():
            s1_send[...] = x_ref[:, pl.ds(0, half)]

        push(s1_send, s1_recv, send1, recv1, partner, axis, dict_ids)
        wait_bytes_of(s1_recv, recv1)

        @pl.when(subcore == 0)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(0, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(half, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        # Step 2: n_chips RS of (rows, own) across chips
        for c in range(n_chips):
            s2_mine[c] = s1_sum[:, pl.ds(c * own, own)]
        for c in range(n_chips):

            @pl.when(jnp.int32(c) != chip)
            def _(c=c):
                push(
                    s2_mine.at[c],
                    s2_slices.at[chip],
                    send2,
                    recv2,
                    (jnp.int32(c) << jnp.int32(1)) | subcore,
                    axis,
                    dict_ids,
                )

        s2_slices[pl.ds(chip, 1)] = s2_mine[pl.ds(chip, 1)]
        wait_bytes_of(s2_slices.at[pl.ds(0, n_peers)], recv2)
        s3_gathered[pl.ds(chip, 1)] = sum_slots(s2_slices, n_chips).astype(
            x_ref.dtype
        )[None]

        # Step 3: n_chips AG of (rows, own) across chips
        for c in range(n_chips):

            @pl.when(jnp.int32(c) != chip)
            def _(c=c):
                push(
                    s3_gathered.at[chip],
                    s3_gathered.at[chip],
                    send3,
                    recv3,
                    (jnp.int32(c) << jnp.int32(1)) | subcore,
                    axis,
                    dict_ids,
                )

        wait_bytes_of(s3_gathered.at[pl.ds(0, n_peers)], recv3)
        for c in range(n_chips):
            s4_send[:, pl.ds(c * own, own)] = s3_gathered[c]

        # Step 4: Intra-chip AG of (rows, half) with partner
        push(s4_send, s4_recv, send4, recv4, partner, axis, dict_ids)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(0, half)] = s4_send[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(half, half)] = s4_send[...]

        wait_bytes_of(s4_recv, recv4)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(half, half)] = s4_recv[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(0, half)] = s4_recv[...]

        wait_bytes_of(s1_send, send1)
        wait_bytes_of(s2_slices.at[pl.ds(0, n_peers)], send2)
        wait_bytes_of(s3_gathered.at[pl.ds(0, n_peers)], send3)
        wait_bytes_of(s4_send, send4)

    scratch = [
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((n_chips, rows, own), x.dtype),
        pltpu.VMEM((n_chips, rows, own), x.dtype),
        pltpu.VMEM((n_chips, rows, own), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        pltpu.VMEM((rows, half), x.dtype),
        *[pltpu.SemaphoreType.DMA] * 8,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_hier_2stage_n{n}_r{rows}",
    )


def _hier_3stage_rs_ag(x, n, axis, rank, collective_id, plane_chips=None):
    """6-step three-level Reduce-Scatter + All-Gather (tpu7x 2x2x4, n=32).

    Mesh index ``me`` (ascending device id) decomposes as
    ``me = ((plane * G + gp) << 1) | subcore`` with ``G = plane_chips`` chips
    per z-plane (one host), ``P = n // 2 // G`` planes:
      1. intra-chip RS of (rows, hidden/2) with ``me ^ 1``;
      2. RS over the G chips of the plane -> (rows, hidden/2/G);
      3. RS over the P planes            -> (rows, hidden/n), owned;
      4. AG over the P planes            -> (rows, hidden/2/G);
      5. AG over the G chips of the plane -> (rows, hidden/2);
      6. intra-chip AG with ``me ^ 1``   -> (rows, hidden).
    Every output column is summed by exactly one owner core in a fixed order
    and broadcast, so all cores hold bitwise-identical results and repeated
    calls are deterministic. Correctness does not depend on the physical
    placement; only the latency does.
    """
    G = int(plane_chips or PLANE_CHIPS)
    n_chips = n // 2
    if n % 2 or G < 2 or n_chips % G:
        raise ValueError(f"_hier_3stage_rs_ag requires n=2*G*P, got n={n}, G={G}")
    P = n_chips // G
    if P < 2 or G & (G - 1) or P & (P - 1):
        raise ValueError(f"_hier_3stage_rs_ag requires power-of-2 G, P >= 2: {G}, {P}")
    log2g = G.bit_length() - 1
    rows, hidden = x.shape
    half = hidden // 2
    q = half // G
    own = hidden // n
    assert own * P == q and q * G == half
    dict_ids = rank is not None

    def core_of(plane, gp, subcore):
        return (((plane << jnp.int32(log2g)) | gp) << jnp.int32(1)) | subcore

    def kernel(*refs):
        me, (
            x_ref,
            o_ref,
            s1_send,
            s1_recv,
            s1_sum,
            s2_mine,
            s2_slices,
            s3_mine,
            s3_slices,
            s4_gathered,
            s5_send,
            s5_gathered,
            s6_send,
            s6_recv,
            send1,
            recv1,
            send2,
            recv2,
            send3,
            recv3,
            send4,
            recv4,
            send5,
            recv5,
            send6,
            recv6,
        ) = split_rank(refs, dict_ids, axis)
        barrier(n, axis, dict_ids)

        subcore = me & jnp.int32(1)
        chip = me >> jnp.int32(1)
        partner = me ^ jnp.int32(1)
        plane = chip >> jnp.int32(log2g)
        gp = chip & jnp.int32(G - 1)

        # Step 1: intra-chip RS of (rows, half).
        @pl.when(subcore == 0)
        def _():
            s1_send[...] = x_ref[:, pl.ds(half, half)]

        @pl.when(subcore == 1)
        def _():
            s1_send[...] = x_ref[:, pl.ds(0, half)]

        push(s1_send, s1_recv, send1, recv1, partner, axis, dict_ids)
        wait_bytes_of(s1_recv, recv1)

        @pl.when(subcore == 0)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(0, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        @pl.when(subcore == 1)
        def _():
            s1_sum[...] = (
                x_ref[:, pl.ds(half, half)].astype(jnp.float32)
                + s1_recv[...].astype(jnp.float32)
            ).astype(x_ref.dtype)

        # Step 2: RS over the G chips of this plane -> (rows, q), slice gp.
        for c in range(G):
            s2_mine[c] = s1_sum[:, pl.ds(c * q, q)]
        for c in range(G):

            @pl.when(jnp.int32(c) != gp)
            def _(c=c):
                push(
                    s2_mine.at[c],
                    s2_slices.at[gp],
                    send2,
                    recv2,
                    core_of(plane, jnp.int32(c), subcore),
                    axis,
                    dict_ids,
                )

        s2_slices[pl.ds(gp, 1)] = s2_mine[pl.ds(gp, 1)]
        wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], recv2)
        s2_sum = sum_slots(s2_slices, G).astype(x_ref.dtype)

        # Step 3: RS over the P planes -> (rows, own), slice `plane`.
        for p in range(P):
            s3_mine[p] = s2_sum[:, p * own : (p + 1) * own]
        for p in range(P):

            @pl.when(jnp.int32(p) != plane)
            def _(p=p):
                push(
                    s3_mine.at[p],
                    s3_slices.at[plane],
                    send3,
                    recv3,
                    core_of(jnp.int32(p), gp, subcore),
                    axis,
                    dict_ids,
                )

        s3_slices[pl.ds(plane, 1)] = s3_mine[pl.ds(plane, 1)]
        wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], recv3)
        s4_gathered[pl.ds(plane, 1)] = sum_slots(s3_slices, P).astype(x_ref.dtype)[
            None
        ]

        # Step 4: AG over the P planes -> (rows, q).
        for p in range(P):

            @pl.when(jnp.int32(p) != plane)
            def _(p=p):
                push(
                    s4_gathered.at[plane],
                    s4_gathered.at[plane],
                    send4,
                    recv4,
                    core_of(jnp.int32(p), gp, subcore),
                    axis,
                    dict_ids,
                )

        wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], recv4)
        for p in range(P):
            s5_send[:, pl.ds(p * own, own)] = s4_gathered[p]

        # Step 5: AG over the G chips of this plane -> (rows, half).
        for c in range(G):

            @pl.when(jnp.int32(c) != gp)
            def _(c=c):
                push(
                    s5_send,
                    s5_gathered.at[gp],
                    send5,
                    recv5,
                    core_of(plane, jnp.int32(c), subcore),
                    axis,
                    dict_ids,
                )

        s5_gathered[pl.ds(gp, 1)] = s5_send[...][None]
        wait_bytes_of(s5_gathered.at[pl.ds(0, G - 1)], recv5)
        for c in range(G):
            s6_send[:, pl.ds(c * q, q)] = s5_gathered[c]

        # Step 6: intra-chip AG of (rows, half) with the partner core.
        push(s6_send, s6_recv, send6, recv6, partner, axis, dict_ids)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(0, half)] = s6_send[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(half, half)] = s6_send[...]

        wait_bytes_of(s6_recv, recv6)

        @pl.when(subcore == 0)
        def _():
            o_ref[:, pl.ds(half, half)] = s6_recv[...]

        @pl.when(subcore == 1)
        def _():
            o_ref[:, pl.ds(0, half)] = s6_recv[...]

        wait_bytes_of(s1_send, send1)
        wait_bytes_of(s2_slices.at[pl.ds(0, G - 1)], send2)
        wait_bytes_of(s3_slices.at[pl.ds(0, P - 1)], send3)
        wait_bytes_of(s4_gathered.at[pl.ds(0, P - 1)], send4)
        wait_bytes_of(s5_gathered.at[pl.ds(0, G - 1)], send5)
        wait_bytes_of(s6_send, send6)

    scratch = [
        pltpu.VMEM((rows, half), x.dtype),  # s1_send
        pltpu.VMEM((rows, half), x.dtype),  # s1_recv
        pltpu.VMEM((rows, half), x.dtype),  # s1_sum
        pltpu.VMEM((G, rows, q), x.dtype),  # s2_mine
        pltpu.VMEM((G, rows, q), x.dtype),  # s2_slices
        pltpu.VMEM((P, rows, own), x.dtype),  # s3_mine
        pltpu.VMEM((P, rows, own), x.dtype),  # s3_slices
        pltpu.VMEM((P, rows, own), x.dtype),  # s4_gathered
        pltpu.VMEM((rows, q), x.dtype),  # s5_send
        pltpu.VMEM((G, rows, q), x.dtype),  # s5_gathered
        pltpu.VMEM((rows, half), x.dtype),  # s6_send
        pltpu.VMEM((rows, half), x.dtype),  # s6_recv
        *[pltpu.SemaphoreType.DMA] * 12,
    ]
    return call(
        kernel,
        x,
        rows,
        rank,
        scratch,
        collective_id,
        f"small_all_reduce_hier_3stage_n{n}_g{G}_r{rows}",
    )


def small_all_reduce(
    x, *, num_cores, axis, rank=None, form=None, collective_id=COLLECTIVE_ID
):
    """The sum of ``x`` over the ``num_cores`` cores of mesh axis ``axis``,
    inside a shard_map over that axis.

    Args:
      x: [rows, hidden], this core's block; hidden a multiple of
        num_cores * LANES.
      rank: int32 [1], this core's index on the axis as data (the torch
        bridge), or None to read it from the axis.
      form: "oneshot", "oneshot_xor", "hier_halves", "twoshot",
        "hier_2stage" or "hier_3stage"; by default ``dispatch_form_for`` the
        block.
    """
    rows, hidden = x.shape
    if hidden % (num_cores * LANES):
        raise ValueError(
            f"hidden {hidden} is not a multiple of {num_cores} cores x {LANES} lanes"
        )
    form = form or dispatch_form_for(
        rows, hidden, jnp.dtype(x.dtype).itemsize, num_cores
    )
    build = {
        "oneshot": _oneshot,
        "oneshot_xor": _oneshot_xor,
        "hier_halves": _hier_halves_col_zcopy,
        "twoshot": _twoshot,
        "hier_2stage": _hier_2stage_rs_ag,
        "hier_3stage": _hier_3stage_rs_ag,
    }[form]
    return build(x, num_cores, axis, rank, collective_id)
