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
"""Device and chunk indexing; devices 2k and 2k+1 are the cores of chip k."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.collectives.hierrs_tc.config import Config


def _lookup_int(table: tuple[int, ...], idx: jax.Array | int) -> jax.Array | int:
    if isinstance(idx, int):
        return table[idx]
    val = jnp.int32(table[0])
    for i, entry in enumerate(table[1:], start=1):
        val = jnp.where(idx == i, jnp.int32(entry), val)
    return val


def normalize_mesh_to_phys_chip(
    mesh_to_phys_chip: tuple[int, ...] | None, num_chips: int
) -> tuple[int, ...] | None:
    """Validate optional mesh-chip -> physical-chip permutation (None = identity)."""
    if mesh_to_phys_chip is None:
        return None
    perm = tuple(int(c) for c in mesh_to_phys_chip)
    if len(perm) != num_chips or sorted(perm) != list(range(num_chips)):
        raise ValueError(
            f"mesh_to_phys_chip must be a permutation of 0..{num_chips - 1}; got {perm}"
        )
    if perm == tuple(range(num_chips)):
        return None
    return perm


class Topology:
    def __init__(
        self,
        axis_name: str,
        mesh_to_phys_chip: tuple[int, ...] | None = None,
    ):
        self.mesh_id = jax.lax.axis_index(axis_name)
        self.cur_chiplet_bit = self.mesh_id % 2
        self.partner_mesh_id = jax.lax.select(
            self.cur_chiplet_bit == 0, self.mesh_id + 1, self.mesh_id - 1
        )
        if mesh_to_phys_chip is None:
            self._mesh_to_phys_chip: tuple[int, ...] | None = None
            self._phys_to_mesh_chip: tuple[int, ...] | None = None
            self.cur_chip_id = self.mesh_id // 2
            self.cur_id = self.mesh_id
            self.partner_id = self.partner_mesh_id
        else:
            perm = tuple(int(c) for c in mesh_to_phys_chip)
            inv = [0] * len(perm)
            for mesh_chip, phys_chip in enumerate(perm):
                inv[phys_chip] = mesh_chip
            self._mesh_to_phys_chip = perm
            self._phys_to_mesh_chip = tuple(inv)
            self.cur_chip_id = _lookup_int(self._mesh_to_phys_chip, self.mesh_id // 2)
            self.cur_id = self.cur_chip_id * 2 + self.cur_chiplet_bit
            self.partner_id = self.cur_chip_id * 2 + (1 - self.cur_chiplet_bit)

    def get_device_id(self, chip_id, chiplet_bit):
        """Physical-chip coordinate `(chip_id, chiplet_bit)` -> logical chunk device id."""
        return chip_id * 2 + chiplet_bit

    def get_mesh_device_id(self, chip_id, chiplet_bit):
        """Physical-chip coordinate `(chip_id, chiplet_bit)` -> JAX mesh index."""
        if self._phys_to_mesh_chip is None:
            return chip_id * 2 + chiplet_bit
        return _lookup_int(self._phys_to_mesh_chip, chip_id) * 2 + chiplet_bit

    def get_neighbor_chip_id(self, dim):
        return self.cur_chip_id ^ (1 << dim)

    def get_neighbor_device_id(self, dim):
        return self.get_device_id(self.get_neighbor_chip_id(dim), self.cur_chiplet_bit)

    def get_neighbor_mesh_device_id(self, dim):
        return self.get_mesh_device_id(
            self.get_neighbor_chip_id(dim), self.cur_chiplet_bit
        )


class ChunkLocator:
    def __init__(
        self, config: Config, topo: Topology, order: tuple[int, ...] | None = None
    ):
        self.config = config
        self.topo = topo
        # Input row block order[c] holds chunk c; None is the identity.
        identity = tuple(range(config.num_devices))
        self.order = None if order is None or tuple(order) == identity else order

    def input_chunk(self, chunk_idx):
        """The input row block that holds `chunk_idx`.

        Only the input is permuted: every working buffer is indexed by chunk.
        """
        if self.order is None:
            return chunk_idx
        if isinstance(chunk_idx, int):
            return self.order[chunk_idx]
        block = jnp.int32(self.order[0])
        for c, b in enumerate(self.order[1:], start=1):
            block = jnp.where(chunk_idx == c, jnp.int32(b), block)
        return block

    def get_slice(self, chunk_idx, start, size):
        return (
            pl.ds(chunk_idx * self.config.seq_chunk_size, self.config.seq_chunk_size),
            pl.ds(start, size),
        )

    def pack(self, chunk_idx):
        # Working buffers only ever hold this device's chunk parity, so they
        # are allocated at half the rows. Not for the input operand.
        return chunk_idx // 2

    def get_packed_slice(self, chunk_idx, start, size):
        return self.get_slice(self.pack(chunk_idx), start, size)

    def get_phase1_chunk_idx(self, device_id, chip_idx):
        chiplet_bit = device_id % 2
        return chip_idx * 2 + chiplet_bit

    def get_phase1_chunk_idxes(self, device_id):
        chiplet_bit = device_id % 2
        return [chip_idx * 2 + chiplet_bit for chip_idx in range(self.config.num_chips)]

    def get_phase2_chunk_idx(self, device_id, step_idx, chunk_group_idx, hcube_dim_idx):
        dim = (hcube_dim_idx + step_idx) % self.config.num_hcube_dims
        chip_id = device_id // 2
        my_dim_bit = (chip_id >> dim) & 1

        prev_dims = [
            (hcube_dim_idx + j) % self.config.num_hcube_dims for j in range(step_idx)
        ]
        future_dims = [
            (hcube_dim_idx + j) % self.config.num_hcube_dims
            for j in range(step_idx + 1, self.config.num_hcube_dims)
        ]

        my_base_chunk_idx = self.get_hcube_chunk_idx(
            device_id, chunk_group_idx, future_dims, prev_dims, dim, my_dim_bit
        )
        chiplet_bit = device_id % 2
        return my_base_chunk_idx * 2 + chiplet_bit

    def get_hcube_chunk_idx(
        self,
        device_id,
        chunk_group_idx,
        future_dims,
        prev_dims,
        target_dim,
        dim_val,
    ):
        # Reduced dims take this chip's bits, pending dims take
        # chunk_group_idx's bits, and target_dim takes dim_val.
        chip_id = device_id // 2
        base = 0
        for d in prev_dims:
            bit = (chip_id >> d) & 1
            base |= bit << d
        for bit_pos, d in enumerate(future_dims):
            bit = (chunk_group_idx >> bit_pos) & 1
            base |= bit << d
        base |= dim_val << target_dim
        return base

    def make_phase1_index_fn(self, mb_idx):
        def phase1_index_fn(chip_idx):
            c_me = self.get_phase1_chunk_idx(self.topo.cur_id, chip_idx)
            return (self.input_chunk(c_me), mb_idx)

        return phase1_index_fn

    def make_phase1_packed_index_fn(self, mb_idx):
        def phase1_packed_index_fn(chip_idx):
            return (chip_idx, mb_idx)

        return phase1_packed_index_fn

    def make_phase1_in_index_fn_with_recv_sem(self, mb_idx):
        def phase1_in_index_fn_with_recv_sem(grid_indices, ref):
            (chip_idx,) = grid_indices
            return (
                self.get_slice(
                    chip_idx, mb_idx * self.config.mb_size, self.config.mb_size
                ),
                self.config.mb_size,
            )

        return phase1_in_index_fn_with_recv_sem

    def make_phase2_in_index_fn_with_recv_sem(self, step_idx, mb_idx):
        def phase2_in_index_fn_with_recv_sem(grid_indices, ref):
            chunk_group_idx, hcube_dim_idx = grid_indices
            my_chunk_idx = self.get_phase2_chunk_idx(
                self.topo.cur_id, step_idx, chunk_group_idx, hcube_dim_idx
            )
            chunk_slice = self.get_packed_slice(
                my_chunk_idx,
                mb_idx * self.config.mb_size
                + hcube_dim_idx * self.config.hc_chunk_size,
                self.config.hc_chunk_size,
            )
            return chunk_slice, self.config.hc_chunk_size

        return phase2_in_index_fn_with_recv_sem

    def make_phase2_index_fn(self, step_idx, mb_idx):
        def phase2_index_fn(chunk_group_idx, hcube_dim_idx):
            my_chunk_idx = self.get_phase2_chunk_idx(
                self.topo.cur_id, step_idx, chunk_group_idx, hcube_dim_idx
            )
            mb_start_idx = mb_idx * self.config.num_hcube_dims + hcube_dim_idx
            return (self.pack(my_chunk_idx), mb_start_idx)

        return phase2_index_fn

    def landing_row_flip_mask(self, step_idx: int, hcube_dim_idx):
        """XOR mask applied to packed row indices on phase-2 `step_idx` so
        every step's landing rows are pairwise disjoint across all steps
        `0..num_hcube_dims-1` with zero extra buffer memory.

        Step 0 uses mask 0 (rows with bit `hcube_dim_idx` == chip bit, 2^(D-1)
        rows). Step `s > 0` flips the `s` already-reduced dims
        `(hcube_dim_idx + j) % D` for `j < s`, landing in `2^(D-1-s)` rows
        unused by any earlier or later step (`sum_{s=0}^{D-1} 2^(D-1-s) = 2^D - 1`).
        For D=2 and s=1, this reduces to `1 << hcube_dim_idx`.
        """
        if step_idx == 0:
            return 0
        d = self.config.num_hcube_dims
        if isinstance(hcube_dim_idx, int):
            mask = 0
            for j in range(step_idx):
                mask |= 1 << ((hcube_dim_idx + j) % d)
            return mask
        # Traced `hcube_dim_idx` inside emit_pipeline index_map: compute via
        # JAX bitwise arithmetic without Python control flow on tracers.
        mask = jnp.int32(0)
        for j in range(step_idx):
            dim = (hcube_dim_idx + j) % d
            mask = mask | (jnp.int32(1) << dim)
        return mask

    def phase2_landing_row(self, packed_row, step_idx: int, hcube_dim_idx):
        if step_idx == 0:
            return packed_row
        mask = self.landing_row_flip_mask(step_idx, hcube_dim_idx)
        return packed_row ^ mask

    def last_step_landing_row(self, chip_id, hcube_dim_idx):
        """Packed row chunk that column slice `hcube_dim_idx` of the last
        hypercube step lands in, on chip `chip_id`."""
        return self.phase2_landing_row(
            chip_id, self.config.num_hcube_dims - 1, hcube_dim_idx
        )

    def make_phase2_landing_index_fn(self, step_idx: int, mb_idx: int):
        def phase2_landing_index_fn(chunk_group_idx, hcube_dim_idx):
            my_chunk_idx = self.get_phase2_chunk_idx(
                self.topo.cur_id, step_idx, chunk_group_idx, hcube_dim_idx
            )
            row = self.phase2_landing_row(
                self.pack(my_chunk_idx), step_idx, hcube_dim_idx
            )
            mb_start_idx = mb_idx * self.config.num_hcube_dims + hcube_dim_idx
            return (row, mb_start_idx)

        return phase2_landing_index_fn

    def make_phase2_landing_in_index_fn_with_recv_sem(
        self, step_idx: int, mb_idx: int
    ):
        def phase2_landing_in_index_fn_with_recv_sem(grid_indices, ref):
            chunk_group_idx, hcube_dim_idx = grid_indices
            my_chunk_idx = self.get_phase2_chunk_idx(
                self.topo.cur_id, step_idx, chunk_group_idx, hcube_dim_idx
            )
            row = self.phase2_landing_row(
                self.pack(my_chunk_idx), step_idx, hcube_dim_idx
            )
            chunk_slice = self.get_slice(
                row,
                mb_idx * self.config.mb_size
                + hcube_dim_idx * self.config.hc_chunk_size,
                self.config.hc_chunk_size,
            )
            return chunk_slice, self.config.hc_chunk_size

        return phase2_landing_in_index_fn_with_recv_sem

    def make_phase2_last_step_index_fn(self, mb_idx):
        return self.make_phase2_landing_index_fn(
            self.config.num_hcube_dims - 1, mb_idx
        )

    def make_phase2_last_step_in_index_fn_with_recv_sem(self, mb_idx):
        return self.make_phase2_landing_in_index_fn_with_recv_sem(
            self.config.num_hcube_dims - 1, mb_idx
        )

    def make_phase2_out_index_fn(self, step_idx, mb_idx):
        def phase2_out_index_fn(chunk_group_idx, hcube_dim_idx):
            mb_start_idx = mb_idx * self.config.num_hcube_dims + hcube_dim_idx
            return (0, mb_start_idx)

        return phase2_out_index_fn
