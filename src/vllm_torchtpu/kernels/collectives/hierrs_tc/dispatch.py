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
"""Picks the hierrs_tc kernel for a reduce-scatter in EP-rank order."""

import jax
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_ag_stream_16 import (
    all_gather_stream_16_local,
    supports_ag_stream_16,
)
from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
    reduce_scatter_stream_local,
    supports_stream,
)
from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
    reduce_scatter_stream_16_local,
    supports_stream_16,
)
from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
    hierarchical_reduce_scatter_local,
)

# Input bytes per device from which the row-streaming kernel serves a call.
# Wall-clock per call on tpu7x 2x2x1, row-streaming over micro-batched, at
# every shape both take (hidden 2048 to 6144): 1.04 to 1.11 up to 20 MiB, so
# the micro-batched kernel serves those; 0.97 to 1.035 from 24 MiB, a tie.
# There the row-streaming kernel wins on memory: it streams through VMEM,
# where the micro-batched one needs HBM work buffers of 1.5x the input.
STREAM_MIN_BYTES = 24 << 20
# Below this many input bytes per device the FP8 quantize pass costs more than
# the halved wire bytes save on tpu7x-8, so the call keeps the BF16 wire.
FP8_MIN_BYTES = 16 << 20


def uses_stream(rows: int, hidden: int, itemsize: int) -> bool:
    """Whether `rows` x `hidden` per device goes to the row-streaming kernel."""
    return rows * hidden * itemsize >= STREAM_MIN_BYTES and supports_stream(
        rows, hidden, itemsize
    )


def make_reduce_scatter_fn(
    mesh,
    order: tuple[int, ...],
    *,
    axis_name: str,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    pad_hidden: bool = False,
    fp8_comm: bool = False,
    fp8_static_scale: float | None = None,
    stream_16: bool = True,
    block_rows_16: int | None = None,
    col_widths_16: tuple[int, int, int] | None = None,
):
    """Reduce-scatter in which mesh index i gets the block of rank `order[i]`.

    Both kernels read the blocks in that order themselves, so the input is
    never copied to reorder it. With `fp8_comm`, calls of at least
    FP8_MIN_BYTES per device send FP8 between chips, scaled by
    `fp8_static_scale`.
    """
    if fp8_static_scale is not None and fp8_static_scale <= 0:
        raise ValueError(f"fp8_static_scale must be > 0, got {fp8_static_scale}")
    if fp8_comm and fp8_static_scale is None:
        raise ValueError(
            "fp8_comm needs fp8_static_scale: the row-streaming kernel has no "
            "dynamic FP8 scale."
        )
    num_devices = len(order)

    def local(part: jax.Array) -> jax.Array:
        rows, hidden = part.shape
        fp8 = fp8_comm and part.nbytes >= FP8_MIN_BYTES
        if (
            num_devices == 8
            and mesh_to_phys_chip is None
            and uses_stream(rows, hidden, part.dtype.itemsize)
        ):
            if not fp8:
                return reduce_scatter_stream_local(
                    part, axis_name=axis_name, order=order
                )
            assert fp8_static_scale is not None
            return reduce_scatter_stream_local(
                part,
                axis_name=axis_name,
                order=order,
                fp8_comm=True,
                fp8_static_scale=fp8_static_scale,
            )
        if (
            num_devices == 16
            and stream_16
            and supports_stream_16(
                rows,
                hidden,
                part.dtype.itemsize,
                block_rows=block_rows_16,
                fp8_comm=fp8,
                col_widths=col_widths_16,
            )
        ):
            kwargs = dict(
                axis_name=axis_name,
                order=order,
                mesh_to_phys_chip=mesh_to_phys_chip,
                block_rows=block_rows_16,
                col_widths=col_widths_16,
            )
            if not fp8:
                return reduce_scatter_stream_16_local(part, **kwargs)
            assert fp8_static_scale is not None
            return reduce_scatter_stream_16_local(
                part,
                fp8_comm=True,
                fp8_static_scale=fp8_static_scale,
                **kwargs,
            )
        return hierarchical_reduce_scatter_local(
            part,
            num_devices=num_devices,
            axis_name=axis_name,
            order=order,
            mesh_to_phys_chip=mesh_to_phys_chip,
            pad_hidden=pad_hidden,
            fp8_comm=fp8,
            fp8_static_scale=fp8_static_scale if fp8 else None,
        )

    def reduce_scatter(x: jax.Array) -> jax.Array:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=P(axis_name, None),
            out_specs=P(axis_name, None),
            check_vma=False,
        )(x)

    return reduce_scatter


def make_all_gather_16_fn(
    mesh,
    *,
    axis_name: str,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    col_widths: tuple[int, int, int] | None = None,
):
    """0-ULP bit-exact 16-device 3D VMEM-streaming All-Gather on `mesh`.

    Input shard per device: `(chunk_rows, hidden)` (e.g. `bf16` or `u8`/`fp8`).
    Output (replicated): `(16 * chunk_rows, hidden)`, bit-identical to
    `jax.lax.all_gather(x, axis_name, tiled=True)` when `order is None`.
    Falls back cleanly to `jax.lax.all_gather` if the shape is not supported.
    """

    def local(part: jax.Array) -> jax.Array:
        chunk_rows, hidden = part.shape
        if supports_ag_stream_16(
            chunk_rows,
            hidden,
            part.dtype.itemsize,
            block_rows=block_rows,
            col_widths=col_widths,
        ):
            return all_gather_stream_16_local(
                part,
                axis_name=axis_name,
                order=order,
                mesh_to_phys_chip=mesh_to_phys_chip,
                block_rows=block_rows,
                col_widths=col_widths,
            )
        out = jax.lax.all_gather(part, axis_name, tiled=True)
        if order is not None and tuple(order) != tuple(range(16)):
            inv = [0] * 16
            for src_m, dst_b in enumerate(order):
                inv[dst_b] = src_m
            chunks = out.reshape(16, chunk_rows, hidden)
            out = chunks[jax.numpy.asarray(inv)].reshape(16 * chunk_rows, hidden)
        return out

    def all_gather(x: jax.Array) -> jax.Array:
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=P(axis_name, None),
            out_specs=P(None, None),
            check_vma=False,
        )(x)

    return all_gather
