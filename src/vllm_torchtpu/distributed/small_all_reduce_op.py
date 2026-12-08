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
"""Opt-in PyTorch custom op wrapper for low-latency 8-core Pallas ICI all-reduce.

Enabled via ``TPU_SMALL_ALL_REDUCE=1`` (default OFF) and configured with
``TPU_SMALL_ALL_REDUCE_MAX_ROWS`` (default 128). Beats XLA all-reduce on 8-core
single-host TPU v7x (``4c TP=8``) by ~10-15 us/op (~1.3-1.9 ms per verify cycle
across 129 all-reduces).
"""

import contextlib
import os

import jax
import torch
from jax.sharding import PartitionSpec

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    get_ep_group,
)
from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
from vllm_torchtpu.distributed.small_collectives import all_reduce
from vllm_torchtpu.distributed.small_collectives.common import LANES
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_AR_OP = None
_RANK = None
_CORES = 0
_MESH_RANKS: tuple[int, ...] = ()
MAX_ROWS = 128
MIN_ROWS = 0
_FORCE_SMALL_AR = False
_ALLOW_OUTSIDE_WARMUP = False
_OVERRIDE_MAX_ROWS: int | None = None


def is_enabled() -> bool:
    return os.environ.get("TPU_SMALL_ALL_REDUCE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _configured_max_rows() -> int:
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_MAX_ROWS", "128").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 128


def _configured_min_rows() -> int:
    """Blocks with fewer rows keep XLA (default 0: none). E.g. 10 on 32 cores
    keeps the 9-row attention ARs, where in-graph XLA already ties, on XLA."""
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_MIN_ROWS", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def allow_32_cores() -> bool:
    """Opt-in (default OFF) arming on 32 cores (tpu7x 2x2x4, 16 chips)."""
    return os.environ.get("TPU_SMALL_ALL_REDUCE_ALLOW_32", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _configured_form_32() -> str:
    raw = os.environ.get("TPU_SMALL_ALL_REDUCE_FORM_32", "").strip().lower()
    if not raw:
        return all_reduce.FORM_32
    if raw not in all_reduce.FORMS_32:
        raise ValueError(
            f"TPU_SMALL_ALL_REDUCE_FORM_32={raw!r} must be one of "
            f"{all_reduce.FORMS_32}"
        )
    return raw


def _log_chip_pairs(mesh) -> None:
    """Best-effort check that mesh indices (2k, 2k+1) share a chip, which the
    hierarchical forms assume for speed (never for correctness)."""
    try:
        devs = list(mesh.devices.flat)
        coords = [tuple(getattr(d, "coords")) for d in devs]
    except Exception:  # abstract devices may not expose coords
        logger.info("Small all-reduce: mesh devices expose no coords; skipped.")
        return
    split = [k for k in range(0, len(coords) - 1, 2) if coords[k] != coords[k + 1]]
    if split:
        logger.warning(
            "Small all-reduce: mesh index pairs %s are not on one chip; the "
            "intra-chip stages will cross ICI (still correct, slower).",
            split,
        )


@contextlib.contextmanager
def force_small_all_reduce(enabled: bool = True):
    global _FORCE_SMALL_AR
    prev = _FORCE_SMALL_AR
    _FORCE_SMALL_AR = bool(enabled)
    try:
        yield
    finally:
        _FORCE_SMALL_AR = prev


@contextlib.contextmanager
def allow_small_all_reduce(max_rows: int | None = None):
    """Allow ``all_reduce_or`` to fire inside compiled graphs outside
    ``shape_variants`` warmup (e.g., DSpark draft forward & sharded ``fc``),
    while still respecting ``MIN_ROWS`` and ``min(MAX_ROWS, max_rows)``."""
    global _ALLOW_OUTSIDE_WARMUP, _OVERRIDE_MAX_ROWS
    prev_allow = _ALLOW_OUTSIDE_WARMUP
    prev_cap = _OVERRIDE_MAX_ROWS
    _ALLOW_OUTSIDE_WARMUP = True
    _OVERRIDE_MAX_ROWS = max_rows
    try:
        yield
    finally:
        _ALLOW_OUTSIDE_WARMUP = prev_allow
        _OVERRIDE_MAX_ROWS = prev_cap


def reset() -> None:
    """Drop cached op/rank state when a communicator is torn down."""
    global _AR_OP, _RANK, _CORES, _MESH_RANKS
    _AR_OP = None
    _RANK = None
    _CORES = 0
    _MESH_RANKS = ()


def _build_all_reduce(mesh):
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)

    def body(block, rank):
        if block.shape[0] > MAX_ROWS:
            return jax.lax.psum(block, axis_name=EP_AXIS_NAME)
        return all_reduce.small_all_reduce(
            block, num_cores=n, axis=EP_AXIS_NAME, rank=rank
        )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    def fake(x, rank):
        return torch.empty_like(x)

    return sharded_jax_op(
        "pallas::small_all_reduce",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=fake,
    )


def prebuild() -> bool:
    """Build the Pallas small all-reduce op outside traced regions.

    No-op unless ``TPU_SMALL_ALL_REDUCE=1``. Only arms when the EP mesh equals
    the TP group and has ``num_cores in (8, 16)`` (tpu7x 4c/8c), or 32 cores
    (tpu7x 2x2x4) with ``TPU_SMALL_ALL_REDUCE_ALLOW_32=1`` (form chosen by
    ``TPU_SMALL_ALL_REDUCE_FORM_32``, default hier_2stage), so other
    topologies safely keep XLA all-reduce.
    """
    global _AR_OP, _RANK, _CORES, _MESH_RANKS, MAX_ROWS, MIN_ROWS
    if not is_enabled():
        return False
    if _AR_OP is not None:
        return True
    MAX_ROWS = _configured_max_rows()
    MIN_ROWS = _configured_min_rows()
    mesh = build_ep_mesh()
    if mesh is None:
        logger.warning("TPU_SMALL_ALL_REDUCE=1 skipped: no EP mesh available.")
        return False
    from vllm.distributed.parallel_state import get_tp_group

    cores = mesh.shape[EP_AXIS_NAME]
    ep_ranks = tuple(int(r) for r in get_ep_group().ranks)
    tp_ranks = tuple(int(r) for r in get_tp_group().ranks)
    if tp_ranks != ep_ranks:
        logger.info(
            "TPU_SMALL_ALL_REDUCE=1 skipped: TP group (%d) != EP mesh (%d).",
            len(tp_ranks),
            len(ep_ranks),
        )
        return False
    if cores == 32 and allow_32_cores():
        all_reduce.FORM_32 = _configured_form_32()
        _log_chip_pairs(mesh)
    elif cores not in (8, 16):
        logger.info(
            "TPU_SMALL_ALL_REDUCE=1 skipped: optimized for 8c/16c TPU v7x "
            "(got %d cores; 32 needs TPU_SMALL_ALL_REDUCE_ALLOW_32=1).",
            cores,
        )
        return False

    _CORES = cores
    _MESH_RANKS = ep_ranks
    _RANK = torch.tensor([ep_mesh_index()], dtype=torch.int32, device="tpu")
    _AR_OP = _build_all_reduce(mesh)
    logger.info(
        "Small collectives armed | cores=%d | rows=[%d, %d] | one_shot_max_bytes=%d"
        " | form_32=%s",
        _CORES,
        MIN_ROWS,
        MAX_ROWS,
        all_reduce.ONE_SHOT_MAX_BYTES,
        all_reduce.FORM_32 if cores == 32 else "-",
    )
    return True


def _in_warmup() -> bool:
    return shape_variants.aot_cache_tag() is not None


def _fits(
    x: torch.Tensor, width_multiple: int, *, allow_forced: bool = False
) -> bool:
    return (
        torch.compiler.is_compiling()
        and (
            _in_warmup()
            or _ALLOW_OUTSIDE_WARMUP
            or (allow_forced and _FORCE_SMALL_AR)
        )
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] % width_multiple == 0
    )


def retain(out: torch.Tensor) -> torch.Tensor:
    """Keep the rank buffer lifted across shape-variant traces."""
    if _RANK is None or not _in_warmup():
        return out
    value = _RANK[0].to(out.dtype)
    return out + (value - value)


def all_reduce_or(x: torch.Tensor, ranks, fallback) -> torch.Tensor:
    """Run Pallas small_all_reduce when eligible, else ``fallback(x)``."""
    if _AR_OP is None or tuple(ranks) != _MESH_RANKS:
        return fallback(x)
    if not _fits(x, _CORES * LANES, allow_forced=True):
        return fallback(x)
    eff_max = (
        min(MAX_ROWS, _OVERRIDE_MAX_ROWS)
        if _OVERRIDE_MAX_ROWS is not None
        else MAX_ROWS
    )
    if _FORCE_SMALL_AR or MIN_ROWS <= x.shape[0] <= eff_max:
        return _AR_OP(x, _RANK)
    return retain(fallback(x))
