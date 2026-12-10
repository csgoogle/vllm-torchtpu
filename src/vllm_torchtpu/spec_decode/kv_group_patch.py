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
"""Opt-in hybrid KV-cache group-size override for coprime draft layer counts.

Upstream ``vllm.v1.core.kv_cache_planning._get_kv_cache_groups_uniform_page_size``
sets ``group_size = min(len(b) for b in layer_buckets)``. When a speculative
drafter adds a coprime layer count to a hybrid target (e.g. Amazon Ergo +
Ergo-dspark: 48 SWA-512 + 16 Full-NoPE + 5 Draft SWA-32768), ``group_size = 5``
rounds 16 full-attention layers up to 20 (+4 wasted full-attention padding
layers = 25.0%!) and 48 SWA-512 layers up to 50 (+2 = 4.17%), wasting ~18.5%
KV capacity at 32K, ~21.3% at 64K, and ~23.0% at 128K context.

Controlled by ``TPU_HYBRID_KV_GROUP_SIZE``:
  - ``0`` / unset (default): upstream behavior unchanged.
  - ``auto``: picks the largest ``g in [1..min_count]`` whose window-weighted
    padded layer cost is within 2% of exact zero padding (e.g. ``g=2`` for
    Ergo+DSpark -> +21.2% KV @ 128K with 35 groups instead of 69).
  - positive integer (e.g. ``16``, ``8``, ``4``, ``2``, ``1``): clamps to
    ``max(bucket_counts)`` and splits each pure-attention bucket into groups
    of at most ``g`` layers (e.g. on Ergo+DSpark [48, 16, 5]: ``g=4`` -> 18
    groups, 72 padded slots; ``g=8`` -> **9 groups**, **72 padded slots — 0%
    extra HBM KV cost vs g=4, half the KV groups!**; ``g=16`` -> 5 groups, 80
    padded slots).

Skipped automatically if any bucket contains non-attention (e.g. Mamba) specs
so ``kv_cache_manager.py``'s Mamba heuristic is never diverged from.
"""

from __future__ import annotations

from collections import defaultdict
from functools import wraps
import math
import os
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_FULL_ATTN_WEIGHT = 131072
_AUTO_MAX_WASTE_FRAC = 0.02


def parse_hybrid_kv_group_size() -> int | str | None:
    """Return ``None`` (disabled), ``"auto"``, or positive ``int``."""
    raw = os.environ.get("TPU_HYBRID_KV_GROUP_SIZE", "0").strip().lower()
    if raw in ("", "0", "off", "false", "no", "none"):
        return None
    if raw == "auto":
        return "auto"
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"TPU_HYBRID_KV_GROUP_SIZE={raw!r}: expected 0, 'auto', or a positive integer."
        ) from exc
    if val < 1:
        raise ValueError(
            f"TPU_HYBRID_KV_GROUP_SIZE={val}: expected 0, 'auto', or a positive integer."
        )
    return val


def parse_hybrid_kv_draft_group_size() -> int | None:
    """Return ``None`` (disabled) or positive ``int`` for small/draft buckets.

    Controlled by ``TPU_HYBRID_KV_DRAFT_GROUP_SIZE`` (default ``0``, disabled).
    When enabled alongside ``TPU_HYBRID_KV_GROUP_SIZE``, any pure-attention
    bucket strictly smaller than the resolved ``group_size`` (or the unique
    smallest bucket when ``min(counts) < max(counts)``) is split into groups of
    at most this size instead of being bundled into a single multi-layer group.

    Under pipeline parallelism (e.g. Ergo ``PP=16`` + 5-layer DSpark on the
    last PP stage), bundling all 5 draft layers into 1 group forces the last
    stage to allocate 5 physical KV storages per block (``5x`` HBM/block) vs 1
    on all other stages. Setting ``TPU_HYBRID_KV_DRAFT_GROUP_SIZE=1`` on both P
    and D keeps each draft layer in its own 1-layer group so every PP stage
    uses 1 storage per block (``~5x`` more KV blocks on P).
    """
    raw = os.environ.get("TPU_HYBRID_KV_DRAFT_GROUP_SIZE", "0").strip().lower()
    if raw in ("", "0", "off", "false", "no", "none"):
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"TPU_HYBRID_KV_DRAFT_GROUP_SIZE={raw!r}: expected 0 or a positive integer."
        ) from exc
    if val < 1:
        raise ValueError(
            f"TPU_HYBRID_KV_DRAFT_GROUP_SIZE={val}: expected 0 or a positive integer."
        )
    return val


def _bucket_token_weight(spec: Any) -> int:
    sw = getattr(spec, "sliding_window", None)
    if sw is not None and int(sw) > 0:
        return int(sw)
    chunk = getattr(spec, "attention_chunk_size", None)
    if chunk is not None and int(chunk) > 0:
        return int(chunk)
    return _FULL_ATTN_WEIGHT


def _is_pure_attention_spec(spec: Any) -> bool:
    cls_name = type(spec).__name__
    if "Mamba" in cls_name or "Encoder" in cls_name or "Sink" in cls_name:
        return False
    return hasattr(spec, "num_kv_heads") and hasattr(spec, "head_size")


def choose_optimal_group_size(
    bucket_counts: list[int],
    bucket_weights: list[int],
    mode: int | str,
    max_waste_frac: float = _AUTO_MAX_WASTE_FRAC,
) -> int:
    """Pick group size ``g in [1..max(bucket_counts)]`` for uniform-page HMA."""
    min_count = min(bucket_counts)
    max_count = max(bucket_counts)
    if isinstance(mode, int):
        return max(1, min(mode, max_count))

    exact_cost = sum(c * w for c, w in zip(bucket_counts, bucket_weights))
    if exact_cost <= 0:
        return min_count

    # Prefer the largest group size (fewest scheduler KV groups) within budget.
    best_g = 1
    best_cost = float("inf")
    for g in range(min_count, 0, -1):
        padded_cost = sum(
            ((c + g - 1) // g) * g * w
            for c, w in zip(bucket_counts, bucket_weights)
        )
        waste = (padded_cost - exact_cost) / exact_cost
        if waste <= max_waste_frac:
            return g
        if padded_cost < best_cost:
            best_cost = padded_cost
            best_g = g
    return best_g


def patch_vllm_hybrid_kv_group_size() -> None:
    """Wrap ``kv_cache_planning._get_kv_cache_groups_uniform_page_size``."""
    from vllm.v1.core import kv_cache_planning

    marker = "_tpu_hybrid_kv_group_size_patched"
    orig = getattr(kv_cache_planning, "_get_kv_cache_groups_uniform_page_size", None)
    if orig is None or getattr(orig, marker, False):
        return

    @wraps(orig)
    def _wrapped(kv_cache_spec: dict[str, Any]):
        mode = parse_hybrid_kv_group_size()
        if mode is None or len(kv_cache_spec) <= 1:
            return orig(kv_cache_spec)
        if not all(_is_pure_attention_spec(s) for s in kv_cache_spec.values()):
            return orig(kv_cache_spec)

        # Mirror upstream bucket merge logic exactly.
        same_type_layers: dict[Any, list[str]] = defaultdict(list)
        for layer_name, layer_spec in kv_cache_spec.items():
            same_type_layers[layer_spec].append(layer_name)

        layer_buckets: list[list[str]] = []
        spec_buckets: list[list[Any]] = []
        for layer_spec, layer_names in same_type_layers.items():
            for names, specs in zip(layer_buckets, spec_buckets):
                try:
                    type(specs[0]).merge([*specs, layer_spec])
                except (AssertionError, ValueError):
                    continue
                names.extend(layer_names)
                specs.append(layer_spec)
                break
            else:
                layer_buckets.append(list(layer_names))
                spec_buckets.append([layer_spec])

        if len(layer_buckets) <= 1:
            return orig(kv_cache_spec)

        counts = [len(b) for b in layer_buckets]
        weights = [max(_bucket_token_weight(s) for s in sb) for sb in spec_buckets]
        group_size = choose_optimal_group_size(counts, weights, mode)
        draft_group_size = parse_hybrid_kv_draft_group_size()

        # Match upstream default when no reduction is needed and no draft
        # bucket split is requested.
        if (
            draft_group_size is None
            and group_size == min(counts)
            and max(counts) >= min(counts) * 1.5
        ):
            return orig(kv_cache_spec)

        min_count = min(counts)
        has_sub_group_bucket = any(c < group_size for c in counts)
        unique_smallest = (
            counts.count(min_count) == 1 and min_count < max(counts)
        )

        grouped_layers: list[list[str]] = []
        for layers in layer_buckets:
            use_draft_g = draft_group_size is not None and (
                len(layers) < group_size
                if has_sub_group_bucket
                else (unique_smallest and len(layers) == min_count)
            )
            bucket_g = (
                min(draft_group_size, len(layers))
                if use_draft_g and draft_group_size is not None
                else group_size
            )
            num_padding = bucket_g - len(layers) % bucket_g
            if num_padding != bucket_g:
                logger.info(
                    "TPU_HYBRID_KV_GROUP_SIZE=%s (group_size=%d): bucket of %d "
                    "layers padded by +%d (%.2f%%)",
                    mode,
                    bucket_g,
                    len(layers),
                    num_padding,
                    num_padding / len(layers) * 100.0,
                )
            num_groups = math.ceil(len(layers) / bucket_g)
            for i in range(num_groups):
                grouped_layers.append(layers[i::num_groups])

        logger.info(
            "TPU hybrid KV group patch active: counts=%s, mode=%s, "
            "draft_group_size=%s -> group_size=%d (%d groups, upstream min_count=%d).",
            counts,
            mode,
            draft_group_size,
            group_size,
            len(grouped_layers),
            min(counts),
        )
        return kv_cache_planning.create_kv_cache_group_specs(
            kv_cache_spec, grouped_layers
        )

    setattr(_wrapped, marker, True)
    kv_cache_planning._get_kv_cache_groups_uniform_page_size = _wrapped
    logger.info("Applied TPU patch: opt-in hybrid KV cache group size override.")
