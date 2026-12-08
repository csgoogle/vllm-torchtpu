# Copyright 2025 Google LLC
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
"""Torch-based rejection sampler for speculative decoding on TPU."""

from collections.abc import Callable
import os
from typing import TYPE_CHECKING

import torch

from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    _default_tp_all_gather,
    _default_tp_all_reduce_sum,
    apply_top_k_top_p,
    sharded_argmax_with_ids,
    sharded_top_k_top_p_probs,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

logger = init_logger(__name__)


# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copied from vLLM v0.33.0 vllm/v1/spec_decode/utils.py, which v0.34.0 deletes;
# its successor lives in Model Runner V2's GPU rejection sampler.
def unconditional_to_conditional_rates(rates: list[float]) -> list[float]:
    """Convert per-position unconditional rates to per-position conditional
    rates for the early-terminating rejection loop (c_i = p_i / p_{i-1})."""
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, [1.0, *rates[:-1]])]


def _stateless_uniform_open(seed_u: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Expand per-row scalar seeds ``f32[T, 1]`` into i.i.d. open-interval
    uniforms ``f32[T, V]`` in ``[2^-24, 1 - 2^-24]`` inside XLA via 3-round
    MurmurHash3 ``fmix32`` in pure ``int32`` arithmetic.

    Uses the 23-bit midpoint ``(n + 0.5) * 2^-23`` (all ``0 <= n < 2^23``
    require 24 significant bits, exact in IEEE-754 ``float32``, avoiding the
    24-bit round-to-even ``(2^24 - 1) + 0.5 -> 2^24 -> u == 1.0`` overflow).
    Replaces eager ``torch.rand_like(target_logits)`` (134-268 MB HBM R+W per
    verify step at c=16..32) with a fused 1 KB seed + VPU-computed noise.
    """
    t = seed_u.shape[0]
    row_ids = torch.arange(t, dtype=torch.int32, device=seed_u.device).unsqueeze(-1)
    tok_ids = torch.arange(vocab_size, dtype=torch.int32, device=seed_u.device).unsqueeze(0)
    seed_i32 = seed_u.to(torch.float32).contiguous().view(torch.int32)
    h = (seed_i32 ^ (row_ids * 668265261) ^ 374761393) ^ (tok_ids * (-1640531527))
    h = (h ^ ((h >> 16) & 0xFFFF)) * (-2048144789)
    h = (h ^ ((h >> 13) & 0x7FFFF)) * (-1028477387)
    h = h ^ ((h >> 16) & 0xFFFF)
    return ((h & 0x007FFFFF).to(torch.float32) + 0.5) * (1.0 / 8388608.0)


def _stateless_uniform_open_offset(
    seed_u: torch.Tensor,
    local_vocab_size: int,
    vocab_start: torch.Tensor,
) -> torch.Tensor:
    """Vocab-parallel slice of ``_stateless_uniform_open`` starting at ``vocab_start``.

    Generates ``f32[T, local_vocab_size]`` bit-identical to
    ``_stateless_uniform_open(seed_u, V_full)[:, vocab_start : vocab_start + local_vocab_size]``
    using rank-invariant ``vocab_start`` device-scalar arithmetic.
    """
    t = seed_u.shape[0]
    row_ids = torch.arange(t, dtype=torch.int32, device=seed_u.device).unsqueeze(-1)
    tok_ids = (
        torch.arange(local_vocab_size, dtype=torch.int32, device=seed_u.device)
        + vocab_start.to(torch.int32)
    ).unsqueeze(0)
    seed_i32 = seed_u.to(torch.float32).contiguous().view(torch.int32)
    h = (seed_i32 ^ (row_ids * 668265261) ^ 374761393) ^ (tok_ids * (-1640531527))
    h = (h ^ ((h >> 16) & 0xFFFF)) * (-2048144789)
    h = (h ^ ((h >> 13) & 0x7FFFF)) * (-1028477387)
    h = h ^ ((h >> 16) & 0xFFFF)
    return ((h & 0x007FFFFF).to(torch.float32) + 0.5) * (1.0 / 8388608.0)


# Placeholder token ID for rejected tokens
PLACEHOLDER_TOKEN_ID = -1
# Keep temperature scaling defined for greedy rows in mixed batches.
TEMPERATURE_EPS = 1e-9


class RejectionSampler:
    """Torch-based rejection sampler for speculative decoding on TPU."""

    def __init__(
        self,
        speculative_config: "SpeculativeConfig | None" = None,
        device: torch.device | None = None,
    ):
        self.synthetic_conditional_rates: torch.Tensor | None = None
        if (
            speculative_config is not None
            and speculative_config.rejection_sample_method == "synthetic"
        ):
            rates = speculative_config.synthetic_acceptance_rates
            assert rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(rates),
                dtype=torch.float32,
                device=device,
            )
        self.synthetic_mode = self.synthetic_conditional_rates is not None
        self.block_verify_mode = (
            os.environ.get("TPU_BLOCK_REJECTION_SAMPLE", "0").strip().lower()
            in ("1", "true", "yes")
            or (
                speculative_config is not None
                and getattr(speculative_config, "rejection_sample_method", None)
                == "block"
            )
        )
        self.stateless_recover_u = os.environ.get(
            "TPU_REJECTION_STATELESS_RECOVER_U", "0"
        ).strip().lower() in ("1", "true", "yes")
        if self.block_verify_mode:
            logger.info(
                "RejectionSampler: exact joint block verification enabled "
                "(Sun et al., ICLR 2025; active when draft_probs is provided, "
                "stateless_recover_u=%s).",
                self.stateless_recover_u,
            )

    def __call__(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        apply_topk: bool | None = None,
        apply_topp: bool | None = None,
        sharded_vocab_start: torch.Tensor | None = None,
        sharded_tp_size: int = 1,
        sharded_rank_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=max_draft_tokens,
            temperatures=temperatures,
            top_k=top_k,
            top_p=top_p,
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=do_sampling,
            topk_candidates=topk_candidates,
            target_argmax=target_argmax,
            apply_topk_topp=apply_topk_topp,
            draft_probs=draft_probs,
            apply_topk=apply_topk,
            apply_topp=apply_topp,
            sharded_vocab_start=sharded_vocab_start,
            sharded_tp_size=sharded_tp_size,
            sharded_rank_mask=sharded_rank_mask,
        )

    def forward(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        apply_topk: bool | None = None,
        apply_topp: bool | None = None,
        sharded_vocab_start: torch.Tensor | None = None,
        sharded_tp_size: int = 1,
        sharded_rank_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Performs rejection sampling for speculative decoding.

        This function is intended to be torch.compiled for efficiency on TPU.

        Args:
          draft_token_ids: The token IDs from the draft model.
          num_draft_tokens: The number of draft tokens per sequence in the batch.
          target_logits: The logits from the target model.
          bonus_token_ids: The bonus token IDs to append if all draft tokens are
            accepted.
          segment_ids: Segment IDs to group tokens by batch item.
          group_indices: Indices within each segment.
          max_draft_tokens: The maximum number of draft tokens.
          temperatures: Per-draft-token temperatures, padded to target_logits.
          top_k: Per-draft-token top-k values, padded to target_logits.
          top_p: Per-draft-token top-p values, padded to target_logits.
          accept_u: Uniform random values for draft accept/reject decisions.
          recover_u: Uniform random values used to sample recovered tokens.
          do_sampling: Whether to use probabilistic rejection sampling. False
            keeps the existing greedy rejection path.
          topk_candidates: Candidate vocab blocks for small top-k; 0 searches
            the full vocab. See `apply_top_k_top_p_candidates`.
          target_argmax: The target's greedy token per row, standing in for
            target_logits on the greedy path (TPU_GREEDY_TOP_TOKENS).
          apply_topk_topp: False skips `apply_top_k_top_p` on the non-greedy
            path. The caller passes False only when no request sets top-k or
            top-p, where the two 32-step bisections over the vocabulary are
            the identity (7.5 ms per 512 rows on Flash). A separate graph.
          draft_probs: float32 distribution each draft token was sampled
            from (probabilistic drafting), shaped like target_logits. None
            treats the draft as one-hot (greedy drafting). Used by the
            non-greedy path; the greedy and synthetic decisions ignore it.

        Returns:
          A tensor of shape [batch_size, max_draft_tokens + 1] containing the
          accepted tokens and bonus tokens, padded with PLACEHOLDER_TOKEN_ID.
        """
        if do_sampling:
            if target_argmax is not None or target_logits is None:
                raise ValueError(
                    "Non-greedy rejection sampling needs target_logits, not "
                    "target_argmax."
                )
            if (
                temperatures is None
                or top_k is None
                or top_p is None
                or accept_u is None
                or recover_u is None
            ):
                raise ValueError(
                    "Non-greedy rejection sampling requires temperatures, "
                    "top_k, top_p, accept_u, and recover_u."
                )
            # Checked eagerly: a mismatched q otherwise fails inside the
            # compiled graph with an opaque tracing error, or, e.g. [rows, 1],
            # broadcasts in p - q and returns wrong tokens.
            if draft_probs is not None and draft_probs.shape != target_logits.shape:
                raise ValueError(
                    f"draft_probs shape {tuple(draft_probs.shape)} does not "
                    f"match target_logits shape {tuple(target_logits.shape)}."
                )
            if draft_probs is not None and self.synthetic_mode:
                # As upstream, the synthetic schedule decides acceptance; q
                # only shapes the recovery distribution.
                logger.warning_once(
                    "Synthetic rejection sampling ignores draft_probs for the "
                    "accept decision."
                )
            eff_topk = apply_topk_topp if apply_topk is None else apply_topk
            eff_topp = apply_topk_topp if apply_topp is None else apply_topp
            use_block = (
                self.block_verify_mode
                and draft_probs is not None
                and not self.synthetic_mode
            )
            if sharded_vocab_start is not None and sharded_tp_size > 1:
                return _sharded_random_rejection_sample_with_segment(
                    draft_token_ids,
                    target_logits,
                    num_draft_tokens,
                    bonus_token_ids,
                    segment_ids,
                    group_indices,
                    max_draft_tokens,
                    temperatures,
                    top_k,
                    top_p,
                    accept_u,
                    recover_u,
                    sharded_vocab_start,
                    sharded_tp_size,
                    self.synthetic_conditional_rates,
                    self.synthetic_mode,
                    eff_topk or eff_topp,
                    draft_probs,
                    eff_topk,
                    eff_topp,
                    use_block,
                    sharded_rank_mask,
                )
            if use_block:
                return _random_rejection_sample_with_segment(
                    draft_token_ids,
                    target_logits,
                    num_draft_tokens,
                    bonus_token_ids,
                    segment_ids,
                    group_indices,
                    max_draft_tokens,
                    temperatures,
                    top_k,
                    top_p,
                    accept_u,
                    recover_u,
                    self.synthetic_conditional_rates,
                    self.synthetic_mode,
                    topk_candidates,
                    eff_topk or eff_topp,
                    draft_probs,
                    eff_topk,
                    eff_topp,
                    True,
                )
            return _random_rejection_sample_with_segment(
                draft_token_ids,
                target_logits,
                num_draft_tokens,
                bonus_token_ids,
                segment_ids,
                group_indices,
                max_draft_tokens,
                temperatures,
                top_k,
                top_p,
                accept_u,
                recover_u,
                self.synthetic_conditional_rates,
                self.synthetic_mode,
                topk_candidates,
                eff_topk or eff_topp,
                draft_probs,
                eff_topk,
                eff_topp,
            )
        if draft_probs is not None:
            # As upstream, greedy verification is an argmax match; q plays no
            # part, and computing it for an all-greedy batch is wasted work.
            logger.warning_once(
                "draft_probs passed to the greedy rejection path is ignored."
            )
        if self.synthetic_mode and accept_u is None:
            raise ValueError("Synthetic rejection sampling requires accept_u.")
        if target_argmax is not None:
            return _greedy_rejection_sample_from_argmax(
                draft_token_ids,
                target_argmax,
                num_draft_tokens,
                bonus_token_ids,
                segment_ids,
                group_indices,
                max_draft_tokens,
                accept_u,
                self.synthetic_conditional_rates,
                self.synthetic_mode,
            )
        if target_logits is None:
            raise ValueError(
                "Greedy rejection sampling needs target_logits or target_argmax."
            )
        return _greedy_rejection_sample_with_segment(
            draft_token_ids,
            target_logits,
            num_draft_tokens,
            bonus_token_ids,
            segment_ids,
            group_indices,
            max_draft_tokens,
            accept_u,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
        )


def _get_segment_info(num_draft_tokens: torch.Tensor, total_tokens: int):
    """Helper to create segment IDs and per-segment indices."""
    batch_size = num_draft_tokens.shape[0]
    device = num_draft_tokens.device

    # segment_ids assigns a unique ID to each token.
    # In Torch, we can use repeat_interleave.
    segment_ids = torch.repeat_interleave(
        torch.arange(batch_size, device=device),
        num_draft_tokens,
    )

    # group_indices creates a within-segment index for each token.
    # E.g., [0, 1, 2, 0, 1, 0, 1, 2, 3] for sequences [3, 2, 4].
    # We can use cumsum and subtraction.
    cum_draft_tokens = torch.cumsum(num_draft_tokens, dim=0)
    segment_starts = torch.cat(
        [
            torch.zeros(1, dtype=num_draft_tokens.dtype, device=device),
            cum_draft_tokens[:-1],
        ]
    )
    broadcast_starts = torch.repeat_interleave(segment_starts, num_draft_tokens)
    group_indices = (torch.arange(total_tokens, device=device) - broadcast_starts).to(
        torch.int32
    )
    return segment_ids, group_indices


@helper_compile("greedy_rejection_sample_with_segment")
def _greedy_rejection_sample_with_segment(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    """Vectorized greedy speculative decoding validation in Torch."""
    return _greedy_rejection_sample(
        draft_token_ids,
        torch.argmax(target_logits, dim=-1).to(torch.int32),
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
    )


@helper_compile("greedy_rejection_sample_from_argmax")
def _greedy_rejection_sample_from_argmax(
    draft_token_ids: torch.Tensor,
    target_argmax: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    """Greedy validation from the target's argmax tokens, without logits."""
    return _greedy_rejection_sample(
        draft_token_ids,
        target_argmax.to(torch.int32),
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
    )


def _greedy_rejection_sample(
    draft_token_ids: torch.Tensor,
    target_logits_argmax: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int32)

    # Find the first mismatch index per segment using matrix masking.
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    # Only declared draft slots may participate in rejection sampling.
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )

    # Large value for positions with no mismatches
    # Create an array where mismatched positions hold their `group_index`
    # and matched positions hold a large value.
    large_value = total_tokens

    if total_tokens > 0:
        if synthetic_mode:
            if accept_u is None or synthetic_conditional_rates is None:
                raise ValueError(
                    "synthetic rejection sampling requires accept_u and "
                    "synthetic_conditional_rates"
                )
            conditional_rates = synthetic_conditional_rates[
                group_indices.to(torch.int64)
            ]
            accepted = (accept_u < conditional_rates) & (draft_token_ids >= 0)
        else:
            # A -1 (grammar-invalidated) draft never equals an argmax token.
            accepted = draft_token_ids == target_logits_argmax
        mismatch_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )

        masked_mismatch_indices = torch.where(
            match_mask,
            mismatch_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_mismatch_idx_per_segment = torch.min(
            masked_mismatch_indices, dim=1
        ).values
    else:
        first_mismatch_idx_per_segment = torch.full(
            (batch_size,), large_value, dtype=torch.int32, device=device
        )

    # Step 3: Broadcast Mismatch Info and Generate Main Token Output
    if total_tokens > 0:
        # Clamp padding segment sentinels for a safe gather.
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_mismatch_idx_broadcast = first_mismatch_idx_per_segment[safe_segment_ids]

        before_mismatch = valid_slot_mask & (
            group_indices < first_mismatch_idx_broadcast
        )
        at_mismatch = valid_slot_mask & (group_indices == first_mismatch_idx_broadcast)
        main_tokens = torch.where(
            before_mismatch,
            draft_token_ids,
            torch.where(
                at_mismatch,
                target_logits_argmax,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    # Step 4: Handle Bonus Tokens
    all_accepted = first_mismatch_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    # Step 5: Arrange into a [batch_size, max_draft_tokens + 1] matrix
    # Route padding positions to an extra sink row for a safe scatter.
    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    # Ensure all indices are uniformly int64 to prevent stablehlo.concatenate
    # type errors
    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids,
        torch.full_like(segment_ids, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices, torch.zeros_like(group_indices)
    )

    # Place main tokens at their exact per-request positions
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    # Place bonus tokens immediately after the accepted draft sequence
    # ONLY if all tokens were accepted or there were no draft tokens.
    # If a mismatch occurred at k, the request's selected_tokens[k] already
    # contains target_logits_argmax[k].
    accepted_count = torch.where(
        first_mismatch_idx_per_segment == large_value,
        num_draft_tokens,
        first_mismatch_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


@helper_compile("random_rejection_sample_with_segment")
def _random_rejection_sample_with_segment(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    draft_probs: torch.Tensor | None = None,
    apply_topk: bool = True,
    apply_topp: bool = True,
    block_verify: bool = False,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch.

    With `draft_probs` (the distribution q each draft token x was sampled
    from) this is standard speculative sampling: accept iff u < p(x) / q(x),
    recover from the residual max(0, p - q). Without it the draft is treated
    as one-hot at x: accept iff u < p(x), recover from p with x removed.
    Both are exact for the target distribution p.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    vocab_size = target_logits.shape[-1]

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    is_greedy = temperatures.squeeze(-1) == 0
    target_logits_argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)

    # Temperature scaling cannot resolve greedy ties; greedy decisions below
    # use the original logits' first argmax, as in the all-greedy path.
    scaled_logits = target_logits.to(torch.float32) / (
        temperatures.to(torch.float32) + TEMPERATURE_EPS
    )
    if apply_topk_topp and (apply_topk or apply_topp):
        masked_logits = apply_top_k_top_p(
            scaled_logits,
            top_k,
            top_p,
            topk_candidates,
            apply_topk=apply_topk,
            apply_topp=apply_topp,
        )
    else:
        masked_logits = scaled_logits
    target_probs = torch.softmax(masked_logits, dim=-1)

    # Accept test is the Leviathan ratio min(1, p(x) / q(x)).
    # Greedy drafting (draft_probs None) has q one-hot at the drafted token
    # x, so the ratio collapses to p(x). Accept iff u < p(x): torch.rand can
    # return exactly 0.0, and u <= p(x) would then accept a token with
    # p(x) == 0, e.g. one top-k masked out. With draft_probs the same test
    # reads u * q(x) < p(x); q(x) == 0 (a draft q could not have produced)
    # rejects rather than divide by zero, as upstream does.
    target_token_probs = target_probs.gather(
        -1, safe_draft_token_ids.unsqueeze(-1)
    ).squeeze(-1)
    if draft_probs is not None:
        draft_token_probs = draft_probs.gather(
            -1, safe_draft_token_ids.unsqueeze(-1)
        ).squeeze(-1)
        random_accept = (draft_token_probs > 0) & (
            accept_u * draft_token_probs < target_token_probs
        )
    else:
        random_accept = accept_u < target_token_probs
    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            random_accept,
        )
    accepted = accepted & valid_draft_token_ids

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    # Only declared draft slots may participate in rejection sampling.
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = total_tokens

    # Exact joint block verification (Sun et al., ICLR 2025, Algorithm 2).
    # Allows high-ratio later tokens (p_i(x_i) / q_i(x_i) > 1) to rescue an
    # earlier low-ratio token while keeping the exact joint target distribution.
    do_block = (
        block_verify
        and draft_probs is not None
        and not synthetic_mode
        and total_tokens > 0
        and max_draft_tokens > 0
    )

    if do_block:
        assert draft_probs is not None
        draft_probs_f32 = draft_probs.to(target_probs.dtype)
        draft_token_probs_f32 = draft_token_probs.to(target_probs.dtype)
        seg_i64 = segment_ids.to(torch.int64)
        grp_i64 = group_indices.to(torch.int64).clamp(0, max_draft_tokens - 1)
        blk_seg = torch.where(
            valid_slot_mask, seg_i64, torch.full_like(seg_i64, batch_size)
        )
        blk_grp = torch.where(valid_slot_mask, grp_i64, torch.zeros_like(grp_i64))
        # Bounded ratio prevents 0.0 * inf = NaN when q(x) is subnormal.
        r_tok = torch.where(
            valid_draft_token_ids & (draft_token_probs_f32 > 0.0),
            torch.clamp(
                target_token_probs / draft_token_probs_f32.clamp(min=1e-30),
                max=1e20,
            ),
            torch.zeros_like(target_token_probs),
        )
        ratios = torch.ones(
            (batch_size + 1, max_draft_tokens),
            dtype=target_probs.dtype,
            device=device,
        )
        ratios[blk_seg, blk_grp] = torch.where(
            valid_slot_mask, r_tok, torch.ones_like(r_tok)
        )
        # Forward clamped cumulative product c_0=1, c_{i+1}=min(1, c_i * r_i).
        c_cols = [
            torch.ones((batch_size + 1,), dtype=target_probs.dtype, device=device)
        ]
        for pos in range(max_draft_tokens):
            c_prev = c_cols[-1]
            c_next = torch.where(
                c_prev > 0.0,
                torch.clamp(c_prev * ratios[:, pos], min=0.0, max=1.0),
                torch.zeros_like(c_prev),
            )
            c_cols.append(c_next)
        c_grid = torch.stack(c_cols, dim=1)  # [B + 1, K + 1]
        c_tok = torch.where(
            is_greedy | ~valid_slot_mask,
            torch.ones_like(target_token_probs),
            c_grid[blk_seg, blk_grp],
        )
        recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(
                c_tok.unsqueeze(-1) * target_probs - draft_probs_f32, min=0.0
            ),
            target_probs,
        )
    elif draft_probs is not None:
        # On rejection, resample from the residual max(0, p - q). Placeholder
        # drafts have no q mass to subtract, so their recovery distribution
        # remains the full target distribution.
        recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(target_probs - draft_probs.to(target_probs.dtype), min=0.0),
            target_probs,
        )
    else:
        # With q a delta at x, subtracting q only touches entry x, so the
        # residual is just p with the drafted token zeroed out. Do not let
        # the safe clamp above accidentally mask vocabulary token 0.
        draft_token_mask = torch.nn.functional.one_hot(
            safe_draft_token_ids, num_classes=vocab_size
        ).to(torch.bool)
        draft_token_mask = draft_token_mask & valid_draft_token_ids.unsqueeze(-1)
        recovered_dist = torch.where(
            draft_token_mask,
            torch.tensor(0.0, dtype=target_probs.dtype, device=device),
            target_probs,
        )
    if recover_u.ndim == 2 and recover_u.shape[-1] == 1 and vocab_size > 1:
        recover_u = _stateless_uniform_open(recover_u, vocab_size)
    else:
        recover_u = torch.clamp(
            recover_u,
            min=torch.finfo(target_probs.dtype).tiny,
            max=1.0 - torch.finfo(target_probs.dtype).eps,
        )
    exp_noise = -torch.log(recover_u)
    recovered_token_ids = torch.argmax(
        recovered_dist / (exp_noise + torch.finfo(target_probs.dtype).tiny),
        dim=-1,
    ).to(torch.int32)
    # Greedy rows recover the target argmax. Synthetic rejection can also leave
    # a random row with no residual mass: its target is one-hot at the draft,
    # so the draft is that row's unique argmax, which it recovers as well.
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )

    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        masked_rejection_indices = torch.where(
            match_mask,
            rejection_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_rejection_idx_per_segment = torch.min(
            masked_rejection_indices, dim=1
        ).values
        if do_block:
            # Backward acceptance thresholds:
            #   pos_j == L_b: accept full block with prob c_{L_b}
            #   1 <= pos_j < L_b: stop & resample at pos_j with prob
            #     a_{pos_j} = m_sum / ((1 - c_{pos_j}) + m_sum)
            m_sum_tok = recovered_dist.sum(dim=-1)
            d_sum_tok = torch.clamp(1.0 - c_tok, min=0.0) + m_sum_tok
            tiny_f = torch.finfo(target_probs.dtype).tiny
            a_tok = torch.where(
                d_sum_tok > 0.0,
                torch.clamp(m_sum_tok / d_sum_tok.clamp(min=tiny_f), 0.0, 1.0),
                torch.zeros_like(m_sum_tok),
            )
            a_grid = torch.zeros(
                (batch_size + 1, max_draft_tokens + 1),
                dtype=target_probs.dtype,
                device=device,
            )
            a_grid[blk_seg, blk_grp] = a_tok
            u_grid = torch.ones(
                (batch_size + 1, max_draft_tokens),
                dtype=target_probs.dtype,
                device=device,
            )
            u_grid[blk_seg, blk_grp] = accept_u.to(target_probs.dtype)
            pos_j = torch.arange(
                1, max_draft_tokens + 1, dtype=torch.int32, device=device
            ).unsqueeze(0)
            num_draft_i32 = num_draft_tokens.to(torch.int32).unsqueeze(1)
            in_range = pos_j <= num_draft_i32
            prob_j = torch.where(
                pos_j == num_draft_i32,
                c_grid[:batch_size, 1:],
                a_grid[:batch_size, 1:],
            )
            hit_j = in_range & (u_grid[:batch_size, :] < prob_j)
            blk_acc_count = torch.where(
                hit_j, pos_j, torch.zeros_like(pos_j)
            ).max(dim=1).values
            block_first_rej = torch.where(
                blk_acc_count == num_draft_tokens.to(torch.int32),
                torch.tensor(large_value, dtype=torch.int32, device=device),
                blk_acc_count,
            )
            greedy_grid = torch.zeros(
                (batch_size + 1, max_draft_tokens),
                dtype=torch.bool,
                device=device,
            )
            greedy_grid[blk_seg, blk_grp] = is_greedy & valid_slot_mask
            req_is_greedy = greedy_grid[:batch_size].any(dim=1)
            first_rejection_idx_per_segment = torch.where(
                req_is_greedy,
                first_rejection_idx_per_segment,
                block_first_rej,
            )
    else:
        first_rejection_idx_per_segment = torch.full(
            (batch_size,),
            large_value,
            dtype=torch.int32,
            device=device,
        )

    if total_tokens > 0:
        # Clamp padding segment sentinels for a safe gather.
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[
            safe_segment_ids
        ]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        main_tokens = torch.where(
            before_rejection,
            draft_token_ids.to(torch.int32),
            torch.where(
                at_rejection,
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    # Route padding positions to an extra sink row for a safe scatter.
    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids,
        torch.full_like(segment_ids, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices, torch.zeros_like(group_indices)
    )
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    accepted_count = torch.where(
        all_accepted,
        num_draft_tokens,
        first_rejection_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


def sharded_sample_bonus_tokens_impl(
    local_bonus_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u_seed: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    apply_topk: bool = True,
    apply_topp: bool = True,
    *,
    radix: int | None = None,
    rank_mask: torch.Tensor | None = None,
    fast_coll: bool | None = None,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_gather: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Vocab-parallel exact bonus token sampling (zero full-vocab gather)."""
    v_shard = local_bonus_logits.shape[-1]
    local_probs, greedy_ids = sharded_top_k_top_p_probs(
        local_bonus_logits,
        temperatures,
        top_k,
        top_p,
        vocab_start,
        tp_size,
        temperature_eps=TEMPERATURE_EPS,
        apply_topk=apply_topk,
        apply_topp=apply_topp,
        radix=radix,
        rank_mask=rank_mask,
        fast_coll=fast_coll,
        all_reduce_sum=all_reduce_sum,
        all_gather=all_gather,
    )
    local_u = _stateless_uniform_open_offset(bonus_u_seed, v_shard, vocab_start)
    exp_noise = -torch.log(local_u)
    tiny = torch.finfo(local_probs.dtype).tiny
    sampled_ids = sharded_argmax_with_ids(
        local_probs / (exp_noise + tiny),
        vocab_start,
        tp_size,
        fast_coll=fast_coll,
        rank_mask=rank_mask,
        all_reduce_sum=all_reduce_sum,
        all_gather=all_gather,
    )
    is_greedy = temperatures.squeeze(-1) == 0
    return torch.where(is_greedy, greedy_ids, sampled_ids)


@helper_compile("sharded_sample_bonus_tokens")
def sharded_sample_bonus_tokens(
    local_bonus_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u_seed: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    apply_topk: bool = True,
    apply_topp: bool = True,
    rank_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return sharded_sample_bonus_tokens_impl(
        local_bonus_logits,
        temperatures,
        top_k,
        top_p,
        bonus_u_seed,
        vocab_start,
        tp_size,
        apply_topk=apply_topk,
        apply_topp=apply_topp,
        rank_mask=rank_mask,
    )


def _sharded_random_rejection_sample_with_segment_impl(
    draft_token_ids: torch.Tensor,
    local_target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    apply_topk_topp: bool = True,
    local_draft_probs: torch.Tensor | None = None,
    apply_topk: bool = True,
    apply_topp: bool = True,
    block_verify: bool = False,
    *,
    radix: int | None = None,
    rank_mask: torch.Tensor | None = None,
    fast_coll: bool | None = None,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_gather: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Vocab-parallel exact non-greedy speculative rejection sampling.

    Operates directly on ``local_target_logits [T, V_shard]`` (with padding
    columns already masked to ``-inf``) and optional sharded
    ``local_draft_probs [T, V_shard]``, eliminating both ``[T, V_full]``
    all-gathers while matching ``_random_rejection_sample_with_segment``
    bit-for-bit on the same stateless ``recover_u [T, 1]`` seed.
    """
    ar = _default_tp_all_reduce_sum if all_reduce_sum is None else all_reduce_sum
    ag = _default_tp_all_gather if all_gather is None else all_gather
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    v_shard = local_target_logits.shape[-1]

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    is_greedy = temperatures.squeeze(-1) == 0

    local_target_probs, target_logits_argmax = sharded_top_k_top_p_probs(
        local_target_logits,
        temperatures,
        top_k,
        top_p,
        vocab_start,
        tp_size,
        temperature_eps=TEMPERATURE_EPS,
        apply_topk=apply_topk_topp and apply_topk,
        apply_topp=apply_topk_topp and apply_topp,
        radix=radix,
        rank_mask=rank_mask,
        fast_coll=fast_coll,
        all_reduce_sum=ar,
        all_gather=ag,
    )

    v_start_i64 = vocab_start.to(torch.int64)
    in_shard = (
        valid_draft_token_ids
        & (draft_token_ids >= v_start_i64)
        & (draft_token_ids < v_start_i64 + v_shard)
    )
    local_draft_idx = (draft_token_ids - v_start_i64).clamp(0, max(v_shard - 1, 0))
    zero_tok = torch.zeros(
        (total_tokens,), dtype=local_target_probs.dtype, device=device
    )
    local_p_x = torch.where(
        in_shard,
        local_target_probs.gather(-1, local_draft_idx.unsqueeze(-1)).squeeze(-1),
        zero_tok,
    )
    if local_draft_probs is not None:
        local_draft_probs_f32 = local_draft_probs.to(local_target_probs.dtype)
        local_q_x = torch.where(
            in_shard,
            local_draft_probs_f32.gather(-1, local_draft_idx.unsqueeze(-1)).squeeze(-1),
            zero_tok,
        )
        pq = ar(torch.stack([local_p_x, local_q_x], dim=-1))
        target_token_probs = pq[:, 0]
        draft_token_probs = pq[:, 1]
        random_accept = (draft_token_probs > 0) & (
            accept_u * draft_token_probs < target_token_probs
        )
    else:
        local_draft_probs_f32 = None
        target_token_probs = ar(local_p_x)
        draft_token_probs = zero_tok
        random_accept = accept_u < target_token_probs

    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            random_accept,
        )
    accepted = accepted & valid_draft_token_ids

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = total_tokens

    do_block = (
        block_verify
        and local_draft_probs_f32 is not None
        and not synthetic_mode
        and total_tokens > 0
        and max_draft_tokens > 0
    )

    if do_block:
        assert local_draft_probs_f32 is not None
        seg_i64 = segment_ids.to(torch.int64)
        grp_i64 = group_indices.to(torch.int64).clamp(0, max_draft_tokens - 1)
        blk_seg = torch.where(
            valid_slot_mask, seg_i64, torch.full_like(seg_i64, batch_size)
        )
        blk_grp = torch.where(valid_slot_mask, grp_i64, torch.zeros_like(grp_i64))
        r_tok = torch.where(
            valid_draft_token_ids & (draft_token_probs > 0.0),
            torch.clamp(
                target_token_probs / draft_token_probs.clamp(min=1e-30),
                max=1e20,
            ),
            torch.zeros_like(target_token_probs),
        )
        ratios = torch.ones(
            (batch_size + 1, max_draft_tokens),
            dtype=local_target_probs.dtype,
            device=device,
        )
        ratios[blk_seg, blk_grp] = torch.where(
            valid_slot_mask, r_tok, torch.ones_like(r_tok)
        )
        c_cols = [
            torch.ones(
                (batch_size + 1,), dtype=local_target_probs.dtype, device=device
            )
        ]
        for pos in range(max_draft_tokens):
            c_prev = c_cols[-1]
            c_next = torch.where(
                c_prev > 0.0,
                torch.clamp(c_prev * ratios[:, pos], min=0.0, max=1.0),
                torch.zeros_like(c_prev),
            )
            c_cols.append(c_next)
        c_grid = torch.stack(c_cols, dim=1)
        c_tok = torch.where(
            is_greedy | ~valid_slot_mask,
            torch.ones_like(target_token_probs),
            c_grid[blk_seg, blk_grp],
        )
        local_recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(
                c_tok.unsqueeze(-1) * local_target_probs - local_draft_probs_f32,
                min=0.0,
            ),
            local_target_probs,
        )
    elif local_draft_probs_f32 is not None:
        local_recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(local_target_probs - local_draft_probs_f32, min=0.0),
            local_target_probs,
        )
    else:
        local_cols = torch.arange(v_shard, dtype=torch.int64, device=device).unsqueeze(
            0
        )
        is_draft_col = in_shard.unsqueeze(-1) & (
            local_cols == local_draft_idx.unsqueeze(-1)
        )
        local_recovered_dist = torch.where(
            is_draft_col,
            torch.tensor(0.0, dtype=local_target_probs.dtype, device=device),
            local_target_probs,
        )

    local_recover_u = _stateless_uniform_open_offset(recover_u, v_shard, vocab_start)
    exp_noise = -torch.log(local_recover_u)
    tiny = torch.finfo(local_target_probs.dtype).tiny
    recovered_token_ids = sharded_argmax_with_ids(
        local_recovered_dist / (exp_noise + tiny),
        vocab_start,
        tp_size,
        fast_coll=fast_coll,
        rank_mask=rank_mask,
        all_reduce_sum=ar,
        all_gather=ag,
    )
    global_m_sum = ar(local_recovered_dist.sum(dim=-1))
    has_recovery_mass = global_m_sum > 0.0
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )

    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        masked_rejection_indices = torch.where(
            match_mask,
            rejection_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_rejection_idx_per_segment = torch.min(
            masked_rejection_indices, dim=1
        ).values
        if do_block:
            m_sum_tok = global_m_sum
            d_sum_tok = torch.clamp(1.0 - c_tok, min=0.0) + m_sum_tok
            a_tok = torch.where(
                d_sum_tok > 0.0,
                torch.clamp(m_sum_tok / d_sum_tok.clamp(min=tiny), 0.0, 1.0),
                torch.zeros_like(m_sum_tok),
            )
            a_grid = torch.zeros(
                (batch_size + 1, max_draft_tokens + 1),
                dtype=local_target_probs.dtype,
                device=device,
            )
            a_grid[blk_seg, blk_grp] = a_tok
            u_grid = torch.ones(
                (batch_size + 1, max_draft_tokens),
                dtype=local_target_probs.dtype,
                device=device,
            )
            u_grid[blk_seg, blk_grp] = accept_u.to(local_target_probs.dtype)
            pos_j = torch.arange(
                1, max_draft_tokens + 1, dtype=torch.int32, device=device
            ).unsqueeze(0)
            num_draft_i32 = num_draft_tokens.to(torch.int32).unsqueeze(1)
            in_range = pos_j <= num_draft_i32
            prob_j = torch.where(
                pos_j == num_draft_i32,
                c_grid[:batch_size, 1:],
                a_grid[:batch_size, 1:],
            )
            hit_j = in_range & (u_grid[:batch_size, :] < prob_j)
            blk_acc_count = torch.where(
                hit_j, pos_j, torch.zeros_like(pos_j)
            ).max(dim=1).values
            block_first_rej = torch.where(
                blk_acc_count == num_draft_tokens.to(torch.int32),
                torch.tensor(large_value, dtype=torch.int32, device=device),
                blk_acc_count,
            )
            greedy_grid = torch.zeros(
                (batch_size + 1, max_draft_tokens),
                dtype=torch.bool,
                device=device,
            )
            greedy_grid[blk_seg, blk_grp] = is_greedy & valid_slot_mask
            req_is_greedy = greedy_grid[:batch_size].any(dim=1)
            first_rejection_idx_per_segment = torch.where(
                req_is_greedy,
                first_rejection_idx_per_segment,
                block_first_rej,
            )
    else:
        first_rejection_idx_per_segment = torch.full(
            (batch_size,),
            large_value,
            dtype=torch.int32,
            device=device,
        )

    if total_tokens > 0:
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[
            safe_segment_ids
        ]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        main_tokens = torch.where(
            before_rejection,
            draft_token_ids.to(torch.int32),
            torch.where(
                at_rejection,
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids,
        torch.full_like(segment_ids, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices, torch.zeros_like(group_indices)
    )
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    accepted_count = torch.where(
        all_accepted,
        num_draft_tokens,
        first_rejection_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


@helper_compile("sharded_random_rejection_sample_with_segment")
def _sharded_random_rejection_sample_with_segment(
    draft_token_ids: torch.Tensor,
    local_target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    apply_topk_topp: bool = True,
    local_draft_probs: torch.Tensor | None = None,
    apply_topk: bool = True,
    apply_topp: bool = True,
    block_verify: bool = False,
    rank_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return _sharded_random_rejection_sample_with_segment_impl(
        draft_token_ids,
        local_target_logits,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures,
        top_k,
        top_p,
        accept_u,
        recover_u,
        vocab_start,
        tp_size,
        synthetic_conditional_rates,
        synthetic_mode,
        apply_topk_topp=apply_topk_topp,
        local_draft_probs=local_draft_probs,
        apply_topk=apply_topk,
        apply_topp=apply_topp,
        block_verify=block_verify,
        rank_mask=rank_mask,
    )


def _sharded_fused_verify_and_bonus_impl(
    local_logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    req_temperatures: torch.Tensor,
    req_top_k: torch.Tensor,
    req_top_p: torch.Tensor,
    verify_u: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    apply_topk_topp: bool = True,
    local_draft_probs: torch.Tensor | None = None,
    apply_topk: bool = True,
    apply_topp: bool = True,
    block_verify: bool = False,
    *,
    radix: int | None = None,
    rank_mask: torch.Tensor | None = None,
    fast_coll: bool | None = None,
    all_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_gather: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Single-graph vocab-parallel bonus + target top-p + rejection sampling.

    Eliminates:
      1. Separate ``spec_gather_bonus_and_target_logits`` module launch.
      2. Separate ``sharded_sample_bonus_tokens`` module & its entire second
         radix top-p + softmax + argmax collective chain (runs one combined
         ``sharded_top_k_top_p_probs`` over ``[T + B, V_shard]`` and one
         combined recovery+bonus ``sharded_argmax_with_ids``).
      3. Three eager ``params.{temperatures,top_k,top_p}[segment_ids]`` module
         launches (folded in-graph).
      4. Multiple ``uniform_`` module launches (slices ``verify_u [2*T + B]``
         into ``accept_u [T]``, ``recover_u [T, 1]``, ``bonus_u_seed [B, 1]``).

    Bit-identical to running ``sharded_sample_bonus_tokens_impl`` followed by
    ``_sharded_random_rejection_sample_with_segment_impl`` on the same random
    draws ``verify_u = cat([accept_u, recover_u[:, 0], bonus_u_seed[:, 0]])``.
    """
    ar = _default_tp_all_reduce_sum if all_reduce_sum is None else all_reduce_sum
    ag = _default_tp_all_gather if all_gather is None else all_gather
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    v_shard = local_logits.shape[-1]

    local_bonus_logits = torch.index_select(local_logits, 0, bonus_logits_indices)
    local_target_logits = torch.index_select(local_logits, 0, target_logits_indices)

    safe_seg = segment_ids.to(torch.int64).clamp(min=0, max=max(batch_size - 1, 0))
    temperatures = req_temperatures[safe_seg]
    top_k = req_top_k[safe_seg]
    top_p = req_top_p[safe_seg]

    accept_u = verify_u[:total_tokens]
    recover_u = verify_u[total_tokens : 2 * total_tokens].unsqueeze(-1)
    bonus_u_seed = verify_u[2 * total_tokens : 2 * total_tokens + batch_size].unsqueeze(
        -1
    )

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    is_greedy = temperatures.squeeze(-1) == 0
    bonus_is_greedy = req_temperatures.squeeze(-1) == 0

    all_logits = torch.cat([local_target_logits, local_bonus_logits], dim=0)
    all_temps = torch.cat([temperatures, req_temperatures], dim=0)
    all_topk = torch.cat([top_k, req_top_k], dim=0)
    all_topp = torch.cat([top_p, req_top_p], dim=0)
    all_probs, all_greedy = sharded_top_k_top_p_probs(
        all_logits,
        all_temps,
        all_topk,
        all_topp,
        vocab_start,
        tp_size,
        temperature_eps=TEMPERATURE_EPS,
        apply_topk=apply_topk_topp and apply_topk,
        apply_topp=apply_topk_topp and apply_topp,
        radix=radix,
        rank_mask=rank_mask,
        fast_coll=fast_coll,
        all_reduce_sum=ar,
        all_gather=ag,
    )
    local_target_probs = all_probs[:total_tokens]
    local_bonus_probs = all_probs[total_tokens:]
    target_logits_argmax = all_greedy[:total_tokens]
    bonus_greedy_ids = all_greedy[total_tokens:]

    v_start_i64 = vocab_start.to(torch.int64)
    in_shard = (
        valid_draft_token_ids
        & (draft_token_ids >= v_start_i64)
        & (draft_token_ids < v_start_i64 + v_shard)
    )
    local_draft_idx = (draft_token_ids - v_start_i64).clamp(0, max(v_shard - 1, 0))
    zero_tok = torch.zeros(
        (total_tokens,), dtype=local_target_probs.dtype, device=device
    )
    local_p_x = torch.where(
        in_shard,
        local_target_probs.gather(-1, local_draft_idx.unsqueeze(-1)).squeeze(-1),
        zero_tok,
    )
    if local_draft_probs is not None:
        local_draft_probs_f32 = local_draft_probs.to(local_target_probs.dtype)
        local_q_x = torch.where(
            in_shard,
            local_draft_probs_f32.gather(-1, local_draft_idx.unsqueeze(-1)).squeeze(-1),
            zero_tok,
        )
        pq = ar(torch.stack([local_p_x, local_q_x], dim=-1))
        target_token_probs = pq[:, 0]
        draft_token_probs = pq[:, 1]
        random_accept = (draft_token_probs > 0) & (
            accept_u * draft_token_probs < target_token_probs
        )
    else:
        local_draft_probs_f32 = None
        target_token_probs = ar(local_p_x)
        draft_token_probs = zero_tok
        random_accept = accept_u < target_token_probs

    accepted = (
        torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            random_accept,
        )
        & valid_draft_token_ids
    )

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = total_tokens

    do_block = (
        block_verify
        and local_draft_probs_f32 is not None
        and total_tokens > 0
        and max_draft_tokens > 0
    )

    if do_block:
        assert local_draft_probs_f32 is not None
        seg_i64 = segment_ids.to(torch.int64)
        grp_i64 = group_indices.to(torch.int64).clamp(0, max_draft_tokens - 1)
        blk_seg = torch.where(
            valid_slot_mask, seg_i64, torch.full_like(seg_i64, batch_size)
        )
        blk_grp = torch.where(valid_slot_mask, grp_i64, torch.zeros_like(grp_i64))
        r_tok = torch.where(
            valid_draft_token_ids & (draft_token_probs > 0.0),
            torch.clamp(
                target_token_probs / draft_token_probs.clamp(min=1e-30),
                max=1e20,
            ),
            torch.zeros_like(target_token_probs),
        )
        ratios = torch.ones(
            (batch_size + 1, max_draft_tokens),
            dtype=local_target_probs.dtype,
            device=device,
        )
        ratios[blk_seg, blk_grp] = torch.where(
            valid_slot_mask, r_tok, torch.ones_like(r_tok)
        )
        c_cols = [
            torch.ones(
                (batch_size + 1,), dtype=local_target_probs.dtype, device=device
            )
        ]
        for pos in range(max_draft_tokens):
            c_prev = c_cols[-1]
            c_next = torch.where(
                c_prev > 0.0,
                torch.clamp(c_prev * ratios[:, pos], min=0.0, max=1.0),
                torch.zeros_like(c_prev),
            )
            c_cols.append(c_next)
        c_grid = torch.stack(c_cols, dim=1)
        c_tok = torch.where(
            is_greedy | ~valid_slot_mask,
            torch.ones_like(target_token_probs),
            c_grid[blk_seg, blk_grp],
        )
        local_recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(
                c_tok.unsqueeze(-1) * local_target_probs - local_draft_probs_f32,
                min=0.0,
            ),
            local_target_probs,
        )
    elif local_draft_probs_f32 is not None:
        local_recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(local_target_probs - local_draft_probs_f32, min=0.0),
            local_target_probs,
        )
    else:
        local_cols = torch.arange(v_shard, dtype=torch.int64, device=device).unsqueeze(
            0
        )
        is_draft_col = in_shard.unsqueeze(-1) & (
            local_cols == local_draft_idx.unsqueeze(-1)
        )
        local_recovered_dist = torch.where(
            is_draft_col,
            torch.tensor(0.0, dtype=local_target_probs.dtype, device=device),
            local_target_probs,
        )

    tiny = torch.finfo(local_target_probs.dtype).tiny
    local_recover_u = _stateless_uniform_open_offset(recover_u, v_shard, vocab_start)
    local_bonus_u = _stateless_uniform_open_offset(bonus_u_seed, v_shard, vocab_start)
    rec_scores = local_recovered_dist / (-torch.log(local_recover_u) + tiny)
    bon_scores = local_bonus_probs / (-torch.log(local_bonus_u) + tiny)
    combined_sampled = sharded_argmax_with_ids(
        torch.cat([rec_scores, bon_scores], dim=0),
        vocab_start,
        tp_size,
        fast_coll=fast_coll,
        rank_mask=rank_mask,
        all_reduce_sum=ar,
        all_gather=ag,
    )
    recovered_token_ids = combined_sampled[:total_tokens]
    bonus_sampled_ids = combined_sampled[total_tokens:]
    bonus_token_ids = torch.where(bonus_is_greedy, bonus_greedy_ids, bonus_sampled_ids)

    global_m_sum = ar(local_recovered_dist.sum(dim=-1))
    has_recovery_mass = global_m_sum > 0.0
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )

    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        masked_rejection_indices = torch.where(
            match_mask,
            rejection_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_rejection_idx_per_segment = torch.min(
            masked_rejection_indices, dim=1
        ).values
        if do_block:
            m_sum_tok = global_m_sum
            d_sum_tok = torch.clamp(1.0 - c_tok, min=0.0) + m_sum_tok
            a_tok = torch.where(
                d_sum_tok > 0.0,
                torch.clamp(m_sum_tok / d_sum_tok.clamp(min=tiny), 0.0, 1.0),
                torch.zeros_like(m_sum_tok),
            )
            a_grid = torch.zeros(
                (batch_size + 1, max_draft_tokens + 1),
                dtype=local_target_probs.dtype,
                device=device,
            )
            a_grid[blk_seg, blk_grp] = a_tok
            u_grid = torch.ones(
                (batch_size + 1, max_draft_tokens),
                dtype=local_target_probs.dtype,
                device=device,
            )
            u_grid[blk_seg, blk_grp] = accept_u.to(local_target_probs.dtype)
            pos_j = torch.arange(
                1, max_draft_tokens + 1, dtype=torch.int32, device=device
            ).unsqueeze(0)
            num_draft_i32 = num_draft_tokens.to(torch.int32).unsqueeze(1)
            in_range = pos_j <= num_draft_i32
            prob_j = torch.where(
                pos_j == num_draft_i32,
                c_grid[:batch_size, 1:],
                a_grid[:batch_size, 1:],
            )
            hit_j = in_range & (u_grid[:batch_size, :] < prob_j)
            blk_acc_count = (
                torch.where(hit_j, pos_j, torch.zeros_like(pos_j)).max(dim=1).values
            )
            block_first_rej = torch.where(
                blk_acc_count == num_draft_tokens.to(torch.int32),
                torch.tensor(large_value, dtype=torch.int32, device=device),
                blk_acc_count,
            )
            greedy_grid = torch.zeros(
                (batch_size + 1, max_draft_tokens),
                dtype=torch.bool,
                device=device,
            )
            greedy_grid[blk_seg, blk_grp] = is_greedy & valid_slot_mask
            req_is_greedy = greedy_grid[:batch_size].any(dim=1)
            first_rejection_idx_per_segment = torch.where(
                req_is_greedy,
                first_rejection_idx_per_segment,
                block_first_rej,
            )
    else:
        first_rejection_idx_per_segment = torch.full(
            (batch_size,),
            large_value,
            dtype=torch.int32,
            device=device,
        )

    if total_tokens > 0:
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[safe_seg]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        main_tokens = torch.where(
            before_rejection,
            draft_token_ids.to(torch.int32),
            torch.where(
                at_rejection,
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    segment_ids_i64 = segment_ids.to(torch.int64)
    group_indices_i64 = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids_i64,
        torch.full_like(segment_ids_i64, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices_i64, torch.zeros_like(group_indices_i64)
    )
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    accepted_count = torch.where(
        all_accepted,
        num_draft_tokens,
        first_rejection_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


@helper_compile("sharded_fused_verify_and_bonus")
def sharded_fused_verify_and_bonus(
    local_logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    req_temperatures: torch.Tensor,
    req_top_k: torch.Tensor,
    req_top_p: torch.Tensor,
    verify_u: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    apply_topk_topp: bool = True,
    local_draft_probs: torch.Tensor | None = None,
    apply_topk: bool = True,
    apply_topp: bool = True,
    block_verify: bool = False,
    rank_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return _sharded_fused_verify_and_bonus_impl(
        local_logits,
        bonus_logits_indices,
        target_logits_indices,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        req_temperatures,
        req_top_k,
        req_top_p,
        verify_u,
        vocab_start,
        tp_size,
        apply_topk_topp=apply_topk_topp,
        local_draft_probs=local_draft_probs,
        apply_topk=apply_topk,
        apply_topp=apply_topp,
        block_verify=block_verify,
        rank_mask=rank_mask,
    )
