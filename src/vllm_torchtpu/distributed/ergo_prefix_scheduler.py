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
"""Ergo-focused Prefix-Aware + SRPF + Cold-Chunk-Cap Scheduler (S2).

Ported from the official TPU v7x AgentX ``PrefixAwareScheduler`` superset
(without GDN/Mamba retention code) for multi-turn long-context MoE serving:

  1. **Decoders first + SRPF running sort** (``TPU_SCHED_SRPF_RUNNING=1``):
     Stably moves decoding requests ahead of prefilling requests in
     ``self.running`` and orders prefilling requests by aged remaining prompt
     tokens so short warm turns finish ahead of multi-step 60K+ cold prefills.
  2. **Sorted prefix-warm waiting queue** (``TPU_SCHED_PAW_WINDOW=128``,
     ``TPU_SCHED_PAW_SORT_WAITING=1``): Reorders the leading waiting lookahead
     window by fewest uncached prompt tokens (with aging / max-wait anti-
     starvation), preventing 40s+ small-prefill TTFT behind cold starts.
  3. **Cold-prefill chunk cap & multi-prefill step cap**
     (``TPU_SCHED_COLD_CHUNK_CAP``, ``TPU_SCHED_STEP_TOTAL_CAP``,
     ``TPU_SCHED_COLD_MIN_DECODERS``): Caps cold prefill chunks while decoders
     are active so ``decode_tokens + prefill_chunk`` stays inside a smaller XLA
     bucket instead of stalling decoding DP ranks in 250-600ms mixed steps.
  4. **Near-finish decode protection** (``TPU_SCHED_FINISH_DECODE_STEPS``):
     Briefly defers large cold prefills when a decoder is within a few steps of
     ``max_tokens`` so it drains and releases its 100K-256K KV blocks promptly.
  5. **Waiting-queue KV prefetch past a full running set**
     (``TPU_SCHED_KV_PREFETCH_WAITING=N``, ``TPU_SCHED_KV_PREFETCH_RESERVE_BLOCKS``):
     Opt-in (default ``0`` = off). When ``TPURaidenOffloadingConnector`` or a
     KV consumer connector is active and ``len(running) >= max_num_active_reqs``,
     temporarily lifts ``max_num_active_reqs`` so the stock waiting loop can
     kick off up to ``N`` async host->HBM KV refills for waiting requests while
     keeping ``RESERVE_BLOCKS`` free for active decoders and strictly enforcing
     the original running-set cap.

Enable with:
    --scheduler-cls vllm_torchtpu.distributed.ergo_prefix_scheduler.ErgoPrefixScheduler
"""

from __future__ import annotations

import math
import os
import time
from itertools import islice
from typing import cast

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    SchedulingPolicy,
)
from vllm.v1.request import Request, RequestStatus

logger = init_logger("vllm." + __name__)

_TIER_PREEMPTED = 1
_TIER_EXEMPT = 2
_TIER_NORMAL = 3
_LOG_EVERY = 1000


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _is_decoding(request: Request) -> bool:
    num_prompt = getattr(request, "num_prompt_tokens", 0) or 0
    num_computed = getattr(request, "num_computed_tokens", 0) or 0
    return num_prompt > 0 and num_computed >= num_prompt


def _remaining_prefill_tokens(request: Request) -> int:
    num_prompt = getattr(request, "num_prompt_tokens", 0) or 0
    num_computed = getattr(request, "num_computed_tokens", 0) or 0
    return max(num_prompt - num_computed, 0)


def _remaining_output_tokens(request: Request) -> int | None:
    max_tokens = getattr(request, "max_tokens", None)
    if max_tokens is None or max_tokens <= 0:
        return None
    num_out = getattr(request, "num_output_tokens", 0) or 0
    return max(int(max_tokens) - int(num_out), 0)


class ErgoPrefixScheduler(AsyncScheduler):
    """Prefix-aware SRPF scheduler with cold-chunk capping and decode protection."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        budget = int(getattr(self, "max_num_scheduled_tokens", 2048) or 2048)
        max_seqs = int(getattr(self, "max_num_running_reqs", 32) or 32)

        self._paw_window = max(2, _env_int("TPU_SCHED_PAW_WINDOW", 128))
        self._paw_sort_waiting = _env_bool("TPU_SCHED_PAW_SORT_WAITING", True)
        self._srpf_running = _env_bool("TPU_SCHED_SRPF_RUNNING", True)
        self._cold_threshold = max(
            0, _env_int("TPU_SCHED_COLD_THRESHOLD", budget)
        )
        self._step_total_cap = max(
            0, _env_int("TPU_SCHED_STEP_TOTAL_CAP", budget)
        )
        self._cold_chunk_cap = max(
            0, _env_int("TPU_SCHED_COLD_CHUNK_CAP", max(512, budget // 2))
        )
        self._cold_min_decoders = max(
            1, _env_int("TPU_SCHED_COLD_MIN_DECODERS", max(1, max_seqs // 4))
        )
        self._finish_decode_steps = max(
            0, _env_int("TPU_SCHED_FINISH_DECODE_STEPS", 8)
        )
        self._finish_decode_max_defer = max(
            0, _env_int("TPU_SCHED_FINISH_DECODE_MAX_DEFERRAL_STEPS", 4)
        )
        self._finish_decode_min_tokens = max(
            1, _env_int("TPU_SCHED_FINISH_DECODE_PREFILL_MIN_TOKENS", 1024)
        )
        self._paw_aging_tok_per_s = max(
            0.0, _env_float("TPU_SCHED_PAW_AGING_TOK_PER_S", 4000.0)
        )
        self._paw_max_wait_s = max(
            0.0, _env_float("TPU_SCHED_PAW_MAX_WAIT_S", 4.0)
        )
        # SLA-budgeted decode-first gate (#601/#602): while active decoders
        # exist and a prefill request's wait time is below PREFILL_DEFER_MAX_S,
        # emit pure-decode steps (0 prefill tokens) so sibling fan-out bursts
        # don't crush intvty.p90; once wait >= PREFILL_DEFER_MAX_S, admit
        # immediately to stay strictly below p90 TTFT < 10s SLA.
        self._prefill_defer_max_s = max(
            0.0, _env_float("TPU_SCHED_PREFILL_DEFER_MAX_S", 0.0)
        )
        self._prefill_defer_min_decoders = max(
            1, _env_int("TPU_SCHED_PREFILL_DEFER_MIN_DECODERS", 1)
        )
        self._prefill_defer_min_tokens = max(
            1, _env_int("TPU_SCHED_PREFILL_DEFER_MIN_TOKENS", 256)
        )
        self._prefill_defer_count: int = 0

        self._step_wall_time: float = 0.0
        self._step_num_decoding: int = 0
        self._step_decode_tokens: int = 0
        self._step_prefill_tokens_by_req: dict[int, int] = {}
        self._step_has_near_finish_decoder: bool = False
        self._step_finish_decode_deferred: bool = False
        self._finish_decode_defer_streak: int = 0
        self._paw_scoring_broken: bool = False
        self._paw_steps: int = 0

        self._init_kv_prefetch()

        logger.info(
            "ErgoPrefixScheduler ACTIVE (window=%d, sort_waiting=%s, "
            "srpf_running=%s, cold_chunk_cap=%d, cold_threshold=%d, "
            "cold_min_decoders=%d, step_total_cap=%d, finish_steps=%d@%d, "
            "aging=%g tok/s, max_wait=%gs, prefill_defer=%gs(min_dec=%d,min_tok=%d), "
            "kv_prefetch=%d@reserve=%d)",
            self._paw_window,
            self._paw_sort_waiting,
            self._srpf_running,
            self._cold_chunk_cap,
            self._cold_threshold,
            self._cold_min_decoders,
            self._step_total_cap,
            self._finish_decode_steps,
            self._finish_decode_max_defer,
            self._paw_aging_tok_per_s,
            self._paw_max_wait_s,
            self._prefill_defer_max_s,
            self._prefill_defer_min_decoders,
            self._prefill_defer_min_tokens,
            self._kv_prefetch_n,
            self._kv_prefetch_reserve,
        )

    _KV_PREFETCH_LOG_INTERVAL_S = 60.0

    def _init_kv_prefetch(self) -> None:
        n = _env_int("TPU_SCHED_KV_PREFETCH_WAITING", 0)
        reserve = _env_int("TPU_SCHED_KV_PREFETCH_RESERVE_BLOCKS", 512)
        max_loads = _env_int("TPU_OFFLOAD_MAX_ASYNC_LOAD_REQS", 0)
        kv_transfer_cfg = getattr(
            getattr(self, "vllm_config", None), "kv_transfer_config", None
        )
        kv_role = getattr(kv_transfer_cfg, "kv_role", None)
        has_connector = (
            kv_transfer_cfg is not None
            or getattr(self, "connector", None) is not None
        )
        is_kv_consumer = has_connector and kv_role != "kv_producer"
        if n > 0 and not is_kv_consumer:
            logger.info(
                "TPU_SCHED_KV_PREFETCH_WAITING=%d ignored: no KV consumer/offload connector.",
                n,
            )
        self._kv_prefetch_n = max(n, 0) if is_kv_consumer else 0
        self._kv_prefetch_reserve = max(reserve, 0)
        self._max_async_load_reqs = max(max_loads, 0) if is_kv_consumer else 0
        self._kv_prefetch_cap: int | None = None
        self._kv_prefetch_in_waiting: bool = False
        self._kv_prefetch_cands: set[int] = set()
        self._kv_prefetch_before: set[int] = set()
        self._kv_prefetch_started: int = 0
        self._kv_prefetch_steps: int = 0
        self._kv_prefetch_held_skips: int = 0
        self._kv_prefetch_full_refusals: int = 0
        self._kv_load_cap_refusals: int = 0
        self._kv_prefetch_log_t: float = time.monotonic()
        if self._kv_prefetch_n or self._max_async_load_reqs:
            logger.info(
                "ErgoPrefixScheduler: KV offload admission controls ACTIVE "
                "(prefetch_max_held=%d, reserve_blocks=%d, max_async_loads=%d)",
                self._kv_prefetch_n,
                self._kv_prefetch_reserve,
                self._max_async_load_reqs,
            )

    def _kv_prefetch_at_cap(self) -> bool:
        cap = getattr(self, "_kv_prefetch_cap", None)
        if cap is None:
            return False
        num_running = len(self.running) + int(
            getattr(self, "num_waiting_for_streaming_input", 0) or 0
        )
        return num_running >= cap

    def _kv_prefetch_num_held(self) -> int:
        return sum(
            1
            for r in getattr(self, "_inflight_prefills", ())
            if r.status != RequestStatus.RUNNING
        )

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        if getattr(self, "_kv_prefetch_cap", None) is not None:
            self._kv_prefetch_in_waiting = True
            if self._kv_prefetch_at_cap():
                if self._holds_kv_blocks(request):
                    self._kv_prefetch_held_skips += 1
                    return False
                self._kv_prefetch_cands.add(id(request))
        return super()._handle_blocked_waiting_request(request)

    def _inflight_prefill_reserved_blocks(self) -> int:
        base_fn = getattr(super(), "_inflight_prefill_reserved_blocks", None)
        reserved = int(base_fn() or 0) if callable(base_fn) else 0
        max_loads = getattr(self, "_max_async_load_reqs", 0)
        if max_loads > 0:
            active_loads = sum(
                1
                for r in getattr(self, "_inflight_prefills", ())
                if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            )
            if active_loads >= max_loads:
                self._kv_load_cap_refusals = (
                    getattr(self, "_kv_load_cap_refusals", 0) + 1
                )
                return 1 << 30
        if (
            getattr(self, "_kv_prefetch_in_waiting", False)
            and self._kv_prefetch_at_cap()
        ):
            if self._kv_prefetch_num_held() >= self._kv_prefetch_n:
                self._kv_prefetch_full_refusals += 1
                return 1 << 30
            return reserved + self._kv_prefetch_reserve
        return reserved

    def _kv_prefetch_begin_step(self) -> bool:
        if not getattr(self, "_kv_prefetch_n", 0):
            return False
        if not hasattr(self, "max_num_active_reqs") or not hasattr(
            self, "_inflight_prefills"
        ):
            logger.warning(
                "ErgoPrefixScheduler: base Scheduler lacks max_num_active_reqs/"
                "_inflight_prefills; disabling TPU_SCHED_KV_PREFETCH_WAITING."
            )
            self._kv_prefetch_n = 0
            return False
        cap = int(self.max_num_active_reqs)
        num_running = len(self.running) + int(
            getattr(self, "num_waiting_for_streaming_input", 0) or 0
        )
        if num_running >= cap and (
            not self.waiting or self._kv_prefetch_num_held() >= self._kv_prefetch_n
        ):
            return False
        self._kv_prefetch_cap = cap
        self._kv_prefetch_in_waiting = False
        self._kv_prefetch_cands = set()
        self._kv_prefetch_before = {id(r) for r in self._inflight_prefills}
        self.max_num_active_reqs = cap + self._kv_prefetch_n
        return True

    def _kv_prefetch_end_step(self) -> None:
        cap = getattr(self, "_kv_prefetch_cap", None)
        if cap is None:
            return
        self.max_num_active_reqs = cap
        self._kv_prefetch_cap = None
        self._kv_prefetch_in_waiting = False
        self._kv_prefetch_steps += 1
        before = getattr(self, "_kv_prefetch_before", set())
        cands = self._kv_prefetch_cands
        self._kv_prefetch_started += sum(
            1
            for r in getattr(self, "_inflight_prefills", ())
            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and id(r) not in before
            and id(r) in cands
        )
        self._kv_prefetch_cands = set()
        self._kv_prefetch_before = set()
        if len(self.running) > cap:
            logger.error(
                "ErgoPrefixScheduler KV prefetch: running=%d exceeds "
                "max_num_active_reqs=%d; disabling TPU_SCHED_KV_PREFETCH_WAITING.",
                len(self.running),
                cap,
            )
            self._kv_prefetch_n = 0

    def _kv_prefetch_maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._kv_prefetch_log_t < self._KV_PREFETCH_LOG_INTERVAL_S:
            return
        self._kv_prefetch_log_t = now
        logger.info(
            "ergo-kv-prefetch telemetry: started_at_cap=%d lifted_steps=%d "
            "held_skips=%d full_refusals=%d held=%d running=%d waiting=%d",
            self._kv_prefetch_started,
            self._kv_prefetch_steps,
            self._kv_prefetch_held_skips,
            self._kv_prefetch_full_refusals,
            self._kv_prefetch_num_held(),
            len(self.running),
            len(getattr(self, "waiting", ()))
            + len(getattr(self, "kv_holding_waiting", ())),
        )

    def _get_block_size(self) -> int:
        cc = getattr(self, "cache_config", None)
        return max(1, int(getattr(cc, "block_size", 128) or 128))

    def _get_num_free_blocks(self) -> int | None:
        kvm = getattr(self, "kv_cache_manager", None)
        pool = getattr(kvm, "block_pool", None)
        fn = getattr(pool, "get_num_free_blocks", None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                return None
        return None

    def _prefix_warmth(self, request: Request) -> int:
        kvm = getattr(self, "kv_cache_manager", None)
        if kvm is None or not getattr(kvm, "enable_caching", False):
            return 0
        max_hit = request.get_max_cache_hit_length()
        if max_hit <= 0:
            return 0
        if request.num_computed_tokens > 0:
            return int(request.num_computed_tokens)
        try:
            result = kvm.coordinator.find_longest_cache_hit(
                request.block_hashes, max_hit
            )
            return int(result[1])
        except Exception:
            if not self._paw_scoring_broken:
                self._paw_scoring_broken = True
                logger.exception(
                    "ErgoPrefixScheduler: warmth lookup failed; falling back to 0."
                )
            return 0

    def _wait_seconds(self, request: Request, now: float) -> float:
        arr = getattr(request, "arrival_time", None)
        if arr is None or arr <= 0:
            return 0.0
        return max(0.0, now - float(arr))

    def _aged_tokens(self, raw_tokens: int, request: Request, now: float) -> float:
        if self._paw_aging_tok_per_s <= 0.0:
            return float(raw_tokens)
        wait_s = self._wait_seconds(request, now)
        return max(0.0, float(raw_tokens) - self._paw_aging_tok_per_s * wait_s)

    def _waiting_sort_key(
        self, request: Request, now: float, free_blocks: int | None = None
    ) -> tuple[int, int, float, float]:
        warmth = self._prefix_warmth(request)
        cold_tokens = max(int(request.num_tokens) - warmth, 0)
        wait_s = self._wait_seconds(request, now)
        if getattr(request, "num_preemptions", 0) > 0:
            tier = _TIER_PREEMPTED
        elif self._paw_max_wait_s > 0.0 and wait_s >= self._paw_max_wait_s:
            tier = _TIER_EXEMPT
        else:
            tier = _TIER_NORMAL
        fits_rank = 0
        if tier == _TIER_NORMAL and free_blocks is not None:
            needed_blocks = math.ceil(cold_tokens / self._get_block_size())
            if needed_blocks > free_blocks:
                fits_rank = 1
        aged = self._aged_tokens(cold_tokens, request, now)
        arr = float(getattr(request, "arrival_time", 0.0) or 0.0)
        return (fits_rank, tier, aged, arr)

    def _sort_or_promote_waiting(self, queue: RequestQueue, now: float) -> None:
        if self.policy != SchedulingPolicy.FCFS or len(queue) < 2:
            return
        fcfs = cast(FCFSRequestQueue, queue)
        free_blocks = self._get_num_free_blocks()
        if self._paw_sort_waiting:
            # Sort leading lookahead window in place (preserving tail order).
            n = min(len(fcfs), self._paw_window)
            head_items = [fcfs.pop_request() for _ in range(n)]
            head_items.sort(key=lambda r: self._waiting_sort_key(r, now, free_blocks))
            for r in reversed(head_items):
                fcfs.prepend_request(r)
        else:
            window = list(islice(fcfs, self._paw_window))
            scored = [(self._waiting_sort_key(r, now, free_blocks), r) for r in window]
            best_key, best = min(scored, key=lambda t: t[0])
            if best is not window[0] and best_key < scored[0][0]:
                fcfs.remove(best)
                fcfs.prepend_request(best)

    def schedule(self, throttle_prefills: bool = False):
        now = time.time()
        self._step_wall_time = now
        self._step_prefill_tokens_by_req = {}
        self._step_finish_decode_deferred = False

        # 1. Decoders first + aged SRPF among running prefills.
        decoding = [r for r in self.running if _is_decoding(r)]
        prefilling = [r for r in self.running if not _is_decoding(r)]
        if self._srpf_running and len(prefilling) > 1:
            prefilling.sort(
                key=lambda r: (
                    self._aged_tokens(_remaining_prefill_tokens(r), r, now),
                    float(getattr(r, "arrival_time", 0.0) or 0.0),
                )
            )
        if prefilling and (decoding or (self._srpf_running and len(prefilling) > 1)):
            self.running[:] = decoding + prefilling

        self._step_num_decoding = len(decoding)
        tokens_per_dec = 1 + max(int(getattr(self, "num_spec_tokens", 0) or 0), 0)
        self._step_decode_tokens = sum(
            max(
                getattr(r, "num_tokens_with_spec", 0)
                + getattr(r, "num_output_placeholders", 0)
                - getattr(r, "num_computed_tokens", 0),
                1,
            )
            for r in decoding
        )

        # 2. Near-finish decode detection.
        if self._finish_decode_steps > 0 and decoding:
            finish_thresh = self._finish_decode_steps * tokens_per_dec
            self._step_has_near_finish_decoder = any(
                (rem := _remaining_output_tokens(r)) is not None
                and 1 <= rem <= finish_thresh
                for r in decoding
            )
        else:
            self._step_has_near_finish_decoder = False
        if not self._step_has_near_finish_decoder:
            self._finish_decode_defer_streak = 0

        # 3. Prefix-warmest ordering on both kv_holding_waiting and waiting.
        if not throttle_prefills:
            kv_holding = getattr(self, "kv_holding_waiting", None)
            if kv_holding:
                self._sort_or_promote_waiting(kv_holding, now)
            waiting = getattr(self, "waiting", None)
            if waiting and waiting is not kv_holding:
                self._sort_or_promote_waiting(waiting, now)

        # 4. Optional waiting-queue KV prefetch past a full running set.
        if getattr(self, "_kv_prefetch_n", 0):
            try:
                self._kv_prefetch_begin_step()
            except Exception:
                logger.exception(
                    "ErgoPrefixScheduler: KV prefetch setup failed; disabling "
                    "TPU_SCHED_KV_PREFETCH_WAITING."
                )
                self._kv_prefetch_n = 0
                self._kv_prefetch_end_step()

        try:
            out = super().schedule(throttle_prefills)
        finally:
            if getattr(self, "_kv_prefetch_cap", None) is not None:
                self._kv_prefetch_end_step()
            if getattr(self, "_kv_prefetch_n", 0):
                self._kv_prefetch_maybe_log()

        if self._step_finish_decode_deferred:
            self._finish_decode_defer_streak += 1
        else:
            self._finish_decode_defer_streak = 0
        self._paw_steps += 1
        return out

    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        if (
            getattr(self, "_kv_prefetch_in_waiting", False)
            and self._kv_prefetch_at_cap()
        ):
            # KV prefetch: this waiting request would join ``running`` without
            # an async load past the running-set cap; returning 0 stops the loop.
            return 0
        capped = self._cap_prefill_tokens(
            request, num_computed_tokens, num_new_tokens
        )
        if capped <= 0:
            return 0
        reserved = super()._reserve_prefill_lookahead(
            request, num_computed_tokens, capped
        )
        if reserved > 0 and not _is_decoding(request):
            self._step_prefill_tokens_by_req[id(request)] = reserved
        return reserved

    def _cap_prefill_tokens(
        self,
        request: Request,
        start_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        if num_new_tokens <= 0 or _is_decoding(request):
            return num_new_tokens
        prefill_end = max(
            int(getattr(request, "num_prompt_tokens", 0) or 0),
            int(getattr(request, "num_tokens", 0) or 0) - 1,
        )
        rem = prefill_end - start_computed_tokens
        if rem <= 0:
            return num_new_tokens

        prior_prefill = sum(
            v for k, v in self._step_prefill_tokens_by_req.items() if k != id(request)
        )
        has_prior_prefill = prior_prefill > 0
        already_scheduled = self._step_decode_tokens + prior_prefill
        block_size = self._get_block_size()

        # SLA-budgeted decode-first gate (#601/#602): emit pure-decode steps
        # while active decoders exist and this prefill is still well inside
        # its TTFT SLA budget (wait_s < PREFILL_DEFER_MAX_S).
        wait_s = self._wait_seconds(request, self._step_wall_time)
        if (
            getattr(self, "_prefill_defer_max_s", 0.0) > 0.0
            and self._step_num_decoding >= getattr(self, "_prefill_defer_min_decoders", 1)
            and getattr(request, "num_preemptions", 0) == 0
            and wait_s < self._prefill_defer_max_s
            and max(num_new_tokens, rem) >= getattr(self, "_prefill_defer_min_tokens", 256)
        ):
            self._prefill_defer_count = getattr(self, "_prefill_defer_count", 0) + 1
            return 0

        # Near-finish decode protection: briefly defer large prefills so
        # decoders within a few steps of max_tokens can free KV immediately.
        if (
            self._finish_decode_steps > 0
            and self._step_has_near_finish_decoder
            and self._finish_decode_defer_streak < self._finish_decode_max_defer
            and max(prior_prefill + num_new_tokens, rem)
            >= self._finish_decode_min_tokens
        ):
            self._step_finish_decode_deferred = True
            return 0

        # Multi-prefill step total cap at high decoder concurrency.
        if (
            self._step_total_cap > 0
            and has_prior_prefill
            and self._step_num_decoding >= self._cold_min_decoders
        ):
            rem_step = self._step_total_cap - already_scheduled
            if rem_step <= 0 or (
                rem_step < block_size
                and (start_computed_tokens + rem_step) < prefill_end
            ):
                return 0
            num_new_tokens = min(num_new_tokens, rem_step)

        # Single cold-prefill chunk cap when enough decoders are active.
        exempt = self._paw_max_wait_s > 0.0 and wait_s >= self._paw_max_wait_s
        if (
            not exempt
            and self._cold_chunk_cap > 0
            and self._step_num_decoding >= self._cold_min_decoders
            and (rem >= self._cold_threshold or num_new_tokens > self._cold_chunk_cap)
        ):
            allowed = self._cold_chunk_cap - already_scheduled
            # With block_size=512 (HND / Raiden), never starve the first prefill
            # in a step down to 0 tokens when 1 block fits within step_total_cap.
            if not has_prior_prefill and allowed < block_size:
                step_cap = (
                    self._step_total_cap
                    if self._step_total_cap > 0
                    else already_scheduled + num_new_tokens
                )
                if already_scheduled + block_size <= step_cap:
                    allowed = block_size
            if allowed <= 0:
                return 0
            # Align partial chunks down to block_size when not finishing prompt.
            if start_computed_tokens + allowed < prefill_end:
                allowed = (allowed // block_size) * block_size
                if allowed <= 0:
                    return 0
            num_new_tokens = min(num_new_tokens, allowed)

        return num_new_tokens
