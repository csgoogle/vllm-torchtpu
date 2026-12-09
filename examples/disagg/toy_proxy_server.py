# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

import argparse
import asyncio
import codecs
import hashlib
import itertools
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class _ProxyLatencyTracker:
    """Small running latency summary for the proxy path."""

    def __init__(self, log_interval_s: float):
        self._log_interval_s = log_interval_s
        self._lock = threading.Lock()
        self._stats: dict[str, list[float]] = {}
        self._next_log = time.monotonic() + log_interval_s

    def record(self, phase: str, ms: float) -> None:
        if self._log_interval_s <= 0:
            return
        msg: str | None = None
        with self._lock:
            stat = self._stats.setdefault(phase, [0.0, 0.0, ms, ms])
            stat[0] += 1.0
            stat[1] += ms
            stat[2] = min(stat[2], ms)
            stat[3] = max(stat[3], ms)

            now = time.monotonic()
            if now >= self._next_log:
                self._next_log = now + self._log_interval_s
                parts = []
                for key in sorted(self._stats):
                    n, total, min_ms, max_ms = self._stats[key]
                    parts.append(
                        f"{key}: n={int(n)} avg={total / n:.2f}ms "
                        f"min={min_ms:.2f}ms max={max_ms:.2f}ms"
                    )
                msg = f"PERF PROXY latency summary | {' | '.join(parts)}"
        if msg is not None:
            print(msg, flush=True)
            logger.info(msg)


def _proxy_latency_interval() -> float:
    val = os.getenv("PROXY_LATENCY_LOG_INTERVAL", "30")
    try:
        return float(val)
    except ValueError:
        return 30.0


_PROXY_LATENCY = _ProxyLatencyTracker(_proxy_latency_interval())


class _DecodeRouter:
    """Picks a decode instance once a request's prefill returns.

    round_robin cycles through the instances. least_loaded picks the one with
    the fewest requests in flight through this proxy, ties round robin.
    sticky_session pins each session/prompt-prefix key to a decode replica
    (picking least_loaded on first sight, bounded LRU) so multi-turn agentic
    sessions hit decode-side prefix caches under TPU_RAIDEN_PREFIX_AWARE_LOAD.
    The counts change only on the event loop, so no lock is needed.
    """

    _MAX_SESSIONS = 16384

    def __init__(
        self,
        num_decodes: int,
        policy: str,
        log_interval_s: float,
        role: str = "decode",
        spill_ratio: float = 0.0,
    ):
        self.role = role
        self.policy = policy
        self.spill_ratio = spill_ratio
        self.inflight = [0] * num_decodes
        self.dispatched = [0] * num_decodes
        self._pinned = [0] * num_decodes
        self._cycle = itertools.cycle(range(num_decodes))
        self._session_map: OrderedDict[str, int] = OrderedDict()
        self._session_hits = 0
        self._session_misses = 0
        self._spills = 0
        self._log_interval_s = log_interval_s
        self._next_log = time.monotonic() + log_interval_s
        self.extra_stats = ""

    def _pick_least_loaded(self, balance_pinned: bool = False) -> int:
        if balance_pinned:
            low = min(
                (self.inflight[i], self._pinned[i])
                for i in range(len(self.inflight))
            )
            for _ in range(len(self.inflight)):
                idx = next(self._cycle)
                if (self.inflight[idx], self._pinned[idx]) == low:
                    return idx
            return 0
        low = min(self.inflight)
        # Some index holds the minimum, so this stops within one lap.
        for _ in range(len(self.inflight)):
            idx = next(self._cycle)
            if self.inflight[idx] == low:
                return idx
        return 0

    def peek(self, session_key: str | None) -> int | None:
        """The decode replica a sticky session is pinned to, without
        counting a dispatch, or None."""
        if self.policy != "sticky_session" or not session_key:
            return None
        return self._session_map.get(session_key)

    def acquire(self, session_key: str | None = None) -> int:
        if self.policy == "sticky_session":
            if session_key and session_key in self._session_map:
                idx = self._session_map[session_key]
                self._session_map.move_to_end(session_key)
                if self.spill_ratio > 0 and len(self.inflight) > 1:
                    mean_inf = sum(self.inflight) / len(self.inflight)
                    if (
                        self.inflight[idx] >= max(4, self.spill_ratio * mean_inf)
                        and min(self.inflight) < self.inflight[idx]
                    ):
                        idx = self._pick_least_loaded()
                        self._spills += 1
                    else:
                        self._session_hits += 1
                else:
                    self._session_hits += 1
            else:
                idx = self._pick_least_loaded(balance_pinned=True)
                if session_key:
                    self._session_map[session_key] = idx
                    self._pinned[idx] += 1
                    if len(self._session_map) > self._MAX_SESSIONS:
                        _, evicted = self._session_map.popitem(last=False)
                        self._pinned[evicted] = max(0, self._pinned[evicted] - 1)
                    self._session_misses += 1
        elif self.policy == "least_loaded":
            idx = self._pick_least_loaded()
        else:
            idx = next(self._cycle)
        self.inflight[idx] += 1
        self.dispatched[idx] += 1
        self._maybe_log()
        return idx

    def release(self, idx: int) -> None:
        self.inflight[idx] -= 1

    def _maybe_log(self) -> None:
        if self._log_interval_s <= 0:
            return
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + self._log_interval_s
            sticky_info = (
                f" sticky_hits={self._session_hits} sticky_misses={self._session_misses}"
                + (f" spills={self._spills}" if self._spills else "")
                if self.policy == "sticky_session"
                else ""
            )
            print(
                f"PERF PROXY {self.role}_routing policy={self.policy} "
                f"dispatched={self.dispatched} inflight={self.inflight}"
                f"{sticky_info}{self.extra_stats}",
                flush=True,
            )


def _extract_decode_session_key(
    headers: Any, req_data: dict[str, Any]
) -> str | None:
    """Derive a stable session/prefix routing key for sticky decode routing."""
    for header in ("x-dynamo-session-id", "x-session-id", "x-conversation-id"):
        val = headers.get(header)
        if val:
            return f"hdr:{val}"
    for field in ("session_id", "user"):
        val = req_data.get(field)
        if isinstance(val, str) and val:
            return f"body:{val}"
    prompt = req_data.get("prompt")
    if isinstance(prompt, list) and prompt:
        prefix = prompt[:1024]
        digest = hashlib.blake2b(
            json.dumps(prefix, separators=(",", ":")).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        return f"tok:{digest}"
    if isinstance(prompt, str) and prompt:
        digest = hashlib.blake2b(
            prompt[:2048].encode("utf-8", errors="ignore"),
            digest_size=8,
        ).hexdigest()
        return f"str:{digest}"
    messages = req_data.get("messages")
    if isinstance(messages, list) and messages:
        prefix_msgs = messages[:2]
        digest = hashlib.blake2b(
            json.dumps(prefix_msgs, sort_keys=True, separators=(",", ":")).encode(
                "utf-8", errors="ignore"
            ),
            digest_size=8,
        ).hexdigest()
        return f"msg:{digest}"
    return None


# Request fields besides the prompt that change the rendered prompt; part of
# the prefix fingerprint so a change to any of them never counts as a
# continuation.
_RENDER_KEYS = (
    "model",
    "tools",
    "functions",
    "documents",
    "chat_template",
    "chat_template_kwargs",
    "add_generation_prompt",
    "continue_final_message",
    "add_special_tokens",
)


def _prompt_items(req_data: dict[str, Any]) -> tuple[str, Any] | None:
    messages = req_data.get("messages")
    if isinstance(messages, list) and messages:
        return "msg", messages
    prompt = req_data.get("prompt")
    if isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt):
        return "tok", prompt
    if isinstance(prompt, str) and prompt:
        return "str", prompt
    return None


def _prefix_digest(req_data: dict[str, Any], kind: str, items: Any, k: int) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(
        json.dumps(
            {key: req_data.get(key) for key in _RENDER_KEYS},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8", errors="ignore")
    )
    h.update(kind.encode())
    if kind == "str":
        h.update(items[:k].encode("utf-8", errors="ignore"))
    else:
        h.update(
            json.dumps(
                items[:k], sort_keys=True, separators=(",", ":"), default=str
            ).encode("utf-8", errors="ignore")
        )
    return h.hexdigest()


class _DirectDecodeTracker:
    """Conditional disaggregation: skip the prefill hop for short continuations.

    For a sticky session whose previous request went to decode replica d, a
    new request that extends that request's prompt exactly (same render
    fields, same leading messages / prompt prefix) by at most the configured
    delta is sent straight to d with no kv_transfer_params. d prefills the
    delta itself on top of its local prefix cache, which already holds the
    previous prompt and its own generated tokens; the prefill replica would
    otherwise re-prefill those generated tokens every turn.

    Routing only: a decode engine serves a request without kv_transfer_params
    as an ordinary local prefill (the Raiden consumer hooks no-op), and its
    prefix cache matches by token hash, so a wrong guess costs a longer local
    prefill on d, never a wrong result. The assistant reply right after the
    previous prompt is not counted in the delta: d generated it.
    """

    _MAX_SESSIONS = 16384

    def __init__(
        self,
        max_delta_chars: int,
        max_delta_tokens: int,
        min_hit: float = 0.8,
        align_tokens: int = 0,
        swa_tokens: int = 512,
        d_kv_budget_tokens: int = 0,
        transfer_offset: int = 1,
    ):
        self.max_delta_chars = max(0, int(max_delta_chars))
        self.max_delta_tokens = max(0, int(max_delta_tokens))
        self.min_hit = float(min_hit)
        self.align_tokens = max(0, int(align_tokens))
        self.swa_tokens = max(1, int(swa_tokens))
        self.d_kv_budget_tokens = max(0, int(d_kv_budget_tokens))
        # Prompt tokens the producer leaves for D (TPU_RAIDEN_HANDOFF_TRUNCATE_TOKENS).
        self.transfer_offset = max(1, int(transfer_offset))
        # decode idx -> LRU of session -> tokens of its last turn there.
        self._resident: dict[int, OrderedDict[str, int]] = {}
        self.evicted = 0
        self._map: OrderedDict[str, tuple[str, int, str, int]] = OrderedDict()
        # Per session: will the decode replica's prefix cache cover the
        # previous turn? False after a misaligned P->D turn or a low-hit direct
        # turn; True after an aligned P->D turn or a good direct turn.
        self._aligned: OrderedDict[str, bool] = OrderedDict()
        self.direct_hits = 0
        self.pd_routes = 0
        self.prefix_misses = 0
        self.over_threshold = 0
        self.misaligned = 0
        self.low_hit = 0
        self.direct_prompt_tokens = 0
        self.direct_cached_tokens = 0

    @property
    def enabled(self) -> bool:
        return self.max_delta_chars > 0 or self.max_delta_tokens > 0

    def pd_turn_aligned(self, prompt_tokens: int) -> bool:
        """Whether a prefill->decode turn of ``prompt_tokens`` leaves the
        decode replica a prefix-cache hit for a continuation.

        The producer transfers ``e = prompt_tokens - 1`` tokens and only the
        sliding-window pages covering its last ``swa_tokens - 1`` tokens. The
        decode replica's hit is ``align_tokens``-aligned (lcm of its group
        block sizes, e.g. 1024 with DCP=2 and 512-token pages); a hit at
        ``L = e // align * align`` needs the window page ending at L, which the
        transfer only carried when ``e % align <= swa_tokens - 2``. Otherwise
        no aligned hit exists below e and the decode replica would re-prefill
        the whole prompt (measured: cached_tokens=0 at e % 1024 = 759, 941;
        99.4-99.8% at 53, 428).
        """
        if self.align_tokens <= 0:
            return True
        return (
            int(prompt_tokens) - self.transfer_offset
        ) % self.align_tokens <= self.swa_tokens - 2

    def _set_aligned(self, session_key: str, value: bool) -> None:
        self._aligned[session_key] = value
        self._aligned.move_to_end(session_key)
        if len(self._aligned) > self._MAX_SESSIONS:
            self._aligned.popitem(last=False)

    def observe_usage(
        self,
        session_key: str | None,
        direct: bool,
        prompt_tokens: int | None,
        cached_tokens: int | None,
        decode_idx: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        """Feed back a finished request's usage (from the decode stream)."""
        if not self.enabled or not session_key or not prompt_tokens:
            return
        if decode_idx is not None:
            lru = self._resident.setdefault(decode_idx, OrderedDict())
            lru[session_key] = int(prompt_tokens) + int(completion_tokens or 0)
            lru.move_to_end(session_key)
            if len(lru) > self._MAX_SESSIONS:
                lru.popitem(last=False)
        if not direct:
            if self.align_tokens > 0:
                self._set_aligned(session_key, self.pd_turn_aligned(prompt_tokens))
            return
        if cached_tokens is None:
            return
        self.direct_prompt_tokens += int(prompt_tokens)
        self.direct_cached_tokens += int(cached_tokens)
        good = cached_tokens >= self.min_hit * prompt_tokens
        if not good:
            self.low_hit += 1
        # A direct turn computed its own tail on the decode replica, so a
        # good hit chains into the next continuation.
        self._set_aligned(session_key, good)

    def resident(self, session_key: str, decode_idx: int) -> bool:
        """Whether the session's last turn is likely still in the decode
        replica's prefix cache: an LRU model of that replica's KV, charging
        each session its last turn's prompt + completion tokens (shared
        prefixes make this conservative). Unknown sessions are not resident.
        """
        if self.d_kv_budget_tokens <= 0:
            return True
        lru = self._resident.get(decode_idx)
        if not lru or session_key not in lru:
            return False
        used = 0
        for key in reversed(lru):
            used += lru[key]
            if used > self.d_kv_budget_tokens:
                return False
            if key == session_key:
                return True
        return False

    def match(
        self, session_key: str | None, req_data: dict[str, Any], pinned: int | None
    ) -> int | None:
        """The decode replica to send this request to directly, or None to go
        through prefill."""
        if not self.enabled or not session_key or pinned is None:
            return None
        entry = self._map.get(session_key)
        found = _prompt_items(req_data)
        if entry is None or found is None:
            return None
        kind, items = found
        prev_kind, prev_len, prev_digest, prev_decode = entry
        if (
            kind != prev_kind
            or prev_decode != pinned
            or len(items) <= prev_len
            or _prefix_digest(req_data, kind, items, prev_len) != prev_digest
        ):
            self.prefix_misses += 1
            return None
        if kind == "msg":
            delta = items[prev_len:]
            if delta and isinstance(delta[0], dict) and delta[0].get("role") == "assistant":
                delta = delta[1:]
            size = len(json.dumps(delta, separators=(",", ":"), default=str))
            limit = self.max_delta_chars
        elif kind == "str":
            size, limit = len(items) - prev_len, self.max_delta_chars
        else:
            size, limit = len(items) - prev_len, self.max_delta_tokens
        if limit <= 0 or size > limit:
            self.over_threshold += 1
            return None
        aligned = self._aligned.get(session_key)
        if aligned is False or (self.align_tokens > 0 and aligned is not True):
            self.misaligned += 1
            return None
        if not self.resident(session_key, pinned):
            self.evicted += 1
            return None
        return pinned

    def record(
        self, session_key: str | None, req_data: dict[str, Any], decode_idx: int
    ) -> None:
        if not self.enabled or not session_key:
            return
        found = _prompt_items(req_data)
        if found is None:
            self._map.pop(session_key, None)
            return
        kind, items = found
        self._map[session_key] = (
            kind,
            len(items),
            _prefix_digest(req_data, kind, items, len(items)),
            decode_idx,
        )
        self._map.move_to_end(session_key)
        if len(self._map) > self._MAX_SESSIONS:
            self._map.popitem(last=False)
        # The turn now in flight keeps its KV hot on that replica.
        lru = self._resident.get(decode_idx)
        if lru is not None and session_key in lru:
            lru.move_to_end(session_key)

    def stats(self) -> str:
        hit = (
            self.direct_cached_tokens / self.direct_prompt_tokens
            if self.direct_prompt_tokens
            else float("nan")
        )
        return (
            f" direct_decode_hits={self.direct_hits} pd_routes={self.pd_routes}"
            f" direct_prefix_misses={self.prefix_misses}"
            f" direct_over_threshold={self.over_threshold}"
            f" direct_misaligned={self.misaligned}"
            f" direct_evicted={self.evicted}"
            f" direct_low_hit={self.low_hit} direct_d_hit_rate={hit:.4f}"
        )


_USAGE_PROMPT_RE = re.compile(rb'"prompt_tokens"\s*:\s*(\d+)')
_USAGE_CACHED_RE = re.compile(rb'"cached_tokens"\s*:\s*(\d+)')
_USAGE_COMPLETION_RE = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')


def _parse_completion_tokens(tail: bytes) -> int | None:
    idx = tail.rfind(b'"usage"')
    if idx < 0:
        return None
    m = _USAGE_COMPLETION_RE.search(tail[idx:])
    return int(m.group(1)) if m else None


def _parse_usage(tail: bytes) -> tuple[int | None, int | None]:
    """(prompt_tokens, cached_tokens) from the last usage object in ``tail``."""
    idx = tail.rfind(b'"usage"')
    if idx < 0:
        return None, None
    seg = tail[idx:]
    p = _USAGE_PROMPT_RE.search(seg)
    c = _USAGE_CACHED_RE.search(seg)
    return (int(p.group(1)) if p else None), (int(c.group(1)) if c else None)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# Retries here are deliberately limited to failures that provably occur before
# any request byte is written to the socket, so the backend holds no state for
# the request and a replay is indistinguishable from a first attempt:
#   ConnectError   - the TCP/TLS connection was never established.
#   ConnectTimeout - timed out establishing that connection.
#   PoolTimeout    - timed out waiting for a free slot in the local pool, so we
#                    never even got a socket to write to.
# ConnectTimeout and PoolTimeout subclass TimeoutException, *not* ConnectError,
# so they have to be named explicitly.
#
# Anything that fails *after* the request hits the wire (ReadError, WriteError,
# ReadTimeout, 5xx) must NOT be retried from this proxy: vLLM derives its
# internal request id straight from the X-Request-Id header we send, so a
# replay is seen by the engine as the same request arriving twice. That trips
# `assert existing.streaming_queue is not None, "duplicate request id"` in
# Scheduler.add_request, which raises inside the engine loop and takes down the
# whole EngineCore rather than failing the single request. On the decode hop it
# additionally collides with the Raiden Stage-3 KV registration keyed by the
# same id. Recovering those cases requires re-running prefill under a fresh
# request id to mint a new KV uuid, which has to happen at the request-flow
# level (see _handle_completions), not inside a per-hop wrapper.
_PRE_SEND_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_MAX_ATTEMPTS = max(1, _env_int("PROXY_MAX_ATTEMPTS", 5))
_RETRY_BASE_DELAY_S = _env_float("PROXY_RETRY_BASE_DELAY_S", 0.5)


def _log_unsafe_transport_failure(
    phase: str, request_id: str, exc: Exception, detail: str = ""
) -> None:
    """Flag a failure that cannot be retried safely at this layer."""
    msg = (
        f"[UNSAFE-{phase}] req_id={request_id} failed after the request "
        f"was already sent: {exc!r}. Not retrying: the server may have "
        f"admitted this request, and replaying it with the same "
        f"X-Request-Id would collide with the in-flight vLLM request id "
        f"(and the Raiden KV registration on the decode hop). Recovery "
        f"needs a fresh request id + new KV uuid and must be handled at "
        f"the request-flow level, not in this per-hop retry wrapper."
    )
    if detail:
        msg = f"{msg} {detail}"
    print(msg, flush=True)
    logger.error(msg)


async def _backoff_before_retry(
    attempt: int, phase: str, request_id: str, exc: Exception
) -> None:
    delay = _RETRY_BASE_DELAY_S * (2**attempt)
    msg = (
        f"[RETRY-{phase}] attempt {attempt + 1}/{_MAX_ATTEMPTS} "
        f"failed for req_id={request_id}: {exc!r}, "
        f"retrying in {delay:.1f}s"
    )
    print(msg, flush=True)
    logger.warning(msg)
    await asyncio.sleep(delay)


async def _post_with_retries(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    headers: dict,
    request_id: str,
    phase: str,
):
    """POST to a backend, retrying only connection-establishment failures."""
    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = await client_info["client"].post(
                endpoint, json=req_data, headers=headers
            )
            response.raise_for_status()
            return response
        except _PRE_SEND_ERRORS as e:
            if attempt == _MAX_ATTEMPTS - 1:
                raise
            await _backoff_before_retry(attempt, phase, request_id, e)
        except httpx.HTTPStatusError as e:
            if e.response.status_code >= 500:
                _log_unsafe_transport_failure(phase, request_id, e)
            raise
        except httpx.TransportError as e:
            _log_unsafe_transport_failure(phase, request_id, e)
            raise


def _render_endpoint_for_api(api: str) -> str | None:
    # Upstream vLLM does not expose a /render endpoint; tokenization occurs
    # directly within the prefill engine.
    return None


def _token_ids_from_completion_render(rendered: Any) -> list[int] | list[list[int]]:
    if not isinstance(rendered, list) or not rendered:
        raise ValueError("Completion render response must be a non-empty list")

    prompts: list[list[int]] = []
    for item in rendered:
        if not isinstance(item, dict):
            raise ValueError("Completion render item must be an object")
        token_ids = item.get("token_ids")
        if not isinstance(token_ids, list) or not all(
            type(token_id) is int and token_id >= 0 for token_id in token_ids
        ):
            raise ValueError("Completion render item must contain token_ids")
        prompts.append(token_ids)

    return prompts[0] if len(prompts) == 1 else prompts


def _replace_prompt_with_rendered_token_ids(req_data: dict, rendered: Any) -> dict:
    req_data = req_data.copy()
    req_data["prompt"] = _token_ids_from_completion_render(rendered)
    req_data.pop("prompt_embeds", None)
    return req_data


def _json_escape_non_ascii(text: str) -> bytes:
    """Encode text as ASCII bytes while preserving JSON string semantics."""
    if text.isascii():
        return text.encode("ascii")

    parts = []
    for char in text:
        codepoint = ord(char)
        if codepoint < 128:
            parts.append(char)
        elif codepoint <= 0xFFFF:
            parts.append(f"\\u{codepoint:04x}")
        else:
            codepoint -= 0x10000
            high_surrogate = 0xD800 + (codepoint >> 10)
            low_surrogate = 0xDC00 + (codepoint & 0x3FF)
            parts.append(f"\\u{high_surrogate:04x}\\u{low_surrogate:04x}")
    return "".join(parts).encode("ascii")


class _AsciiSafeStreamEncoder:
    """Converts UTF-8 stream chunks to ASCII-only JSON-compatible chunks."""

    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8")()

    def encode(self, chunk: bytes = b"", *, final: bool = False) -> bytes:
        text = self._decoder.decode(chunk, final=final)
        if not text:
            return b""
        return _json_escape_non_ascii(text)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    """
    # Startup: Initialize client pools for prefiller and decoder services
    app.state.prefill_clients = []
    app.state.decode_clients = []

    # keepalive_expiry must stay *below* the backend's keep-alive timeout,
    # otherwise the pool hands out sockets the server has already reaped and
    # the next request dies with ReadError/RemoteProtocolError -- which we
    # cannot retry safely (see _PRE_SEND_ERRORS above). vLLM runs uvicorn with
    # timeout_keep_alive=VLLM_HTTP_TIMEOUT_KEEP_ALIVE, default 5s, and httpx's
    # own default expiry is also 5.0, so out of the box the two race exactly.
    # 4.0 buys a second of margin; raise VLLM_HTTP_TIMEOUT_KEEP_ALIVE on the
    # backends if you want longer-lived connections.
    keepalive_expiry = _env_float("PROXY_KEEPALIVE_EXPIRY_S", 4.0)
    limits = httpx.Limits(
        max_connections=None,
        max_keepalive_connections=None,
        keepalive_expiry=keepalive_expiry,
    )

    # Create prefill clients
    for i, (host, port) in enumerate(global_args.prefiller_instances):
        prefiller_base_url = f"http://{host}:{port}"
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None, base_url=prefiller_base_url, limits=limits
                ),
                "host": host,
                "port": port,
                "id": i,
            }
        )

    # Create decode clients
    for i, (host, port) in enumerate(global_args.decoder_instances):
        decoder_base_url = f"http://{host}:{port}"
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None, base_url=decoder_base_url, limits=limits
                ),
                "host": host,
                "port": port,
                "id": i,
            }
        )

    # Initialize round-robin iterators and session-aware routers
    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.prefill_router = _DecodeRouter(
        len(app.state.prefill_clients),
        global_args.prefill_routing,
        _proxy_latency_interval(),
        role="prefill",
        spill_ratio=global_args.prefill_sticky_spill_ratio,
    )
    app.state.decode_router = _DecodeRouter(
        len(app.state.decode_clients),
        global_args.decode_routing,
        _proxy_latency_interval(),
        role="decode",
    )
    app.state.direct_tracker = _DirectDecodeTracker(
        global_args.direct_decode_max_delta_chars,
        global_args.direct_decode_max_delta_tokens,
        global_args.direct_decode_min_hit,
        global_args.direct_decode_align_tokens,
        global_args.direct_decode_swa_tokens,
        global_args.direct_decode_d_kv_budget_tokens,
        global_args.direct_decode_transfer_offset,
    )
    if app.state.direct_tracker.enabled and global_args.decode_routing != (
        "sticky_session"
    ):
        raise ValueError("--direct-decode-max-delta-* needs --decode-routing sticky_session")
    k = int(global_args.max_inflight_per_decode)
    app.state.decode_slots = (
        [asyncio.Semaphore(k) for _ in app.state.decode_clients] if k > 0 else None
    )

    print(
        f"Initialized {len(app.state.prefill_clients)} prefill clients "
        f"and {len(app.state.decode_clients)} decode clients "
        f"(prefill routing: {global_args.prefill_routing}"
        f" spill_ratio={global_args.prefill_sticky_spill_ratio}, "
        f"decode routing: {global_args.decode_routing}, direct decode: "
        f"max_delta_chars={global_args.direct_decode_max_delta_chars} "
        f"max_delta_tokens={global_args.direct_decode_max_delta_tokens})."
    )

    yield

    # Shutdown: Close all clients
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()

    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


# Update FastAPI app initialization to use lifespan
app = FastAPI(lifespan=lifespan)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")

    # For prefiller instances
    parser.add_argument(
        "--prefiller-hosts",
        "--prefiller-host",
        type=str,
        nargs="+",
        default=["localhost"],
    )
    parser.add_argument(
        "--prefiller-ports", "--prefiller-port", type=int, nargs="+", default=[8400]
    )

    # For decoder instances
    parser.add_argument(
        "--decoder-hosts", "--decoder-host", type=str, nargs="+", default=["localhost"]
    )
    parser.add_argument(
        "--decoder-ports", "--decoder-port", type=int, nargs="+", default=[9400]
    )
    parser.add_argument(
        "--prefill-routing",
        choices=["round_robin", "least_loaded", "sticky_session"],
        default=os.getenv("PROXY_PREFILL_ROUTING", "round_robin"),
        help="How a request picks its prefill instance: round_robin (default), "
        "least_loaded, or sticky_session (pin session/prompt-prefix key to "
        "one prefill replica to preserve multi-turn prefix-cache locality).",
    )
    parser.add_argument(
        "--prefill-sticky-spill-ratio",
        type=float,
        default=_env_float("PROXY_PREFILL_STICKY_SPILL_RATIO", 0.0),
        help="When --prefill-routing sticky_session is enabled and >0, spill a "
        "request to the least-loaded prefiller if its home prefiller has "
        "inflight >= max(4, ratio * mean_inflight). 0 disables spilling.",
    )
    parser.add_argument(
        "--decode-routing",
        choices=["round_robin", "least_loaded", "sticky_session"],
        default=os.getenv("PROXY_DECODE_ROUTING", "round_robin"),
        help="How a request picks its decode instance once prefill returns: "
        "round_robin, least_loaded (fewest requests in flight here), or "
        "sticky_session (pin session/prompt-prefix key to one decode replica).",
    )
    parser.add_argument(
        "--direct-decode-max-delta-chars",
        type=int,
        default=_env_int("PROXY_DIRECT_DECODE_MAX_DELTA_CHARS", 0),
        help="Conditional disaggregation (needs sticky_session; 0 = off): send "
        "a request straight to its session's decode replica, skipping prefill, "
        "when it extends that session's previous prompt exactly by at most this "
        "many serialized characters (messages / string prompts; the assistant "
        "reply the decode replica generated is not counted).",
    )
    parser.add_argument(
        "--direct-decode-max-delta-tokens",
        type=int,
        default=_env_int("PROXY_DIRECT_DECODE_MAX_DELTA_TOKENS", 0),
        help="As --direct-decode-max-delta-chars, for token-id prompts.",
    )
    parser.add_argument(
        "--direct-decode-min-hit",
        type=float,
        default=_env_float("PROXY_DIRECT_DECODE_MIN_HIT", 0.8),
        help="A session whose direct turn reports usage cached_tokens below "
        "this fraction of prompt_tokens goes back to prefill->decode.",
    )
    parser.add_argument(
        "--direct-decode-align-tokens",
        type=int,
        default=_env_int("PROXY_DIRECT_DECODE_ALIGN_TOKENS", 1024),
        help="Decode replica prefix-cache hit alignment (lcm of its KV group "
        "block sizes: 1024 for 512-token pages with DCP=2). After a "
        "prefill->decode turn, direct routing stays off unless "
        "(prompt_tokens - 1) %% align <= swa_tokens - 2, i.e. the transferred "
        "sliding-window pages cover an aligned hit. 0 disables the check.",
    )
    parser.add_argument(
        "--direct-decode-swa-tokens",
        type=int,
        default=_env_int("PROXY_DIRECT_DECODE_SWA_TOKENS", 512),
        help="Smallest sliding window (tokens) among the decode replica's "
        "KV groups, for --direct-decode-align-tokens.",
    )
    parser.add_argument(
        "--direct-decode-transfer-offset",
        type=int,
        default=_env_int("PROXY_DIRECT_DECODE_TRANSFER_OFFSET", 1),
        help="Prompt tokens the prefill replica leaves for the decode replica "
        "(match TPU_RAIDEN_HANDOFF_TRUNCATE_TOKENS on P); the transfer extent "
        "is prompt_tokens - offset, for --direct-decode-align-tokens.",
    )
    parser.add_argument(
        "--max-inflight-per-decode",
        type=int,
        default=_env_int("PROXY_MAX_INFLIGHT_PER_DECODE", 0),
        help="Admit at most K requests per decode replica (0 = unlimited): a "
        "request picks its decode replica, then waits for one of its K slots "
        "before the prefill hop and holds it until its stream ends; the "
        "proxy-side analogue of decode --max-num-seqs=K.",
    )
    parser.add_argument(
        "--direct-decode-d-kv-budget-tokens",
        type=int,
        default=_env_int("PROXY_DIRECT_DECODE_D_KV_BUDGET_TOKENS", 0),
        help="Per decode replica: route direct only while an LRU model of its "
        "prefix cache (each session charged its last turn's prompt + "
        "completion tokens) still holds the session within this many tokens. "
        "Set to ~0.7x the decode replica's KV token capacity; 0 disables.",
    )

    args = parser.parse_args()

    # Validate and pair hosts with ports
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError(
            "Number of prefiller hosts must match number of prefiller ports"
        )

    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")

    # Create tuples of (host, port) for each service type
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))

    return args


def get_next_client(app, service_type: str):
    """
    Get the next client in round-robin fashion.

    Args:
        app: The FastAPI app instance
        service_type: 'prefill'

    Returns:
        The next client to use
    """
    if service_type == "prefill":
        client_idx = next(app.state.prefill_iterator)
        return app.state.prefill_clients[client_idx]
    else:
        raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_prefill(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    forwarded: dict | None = None,
):
    """
    Send a request to a service using a client from the pool.
    """
    req_data = req_data.copy()
    # Must overwrite these for prefill workers.
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        **(forwarded or {}),
    }

    return await _post_with_retries(
        client_info, endpoint, req_data, headers, request_id, phase="PREFILL"
    )


async def render_completion_prompt(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    forwarded: dict | None = None,
):
    """
    Render/tokenize a completion request once so downstream P/D requests can
    use prompt token IDs instead of retokenizing raw text independently.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        **(forwarded or {}),
    }

    return await _post_with_retries(
        client_info, endpoint, req_data, headers, request_id, phase="RENDER"
    )


async def stream_from_decode(
    client_info: dict,
    endpoint: str,
    req_data: dict,
    request_id: str,
    forwarded: dict | None = None,
):
    """
    Asynchronously stream response from a service using a client from the pool.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
        **(forwarded or {}),
    }

    for attempt in range(_MAX_ATTEMPTS):
        yielded_any = False
        try:
            async with client_info["client"].stream(
                "POST", endpoint, json=req_data, headers=headers
            ) as response:
                if response.status_code >= 400:
                    # Streaming responses are not read on entry, so pull the
                    # body first or the raised error carries no vLLM detail.
                    await response.aread()
                response.raise_for_status()
                encoder = _AsciiSafeStreamEncoder()
                async for chunk in response.aiter_bytes():
                    chunk = encoder.encode(chunk)
                    if chunk:
                        yielded_any = True
                        yield chunk
                chunk = encoder.encode(final=True)
                if chunk:
                    yielded_any = True
                    yield chunk
            return
        except _PRE_SEND_ERRORS as e:
            # Never reached the decode server, so the KV handle minted by
            # prefill is still parked and unclaimed: safe to re-send as-is.
            if attempt == _MAX_ATTEMPTS - 1:
                raise
            await _backoff_before_retry(attempt, "DECODE", request_id, e)
        except (httpx.TransportError, httpx.HTTPStatusError) as e:
            if yielded_any:
                detail = (
                    "Stream had already emitted bytes to the client, "
                    "so the response is truncated."
                )
            else:
                detail = (
                    "Failed before the first byte; the client will "
                    "still see HTTP 200 followed by an empty/short "
                    "body because StreamingResponse has already "
                    "flushed headers."
                )
            _log_unsafe_transport_failure("DECODE", request_id, e, detail)
            raise


async def _prefill_hop(
    prefill_client_info: dict,
    api: str,
    req_data: dict,
    request_id: str,
    forwarded: dict,
    t_request_recv_perf: float,
) -> str:
    """Runs the prefill hop and adds its kv_transfer_params to ``req_data``
    in place; returns the uuid suffix for the PERF log lines."""
    t_prefill_send = time.time()
    t_prefill_send_perf = time.perf_counter()
    print(
        f"PERF PROXY prefill_send req_id={request_id} ts={t_prefill_send:.6f}",
        flush=True,
    )
    response = await send_request_to_prefill(
        prefill_client_info, api, req_data, request_id, forwarded
    )
    t_prefill_recv = time.time()
    t_prefill_recv_perf = time.perf_counter()
    prefill_ms = (t_prefill_recv_perf - t_prefill_send_perf) * 1000.0
    _PROXY_LATENCY.record("prefill", prefill_ms)
    _PROXY_LATENCY.record(
        "prefill_from_req", (t_prefill_recv_perf - t_request_recv_perf) * 1000.0
    )

    # Extract the needed fields
    response_json = response.json()
    kv_transfer_params = response_json.get("kv_transfer_params", {})
    kv_uuid = kv_transfer_params.get("uuid") if kv_transfer_params else None
    kv_uuid_log = f" kv_uuid={kv_uuid}" if kv_uuid is not None else ""
    print(
        f"PERF PROXY prefill_recv req_id={request_id} ts={t_prefill_recv:.6f} "
        f"dur_ms={prefill_ms:.2f}{kv_uuid_log}",
        flush=True,
    )

    if kv_transfer_params:
        req_data["kv_transfer_params"] = kv_transfer_params
    return kv_uuid_log


async def _handle_completions(api: str, request: Request):
    try:
        t_request_recv_perf = time.perf_counter()
        req_data = await request.json()
        request_id = str(uuid.uuid4())
        # vLLM sends a request carrying X-data-parallel-rank to that DP rank of
        # the engine. Passed to both hops, so that a client can hold a request
        # to one prefill replica and one decode replica.
        forwarded = {}
        if (dp_rank := request.headers.get("X-data-parallel-rank")) is not None:
            forwarded["X-data-parallel-rank"] = dp_rank
        print(
            f"PERF PROXY req_received req_id={request_id} ts={time.time():.6f}",
            flush=True,
        )

        # Render/tokenize round-robin (stateless), then route prefill via prefill_router.
        render_client_info = get_next_client(request.app, "prefill")
        render_endpoint = _render_endpoint_for_api(api)
        if render_endpoint is not None:
            render_response = await render_completion_prompt(
                render_client_info, render_endpoint, req_data, request_id, forwarded
            )
            req_data = _replace_prompt_with_rendered_token_ids(
                req_data, render_response.json()
            )

        router = request.app.state.decode_router
        prefill_router = request.app.state.prefill_router
        need_session_key = (
            router.policy == "sticky_session"
            or prefill_router.policy == "sticky_session"
        )
        session_key = (
            _extract_decode_session_key(request.headers, req_data)
            if need_session_key
            else None
        )
        tracker = request.app.state.direct_tracker
        direct_idx = tracker.match(session_key, req_data, router.peek(session_key))
        # Optional per-decode admission cap (--max-inflight-per-decode): pick
        # and pin the decode replica first and wait for one of its K slots
        # before the prefill hop, so a waiting request pins no Stage-3 KV.
        slots = getattr(request.app.state, "decode_slots", None)
        early_idx: int | None = None
        if slots is not None:
            early_idx = router.acquire(session_key)
            try:
                await slots[early_idx].acquire()
            except BaseException:
                router.release(early_idx)
                raise
        prefill_client_info = render_client_info
        if direct_idx is not None:
            # Conditional disaggregation: the session's decode replica holds
            # the whole previous turn; it prefills this short delta itself.
            tracker.direct_hits += 1
            kv_uuid_log = " direct=1"
            print(
                f"PERF PROXY direct_decode req_id={request_id} "
                f"decode={direct_idx} ts={time.time():.6f}",
                flush=True,
            )
        else:
            if tracker.enabled:
                tracker.pd_routes += 1
            prefill_idx = prefill_router.acquire(session_key)
            prefill_client_info = request.app.state.prefill_clients[prefill_idx]
            try:
                kv_uuid_log = await _prefill_hop(
                    prefill_client_info, api, req_data, request_id, forwarded,
                    t_request_recv_perf,
                )
            except BaseException:
                if early_idx is not None:
                    slots[early_idx].release()
                    router.release(early_idx)
                raise
            finally:
                prefill_router.release(prefill_idx)

        # Pick the decode instance: round-robin, least loaded, or sticky session.
        decode_idx = early_idx if early_idx is not None else router.acquire(session_key)
        if direct_idx is not None and decode_idx != direct_idx:
            # No await between peek() and acquire(), so the pin cannot move;
            # guarded anyway because a direct request carries no KV handle and
            # must land on the replica that holds its prefix.
            if slots is not None:
                slots[decode_idx].release()
            router.release(decode_idx)
            raise RuntimeError(
                f"direct decode replica moved: {direct_idx} -> {decode_idx}"
            )
        tracker.record(session_key, req_data, decode_idx)
        if tracker.enabled:
            router.extra_stats = tracker.stats()
        decode_client_info = request.app.state.decode_clients[decode_idx]
        released = False

        def release_decode() -> None:
            # Called from the stream's finally and again as the response's
            # background task, which also covers a stream that never started.
            nonlocal released
            if not released:
                released = True
                if slots is not None:
                    slots[decode_idx].release()
                router.release(decode_idx)

        logger.debug("Using %s %s", prefill_client_info, decode_client_info)

        # Stream response from decode service
        async def generate_stream():
            try:
                t_decode_send = time.time()
                t_decode_send_perf = time.perf_counter()
                print(
                    f"PERF PROXY decode_send req_id={request_id} "
                    f"decode={decode_idx} ts={t_decode_send:.6f}{kv_uuid_log}",
                    flush=True,
                )
                first = True
                tail = b""
                async for chunk in stream_from_decode(
                    decode_client_info, api, req_data, request_id, forwarded
                ):
                    if tracker.enabled:
                        tail = (tail + chunk)[-8192:]
                    if first:
                        t_first = time.time()
                        t_first_perf = time.perf_counter()
                        decode_first_ms = (t_first_perf - t_decode_send_perf) * 1000.0
                        ttft_ms = (t_first_perf - t_request_recv_perf) * 1000.0
                        _PROXY_LATENCY.record("decode_first", decode_first_ms)
                        _PROXY_LATENCY.record("ttft", ttft_ms)
                        print(
                            f"PERF PROXY first_chunk req_id={request_id} "
                            f"ts={t_first:.6f} "
                            f"dur_from_decode_send_ms={decode_first_ms:.2f} "
                            f"ttft_ms={ttft_ms:.2f}{kv_uuid_log}",
                            flush=True,
                        )
                        first = False
                    yield chunk
                if tracker.enabled:
                    prompt_tokens, cached_tokens = _parse_usage(tail)
                    tracker.observe_usage(
                        session_key,
                        direct_idx is not None,
                        prompt_tokens,
                        cached_tokens,
                        decode_idx=decode_idx,
                        completion_tokens=_parse_completion_tokens(tail),
                    )
            finally:
                release_decode()

        # text/event-stream when the caller asked for a stream, which is what
        # the decode instance is actually sending back. Declared as
        # application/json, a client parses each SSE frame - "data: {...}" prefix
        # and all - as one JSON document, and every request fails; aiperf's
        # agentic replay does exactly that, while the non-streaming callers this
        # proxy had until now (check_completions.py, lm_eval) never noticed.
        media_type = (
            "text/event-stream" if req_data.get("stream") else "application/json"
        )
        return StreamingResponse(
            generate_stream(),
            media_type=media_type,
            background=BackgroundTask(release_decode),
        )

    except Exception as e:
        import sys
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/v1/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/v1/chat/completions", request)


@app.get("/v1/models")
async def models():
    """The decode instance's model list, which is the pair's.

    Part of the OpenAI surface this proxy presents: a client resolves the served
    model name here, and the ModelCard's max_model_len is how a benchmark client
    learns the window it is replaying against. Both instances serve the same
    model; decode is the one that finishes a request.
    """
    client = app.state.decode_clients[0]["client"]
    response = await client.get("/v1/models")
    return JSONResponse(status_code=response.status_code, content=response.json())


@app.get("/healthcheck")
async def healthcheck():
    """Simple endpoint to check if the server is running."""
    router = app.state.decode_router
    return {
        "status": "ok",
        "prefill_instances": len(app.state.prefill_clients),
        "decode_instances": len(app.state.decode_clients),
        "decode_routing": router.policy,
        "decode_inflight": router.inflight,
        "decode_dispatched": router.dispatched,
    }


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(
        app,
        host=global_args.host,
        port=global_args.port,
        timeout_keep_alive=_env_int("PROXY_TIMEOUT_KEEP_ALIVE_S", 60),
    )
