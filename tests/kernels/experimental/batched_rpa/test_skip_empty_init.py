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
"""TPU_BATCHED_RPA_SKIP_EMPTY_INIT must be bit-exact against the default.

The flag skips the kernel's VMEM prologue for passes whose schedule has zero
steps (the MIXED pass of a pure-decode step, the DECODE pass of a pure-prefill
step). Outputs, KV cache and LSE must match the default path exactly for
pure-decode, pure-prefill, mixed and padded-tail batches. Off TPU the parity tests
are skipped (Pallas interpret mode cannot run this kernel's bitcast refs).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper

_ENV = "TPU_BATCHED_RPA_SKIP_EMPTY_INIT"


def _require_tpu():
    # Checked at test time, not import time: the root conftest forbids backend
    # initialization during collection.
    if jax.default_backend() != "tpu":
        pytest.skip("batched_rpa uses bitcast VMEM refs that Pallas interpret mode lacks")


def _case(rng, q_lens, kv_lengths, max_seqs, page_size, head_dim, num_q_heads):
    num_seqs = len(q_lens)
    total_tokens = sum(q_lens)
    pages_per_seq = (max(kv_lengths) + page_size - 1) // page_size + 1
    layout = configs.KVLayout.SEQ_ALONG_LANE
    cache_shape = wrapper.get_kv_cache_shape(
        max_seqs * pages_per_seq + 2,
        page_size,
        1,
        head_dim,
        jnp.float8_e4m3fn,
        kv_layout=layout,
    )

    def rand(shape, dtype):
        return (rng.standard_normal(shape) * 0.5).astype(dtype)

    q = rand((total_tokens, num_q_heads, head_dim), jnp.bfloat16)
    k = rand((total_tokens, 1, head_dim), jnp.float8_e4m3fn)
    v = rand((total_tokens, 1, head_dim), jnp.float8_e4m3fn)
    cache = rand(cache_shape, jnp.float8_e4m3fn)
    page_table = rng.permutation(cache_shape[0])[: max_seqs * pages_per_seq]
    page_table = page_table.reshape(max_seqs, pages_per_seq).astype(np.int32)
    kv_lens = np.zeros(max_seqs, dtype=np.int32)
    kv_lens[:num_seqs] = kv_lengths
    # Padded tail: inactive request slots repeat the final offset.
    cu_q_lens = np.full(max_seqs + 1, total_tokens, dtype=np.int32)
    cu_q_lens[: num_seqs + 1] = np.cumsum((0, *q_lens))
    return q, k, v, cache, kv_lens, page_table, cu_q_lens, layout


def _run(inputs, distribution, decode_query_size, return_lse, head_dim):
    q, k, v, cache, kv_lens, page_table, cu_q_lens, layout = inputs
    jax.clear_caches()  # the flag is read at trace time
    out = wrapper.ragged_paged_attention(
        jnp.asarray(q),
        jnp.asarray(k),
        jnp.asarray(v),
        jnp.asarray(cache),
        jnp.asarray(kv_lens),
        jnp.asarray(page_table.ravel()),
        jnp.asarray(cu_q_lens),
        jnp.asarray(distribution, jnp.int32),
        sm_scale=head_dim**-0.5,
        kv_layout=layout,
        decode_query_size=decode_query_size,
        return_lse=return_lse,
    )
    return [np.asarray(x) for x in jax.block_until_ready(out)]


# (q_lens, kv_lengths, distribution, decode_query_size)
_CASES = {
    # Every request is a q<=4 verify window in the DECODE bucket: MIXED is empty.
    "pure_decode": ((4, 3, 4), (1025, 300, 4), (3, 3, 3), 4),
    # Every request is MIXED (prefill / long verify): DECODE is empty.
    "pure_prefill": ((16, 9), (1030, 9), (0, 0, 2), 1),
    # A q1 decode plus a MIXED prefill: both passes run.
    "mixed": ((1, 16), (1025, 1030), (1, 1, 2), 1),
}


@pytest.mark.tpu_test
@pytest.mark.parametrize("return_lse", [False, True], ids=["o_kv", "o_kv_lse"])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_skip_empty_init_is_bit_exact(monkeypatch, case, return_lse):
    _require_tpu()
    q_lens, kv_lengths, distribution, dq = _CASES[case]
    head_dim, num_q_heads, page_size, max_seqs = 256, 16, 256, 8
    inputs = _case(
        np.random.default_rng(2464),
        q_lens,
        kv_lengths,
        max_seqs,
        page_size,
        head_dim,
        num_q_heads,
    )
    monkeypatch.setenv(_ENV, "0")
    base = _run(inputs, distribution, dq, return_lse, head_dim)
    monkeypatch.setenv(_ENV, "1")
    cand = _run(inputs, distribution, dq, return_lse, head_dim)
    assert len(base) == len(cand) == (3 if return_lse else 2)
    for b, c in zip(base, cand):
        assert b.shape == c.shape and b.dtype == c.dtype
        # 0.0 diff, bitwise (also equal NaN placement, if any).
        np.testing.assert_array_equal(
            b.view(np.uint8) if b.dtype.itemsize == 1 else b,
            c.view(np.uint8) if c.dtype.itemsize == 1 else c,
        )


def test_skip_empty_init_flag_default_off(monkeypatch):
    from vllm_torchtpu.kernels.experimental.batched_rpa import kernel

    monkeypatch.delenv(_ENV, raising=False)
    assert kernel._skip_empty_init_enabled() is False
    monkeypatch.setenv(_ENV, "1")
    assert kernel._skip_empty_init_enabled() is True
    monkeypatch.setenv(_ENV, "off")
    assert kernel._skip_empty_init_enabled() is False
