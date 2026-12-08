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
"""Opt-in batched_rpa decode knobs: trimmed schedule flush and SWA decode tiles.

- TPU_BATCHED_RPA_TRIM_SCHEDULE_FLUSH=1 copies only the filled schedule steps
  to HBM. Attention outputs / KV cache / LSE must be bitwise identical, and so
  must every schedule entry the kernel consumes (steps [0, actual_steps)).
- TPU_BATCHED_RPA_SWA_DECODE_BKV_SZ / _BATCH_SIZE override the SWA (W<=4096)
  decode tiles only; the defaults and every non-SWA config stay unchanged.

Pallas interpret mode cannot run these kernels (dynamic-size DMAs, bitcast
refs), so parity tests are TPU-only; the CPU tests check flag parsing, tile
selection and that the trimmed schedule kernel still lowers for TPU v7x.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, schedule, wrapper

_TRIM = "TPU_BATCHED_RPA_TRIM_SCHEDULE_FLUSH"
_SWA_BKV = "TPU_BATCHED_RPA_SWA_DECODE_BKV_SZ"
_SWA_BS = "TPU_BATCHED_RPA_SWA_DECODE_BATCH_SIZE"


def _require_tpu():
    # Checked at test time, not import time: the root conftest forbids backend
    # initialization during collection.
    if jax.default_backend() != "tpu":
        pytest.skip("batched_rpa needs a TPU (interpret mode lacks its DMAs/bitcasts)")


@pytest.fixture
def tpu7x_info(monkeypatch):
    """Make pltpu.get_tpu_info() describe one TPU v7x core on a CPU host."""
    if jax.default_backend() == "tpu":
        yield
        return
    tpu_info = pytest.importorskip("jax._src.tpu_info")
    monkeypatch.setattr(tpu_info, "get_device_kind", lambda: "TPU7x")
    monkeypatch.setattr(tpu_info, "get_num_device_cores", lambda: 1)
    tpu_info.get_tpu_info.cache_clear()
    yield
    tpu_info.get_tpu_info.cache_clear()


def _cfgs(num_seqs=8, page_size=256, sliding_window=None, decode_query_size=9):
    from jax.experimental.pallas import tpu as pltpu

    model = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=128,
        sliding_window=sliding_window,
        sm_scale=1.0,
        soft_cap=None,
        mask_value=-1e30,
    )
    serve = configs.ServingConfigs(
        num_seqs=num_seqs,
        num_page_indices=num_seqs * 8,
        total_q_tokens=128,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        page_size=page_size,
        per_token_scale=False,
        per_token_scale_dtype=None,
        scale_q=None,
        scale_k=None,
        scale_v=None,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=decode_query_size,
        cp_group_size=None,
        attention_scope=configs.AttentionScope.FULL,
        return_lse=False,
        skip_kv_update=False,
        mask_invalid_v=None,
        unmasked_interior_prefill=False,
    )
    vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    return model, serve, vmem


# ---------------------------------------------------------------- CPU tests


def test_trim_schedule_flush_flag_default_off(monkeypatch):
    monkeypatch.delenv(_TRIM, raising=False)
    assert schedule._trim_schedule_flush_enabled() is False
    monkeypatch.setenv(_TRIM, "1")
    assert schedule._trim_schedule_flush_enabled() is True
    monkeypatch.setenv(_TRIM, "off")
    assert schedule._trim_schedule_flush_enabled() is False


def test_swa_decode_tile_override(monkeypatch, tpu7x_info):
    del tpu7x_info
    monkeypatch.delenv(_SWA_BKV, raising=False)
    monkeypatch.delenv(_SWA_BS, raising=False)
    model, serve, vmem = _cfgs(sliding_window=512)
    base_dec, base_pre = wrapper.calculate_block_sizes(model, serve, vmem, 9)
    assert (base_dec.bkv_sz, base_dec.batch_size) == (256, 8)

    monkeypatch.setenv(_SWA_BKV, "512")
    monkeypatch.setenv(_SWA_BS, "16")
    dec, pre = wrapper.calculate_block_sizes(model, serve, vmem, 9)
    assert (dec.bkv_sz, dec.batch_size, dec.bq_sz) == (512, 16, 9)
    assert pre == base_pre  # prefill tiles untouched

    # Unaligned request rounds up to the page/MXU stride.
    monkeypatch.setenv(_SWA_BKV, "300")
    monkeypatch.delenv(_SWA_BS)
    dec, _ = wrapper.calculate_block_sizes(model, serve, vmem, 9)
    assert (dec.bkv_sz, dec.batch_size) == (512, 8)

    # Global (non-SWA) layers ignore the SWA knobs.
    g_model, g_serve, _ = _cfgs(sliding_window=None)
    monkeypatch.delenv(_SWA_BKV)
    g_base = wrapper.calculate_block_sizes(g_model, g_serve, vmem, 9)
    monkeypatch.setenv(_SWA_BKV, "512")
    monkeypatch.setenv(_SWA_BS, "16")
    assert wrapper.calculate_block_sizes(g_model, g_serve, vmem, 9) == g_base


@pytest.mark.parametrize("mode", [configs.RpaCase.DECODE, configs.RpaCase.MIXED])
def test_trimmed_schedule_lowers_for_tpu7x(monkeypatch, tpu7x_info, mode):
    del tpu7x_info
    model, serve, vmem = _cfgs()
    dec, pre = wrapper.calculate_block_sizes(model, serve, vmem, 9)
    cfgs = configs.RpaConfigs(
        block=dec if mode == configs.RpaCase.DECODE else pre,
        model=model,
        serve=serve,
        vmem_limit_bytes=vmem,
        mode=mode,
    )
    n = serve.num_seqs
    args = (
        jnp.zeros(n + 1, jnp.int32),
        jnp.zeros(n, jnp.int32),
        jnp.zeros(n, jnp.int32),
        jnp.zeros(n, jnp.int32),
        jnp.zeros(3, jnp.int32),
        jnp.zeros(serve.num_page_indices, jnp.int32),
    )
    monkeypatch.setenv(_TRIM, "1")
    jax.clear_caches()
    lowered = (
        jax.jit(lambda *a: schedule.generate_rpa_metadata(*a, cfgs))
        .trace(*args)
        .lower(lowering_platforms=("tpu",))
    )
    assert "rpa_metadata_schedule" in lowered.as_text()


# ---------------------------------------------------------------- TPU tests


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
    cu_q_lens = np.full(max_seqs + 1, total_tokens, dtype=np.int32)
    cu_q_lens[: num_seqs + 1] = np.cumsum((0, *q_lens))
    return q, k, v, cache, kv_lens, page_table, cu_q_lens, layout


def _run(inputs, distribution, decode_query_size, return_lse, head_dim, sliding_window):
    q, k, v, cache, kv_lens, page_table, cu_q_lens, layout = inputs
    jax.clear_caches()  # flags are read at trace time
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
        sliding_window=sliding_window,
        kv_layout=layout,
        decode_query_size=decode_query_size,
        return_lse=return_lse,
    )
    return [np.asarray(x) for x in jax.block_until_ready(out)]


# (q_lens, kv_lengths, distribution, decode_query_size, sliding_window)
_CASES = {
    "pure_decode_q9": ((9,) * 6, (1025, 300, 4100, 9, 777, 2049), (6, 6, 6), 9, None),
    "pure_decode_q9_sw512": ((9,) * 6, (1025, 300, 4100, 9, 777, 2049), (6, 6, 6), 9, 512),
    "pure_prefill": ((16, 9), (1030, 9), (0, 0, 2), 1, None),
    "mixed": ((1, 16), (1025, 1030), (1, 1, 2), 1, None),
}


@pytest.mark.tpu_test
@pytest.mark.parametrize("skip_empty_init", ["0", "1"])
@pytest.mark.parametrize("return_lse", [False, True], ids=["o_kv", "o_kv_lse"])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_trim_schedule_flush_is_bit_exact(monkeypatch, case, return_lse, skip_empty_init):
    _require_tpu()
    q_lens, kv_lengths, distribution, dq, sw = _CASES[case]
    head_dim, num_q_heads, page_size, max_seqs = 256, 16, 256, 8
    inputs = _case(
        np.random.default_rng(2465), q_lens, kv_lengths, max_seqs, page_size,
        head_dim, num_q_heads,
    )
    monkeypatch.setenv("TPU_BATCHED_RPA_SKIP_EMPTY_INIT", skip_empty_init)
    monkeypatch.setenv(_TRIM, "0")
    base = _run(inputs, distribution, dq, return_lse, head_dim, sw)
    monkeypatch.setenv(_TRIM, "1")
    cand = _run(inputs, distribution, dq, return_lse, head_dim, sw)
    assert len(base) == len(cand) == (3 if return_lse else 2)
    for b, c in zip(base, cand):
        assert b.shape == c.shape and b.dtype == c.dtype
        np.testing.assert_array_equal(
            b.view(np.uint8) if b.dtype.itemsize == 1 else b,
            c.view(np.uint8) if c.dtype.itemsize == 1 else c,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize("mode", [configs.RpaCase.DECODE, configs.RpaCase.MIXED])
def test_trim_schedule_flush_consumed_entries_identical(monkeypatch, mode):
    _require_tpu()
    model, serve, vmem = _cfgs()
    dec, pre = wrapper.calculate_block_sizes(model, serve, vmem, 9)
    cfgs = configs.RpaConfigs(
        block=dec if mode == configs.RpaCase.DECODE else pre,
        model=model,
        serve=serve,
        vmem_limit_bytes=vmem,
        mode=mode,
    )
    n = serve.num_seqs
    q_lens = np.array([9, 9, 9, 100, 64, 0, 0, 0], np.int32)
    kv_lens = np.array([1025, 300, 700, 1500, 64, 0, 0, 0], np.int32)
    cu = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    cache_lens = kv_lens - q_lens
    pages = np.random.default_rng(7).permutation(serve.num_page_indices).astype(np.int32)
    args = (cu, cache_lens, cache_lens, q_lens, np.array([3, 3, 5], np.int32), pages)
    args = tuple(jnp.asarray(a) for a in args)
    outs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(_TRIM, flag)
        jax.clear_caches()
        sched = schedule.generate_rpa_metadata(*args, cfgs)
        outs[flag] = [np.asarray(x).ravel() for x in jax.tree_util.tree_leaves(sched)]
    total = int(np.asarray(sched.actual_steps).ravel()[0])
    assert total > 0
    span = cfgs.max_steps_ub * cfgs.max_schedule_size_multiplier
    for a, b in zip(outs["0"], outs["1"]):
        if a.size == 1:
            np.testing.assert_array_equal(a, b)
            continue
        per_step = a.size // span
        np.testing.assert_array_equal(a[: total * per_step], b[: total * per_step])
