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

"""Unit tests for opt-in unmasked interior KV tile fast path in batched_rpa (A1)."""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, kernel, wrapper


def _make_cfgs(
    *,
    batch_size: int = 2,
    bq_sz: int = 16,
    bq_c_sz: int = 8,
    bkv_sz: int = 32,
    sliding_window: int | None = None,
    attention_scope: configs.AttentionScope = configs.AttentionScope.FULL,
    unmasked_interior_prefill: bool = True,
) -> configs.RpaConfigs:
    mcfg = configs.ModelConfigs(
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=128,
        sliding_window=sliding_window,
        sm_scale=1.0,
        soft_cap=None,
        mask_value=-1e9,
    )
    scfg = configs.ServingConfigs(
        num_seqs=8,
        page_size=16,
        total_q_tokens=64,
        num_page_indices=64,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        dtype_out=jnp.bfloat16,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        attention_scope=attention_scope,
        mask_invalid_v=True,
        unmasked_interior_prefill=unmasked_interior_prefill,
    )
    bcfg = configs.BlockSizes(
        bq_sz=bq_sz,
        bq_c_sz=bq_c_sz,
        bkv_sz=bkv_sz,
        batch_size=batch_size,
    )
    return configs.RpaConfigs(
        block=bcfg,
        model=mcfg,
        serve=scfg,
        vmem_limit_bytes=64 * 1024 * 1024,
        mode=configs.RpaCase.MIXED,
    )


def _assert_all_masks_true(
    stitch_meta: kernel.StitchMetadata,
    step_meta: kernel.ComputeMetadata,
    cfgs: configs.RpaConfigs,
) -> None:
    token = jnp.arange(cfgs.bkv_sz, dtype=jnp.int32)
    for b_idx in range(cfgs.batch_size):
        valid = kernel._compute_valid_kv_mask(token, b_idx, stitch_meta, step_meta)
        assert bool(jnp.all(valid)), f"valid_kv_mask had False for lane {b_idx}"
    for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
        bq_end = min(bq_start + cfgs.bq_c_sz, cfgs.bq_sz)
        tq = (bq_end - bq_start) * cfgs.aligned_num_q_heads_per_kv_head
        masks = kernel.generate_mask(
            shape=(cfgs.batch_size, cfgs.model.num_kv_heads, tq, cfgs.bkv_sz),
            bq_start=bq_start,
            step_meta=step_meta,
            cfgs=cfgs,
        )
        for b_idx, m in enumerate(masks):
            assert bool(jnp.all(m)), (
                f"generate_mask had False for lane {b_idx} at bq_start={bq_start}"
            )


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("sliding_window", [None, 64])
@pytest.mark.parametrize(
    "attention_scope",
    [
        configs.AttentionScope.FULL,
        configs.AttentionScope.CACHE_ONLY,
        configs.AttentionScope.NEW_TOKENS_ONLY,
    ],
)
def test_is_interior_step_soundness_and_sharp_boundaries(
    batch_size: int,
    sliding_window: int | None,
    attention_scope: configs.AttentionScope,
):
    """Whenever _is_interior_step is True, BOTH valid_kv_mask and generate_mask
    across every bq_start chunk and batch lane are identically all-True."""
    bkv_sz = 32
    bq_sz = 16
    cfgs = _make_cfgs(
        batch_size=batch_size,
        bq_sz=bq_sz,
        bq_c_sz=8,
        bkv_sz=bkv_sz,
        sliding_window=sliding_window,
        attention_scope=attention_scope,
    )

    # Exact causal boundary: causal_offset + bkv_sz - 1 <= 0 => causal_offset <= -31.
    # Exact sliding_window boundary (if sw=64): bq_sz - 1 < 64 + causal_offset => causal_offset >= -48.
    causal_candidates = [-60, -49, -48, -47, -32, -31, -30, 0]
    valid_candidates = [0, bkv_sz - 1, bkv_sz]
    k_start_candidates = (
        [-1, 0, 1]
        if attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
        else [None]
    )
    k_end_candidates = (
        [bkv_sz - 1, bkv_sz, bkv_sz + 1]
        if attention_scope == configs.AttentionScope.CACHE_ONLY
        else [None]
    )

    saw_true = False
    saw_false = False
    for co0 in causal_candidates:
        for vl0 in valid_candidates:
            for ks0 in k_start_candidates:
                for ke0 in k_end_candidates:
                    stitch = kernel.StitchMetadata(
                        bkv_sz_frm_cache=[jnp.asarray(vl0, jnp.int32)] * batch_size,
                        bkv_sz_frm_new=[jnp.asarray(0, jnp.int32)] * batch_size,
                        new_kv_len_start=[jnp.asarray(0, jnp.int32)] * batch_size,
                    )
                    step_meta = kernel.ComputeMetadata(
                        causal_offset=[jnp.asarray(co0, jnp.int32)] * batch_size,
                        local_k_start=(
                            [jnp.asarray(ks0, jnp.int32)] * batch_size
                            if ks0 is not None
                            else None
                        ),
                        local_k_end=(
                            [jnp.asarray(ke0, jnp.int32)] * batch_size
                            if ke0 is not None
                            else None
                        ),
                    )
                    is_int = bool(kernel._is_interior_step(stitch, step_meta, cfgs))
                    if is_int:
                        saw_true = True
                        _assert_all_masks_true(stitch, step_meta, cfgs)
                    else:
                        saw_false = True

    assert saw_true and saw_false


def test_is_interior_step_rejects_mixed_or_padding_lane():
    """In batch_size=2, if lane 0 is interior but lane 1 is diagonal, out of
    window, partial tail, or an s_idx == -1 padding slot (valid_len=0),
    _is_interior_step MUST return False."""
    bkv_sz = 32
    cfgs = _make_cfgs(batch_size=2, bq_sz=16, bq_c_sz=8, bkv_sz=bkv_sz)

    # Lane 0 strictly interior (valid=32, causal_offset=-64), lane 1 padding (valid=0).
    stitch_pad = kernel.StitchMetadata(
        bkv_sz_frm_cache=[jnp.asarray(bkv_sz, jnp.int32), jnp.asarray(0, jnp.int32)],
        bkv_sz_frm_new=[jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32)],
        new_kv_len_start=[jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32)],
    )
    meta_int = kernel.ComputeMetadata(
        causal_offset=[jnp.asarray(-64, jnp.int32), jnp.asarray(-64, jnp.int32)],
    )
    assert not bool(kernel._is_interior_step(stitch_pad, meta_int, cfgs))

    # Lane 0 strictly interior, lane 1 on causal diagonal (causal_offset=-30 > -31).
    stitch_full = kernel.StitchMetadata(
        bkv_sz_frm_cache=[
            jnp.asarray(bkv_sz, jnp.int32),
            jnp.asarray(bkv_sz, jnp.int32),
        ],
        bkv_sz_frm_new=[jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32)],
        new_kv_len_start=[jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32)],
    )
    meta_diag = kernel.ComputeMetadata(
        causal_offset=[jnp.asarray(-64, jnp.int32), jnp.asarray(-30, jnp.int32)],
    )
    assert not bool(kernel._is_interior_step(stitch_full, meta_diag, cfgs))

    # Both lanes strictly interior at exact boundary causal_offset=-31 (split cache+new=32).
    stitch_split = kernel.StitchMetadata(
        bkv_sz_frm_cache=[jnp.asarray(20, jnp.int32), jnp.asarray(32, jnp.int32)],
        bkv_sz_frm_new=[jnp.asarray(12, jnp.int32), jnp.asarray(0, jnp.int32)],
        new_kv_len_start=[jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32)],
    )
    meta_exact = kernel.ComputeMetadata(
        causal_offset=[jnp.asarray(-31, jnp.int32), jnp.asarray(-64, jnp.int32)],
    )
    assert bool(kernel._is_interior_step(stitch_split, meta_exact, cfgs))
    _assert_all_masks_true(stitch_split, meta_exact, cfgs)


def test_is_interior_step_128k_prefill_tile_coverage():
    """At 128K context (bkv_sz=512, bq_sz=256, batch_size=2, Q=4096), >99% of
    prefill KV tiles take the unmasked interior fast path."""
    bkv_sz = 512
    bq_sz = 256
    cfgs = _make_cfgs(
        batch_size=2,
        bq_sz=bq_sz,
        bq_c_sz=64,
        bkv_sz=bkv_sz,
        sliding_window=None,
    )
    q_base0 = 126976
    q_base1 = q_base0 + bq_sz
    total_kv = 131072
    total_tiles = 0
    interior_tiles = 0
    for k_id in range(0, q_base1 + bq_sz, bkv_sz):
        total_tiles += 1
        vl = min(bkv_sz, max(total_kv - k_id, 0))
        stitch = kernel.StitchMetadata(
            bkv_sz_frm_cache=[jnp.asarray(vl, jnp.int32)] * 2,
            bkv_sz_frm_new=[jnp.asarray(0, jnp.int32)] * 2,
            new_kv_len_start=[jnp.asarray(0, jnp.int32)] * 2,
        )
        meta = kernel.ComputeMetadata(
            causal_offset=[
                jnp.asarray(k_id - q_base0, jnp.int32),
                jnp.asarray(k_id - q_base1, jnp.int32),
            ],
        )
        if bool(kernel._is_interior_step(stitch, meta, cfgs)):
            interior_tiles += 1
    assert interior_tiles / total_tiles > 0.99


def test_unmasked_interior_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("TPU_BATCHED_RPA_UNMASKED_INTERIOR", raising=False)
    assert wrapper._unmasked_interior_prefill_enabled() is False
    monkeypatch.setenv("TPU_BATCHED_RPA_UNMASKED_INTERIOR", "0")
    assert wrapper._unmasked_interior_prefill_enabled() is False
    for val in ("1", "true", "TRUE", "yes"):
        monkeypatch.setenv("TPU_BATCHED_RPA_UNMASKED_INTERIOR", val)
        assert wrapper._unmasked_interior_prefill_enabled() is True


@pytest.mark.parametrize(
    "kv_layout",
    [configs.KVLayout.HEAD_ALONG_SUBLANE, configs.KVLayout.SEQ_ALONG_LANE],
)
@pytest.mark.parametrize("sliding_window", [None, 4096])
@pytest.mark.parametrize("return_lse", [False, True])
def test_pallas_rpa_unmasked_interior_traces_cleanly(
    kv_layout: configs.KVLayout,
    sliding_window: int | None,
    return_lse: bool,
):
    """Full Pallas/Mosaic trace of batched_rpa MIXED path with
    unmasked_interior_prefill=True succeeds across both KV layouts,
    sliding_window={None,4096}, and return_lse={False,True}."""
    import jax
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType, use_abstract_mesh

    mesh = AbstractMesh(
        (1,),
        ("x",),
        axis_types=(AxisType.Auto,),
        abstract_device=AbstractDevice(
            device_kind="TPU v6e", num_cores=1, platform="tpu"
        ),
    )
    num_tokens = 256
    num_q_heads = 8
    num_kv_heads = 1
    head_dim = 128
    num_pages = 32
    page_size = 128
    num_seqs = 4

    q = jnp.zeros((num_tokens, num_q_heads, head_dim), dtype=jnp.bfloat16)
    k = jnp.zeros((num_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    v = jnp.zeros((num_tokens, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        kv_cache = jnp.zeros(
            (num_pages, num_kv_heads * 2, head_dim // 4, 4, page_size),
            dtype=jnp.float8_e4m3fn,
        )
    else:
        kv_cache = jnp.zeros(
            (num_pages, page_size, 1, 2, head_dim), dtype=jnp.bfloat16
        )
    kv_lens = jnp.array([256, 0, 0, 0], dtype=jnp.int32)
    page_indices = jnp.arange(num_seqs * 8, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, 256, 256, 256, 256], dtype=jnp.int32)
    dist = jnp.array([0, 1, 1], dtype=jnp.int32)
    dec_blk = configs.BlockSizes(bq_sz=1, bq_c_sz=1, bkv_sz=128, batch_size=1)
    pre_blk = configs.BlockSizes(bq_sz=64, bq_c_sz=32, bkv_sz=128, batch_size=2)

    with use_abstract_mesh(mesh):
        for flag in (False, True):
            jaxpr = jax.make_jaxpr(
                lambda q_, k_, v_, kv_, kl_, pi_, cql_, d_: wrapper.ragged_paged_attention(
                    q_,
                    k_,
                    v_,
                    kv_,
                    kl_,
                    pi_,
                    cql_,
                    d_,
                    sm_scale=1.0,
                    sliding_window=sliding_window,
                    decode_block_sizes=dec_blk,
                    prefill_block_sizes=pre_blk,
                    vmem_limit_bytes=32 * 1024 * 1024,
                    kv_layout=kv_layout,
                    return_lse=return_lse,
                    unmasked_interior_prefill=flag,
                )
            )(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist)
            assert len(jaxpr.eqns) >= 1
