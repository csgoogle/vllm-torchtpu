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
"""W16-P1: Pipeline-parallel (PP=16, TP=1) ErgoModel and Raiden PP16 admission tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_raiden_allow_pp16_default_off_and_opt_in(monkeypatch) -> None:
    from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
        raiden_qwen35_admission_topology,
    )

    def _cfg(pp_size: int, *, pcp_size: int = 1, tp_size: int = 1):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=pcp_size,
                tensor_parallel_size=tp_size,
                data_parallel_size=1,
                decode_context_parallel_size=1,
                pipeline_parallel_size=pp_size,
            )
        )

    monkeypatch.delenv("TPU_RAIDEN_ALLOW_PP16", raising=False)
    assert (
        raiden_qwen35_admission_topology(_cfg(8), is_producer=True, seq_on_lane=True)
        == "pp8_prefill"
    )
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        raiden_qwen35_admission_topology(_cfg(16), is_producer=True, seq_on_lane=True)

    monkeypatch.setenv("TPU_RAIDEN_ALLOW_PP16", "1")
    assert (
        raiden_qwen35_admission_topology(_cfg(16), is_producer=True, seq_on_lane=True)
        == "pp16_prefill"
    )
    assert (
        raiden_qwen35_admission_topology(
            _cfg(16, pcp_size=2), is_producer=True, seq_on_lane=True
        )
        == "pp16pcp2_prefill"
    )
    assert (
        raiden_qwen35_admission_topology(_cfg(16), is_producer=False, seq_on_lane=True)
        == "pp16_decode"
    )
    # Fail closed if TP > 1 under PP=16.
    with pytest.raises(ValueError):
        raiden_qwen35_admission_topology(
            _cfg(16, tp_size=2), is_producer=True, seq_on_lane=True
        )


def test_ergo_residual_norm_handoff_is_bit_exact() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import ErgoRMSNorm, ergo_residual_norm

    torch.manual_seed(7)
    t, h = 16, 128
    eps = 1e-12
    branch = torch.randn(t, h, dtype=torch.bfloat16)
    shared = torch.randn(t, h, dtype=torch.bfloat16)
    residual = torch.randn(t, h, dtype=torch.float32)
    post_w = torch.randn(h, dtype=torch.float32)
    b_coef = torch.randn(h, dtype=torch.float32)
    r_coef = torch.randn(h, dtype=torch.float32)
    shared_scale = torch.randn(h, dtype=torch.float32)
    next_norm = ErgoRMSNorm(h, eps)
    next_norm.weight.data.normal_()

    # Single-stage (PP=1): fused boundary computes residual_out + next_input.
    ref_res, ref_next = ergo_residual_norm(
        branch,
        residual,
        post_w,
        b_coef,
        r_coef,
        next_norm.weight,
        eps,
        shared=shared,
        shared_scale=shared_scale,
    )

    # Split across PP stage boundary: stage s runs next_weight=None, hands FP32
    # residual via PPBuffered (hidden_states + zero_residual), and stage s+1
    # applies its first layer's attention_norm.
    stage_res, _ = ergo_residual_norm(
        branch,
        residual,
        post_w,
        b_coef,
        r_coef,
        None,
        eps,
        shared=shared,
        shared_scale=shared_scale,
    )
    handoff = stage_res + torch.zeros_like(stage_res)
    next_in = next_norm(handoff, out_dtype=torch.bfloat16)

    assert torch.equal(ref_res, handoff)
    assert torch.equal(ref_next, next_in)


def test_pp_dspark_producer_validation_gate(monkeypatch) -> None:
    """W16-P1b: ERGO_PP_DSPARK_PRODUCER default-OFF rejects dspark; opt-in
    admits PP=16 DSpark KV producers with carried=2 (depth<=2) and fails
    closed on depth=3, consumers, or non-dspark methods."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.platforms.pp_validation import (
        validate_pipeline_parallel_config,
    )

    layer_types = [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ] * 16

    def _cfg(*, method: str = "dspark", is_producer: bool = True):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=16,
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
            ),
            model_config=SimpleNamespace(
                architectures=["ErgoForCausalLM"],
                hf_text_config=SimpleNamespace(
                    layer_types=layer_types,
                    index_topk=None,
                ),
            ),
            kv_transfer_config=SimpleNamespace(
                kv_connector="TPURaidenConnector",
                is_kv_producer=is_producer,
                is_kv_consumer=not is_producer,
            ),
            speculative_config=SimpleNamespace(
                method=method,
                num_speculative_tokens=7,
            ),
            scheduler_config=SimpleNamespace(async_scheduling=False),
        )

    monkeypatch.setattr(envs, "TPU_PP_HANDOFF_DEPTH", 2)
    monkeypatch.delenv("ERGO_PP_DSPARK_PRODUCER", raising=False)
    with pytest.raises(NotImplementedError, match="ERGO_PP_DSPARK_PRODUCER=1"):
        validate_pipeline_parallel_config(_cfg())

    monkeypatch.setenv("ERGO_PP_DSPARK_PRODUCER", "1")
    validate_pipeline_parallel_config(_cfg())

    monkeypatch.setattr(envs, "TPU_PP_HANDOFF_DEPTH", 3)
    with pytest.raises(ValueError, match="TPU_PP_HANDOFF_DEPTH"):
        validate_pipeline_parallel_config(_cfg())

    monkeypatch.setattr(envs, "TPU_PP_HANDOFF_DEPTH", 2)
    with pytest.raises(NotImplementedError):
        validate_pipeline_parallel_config(_cfg(is_producer=False))
    with pytest.raises(NotImplementedError):
        validate_pipeline_parallel_config(_cfg(method="eagle"))


def test_pp_dspark_aux_packed_carry_across_16_stages() -> None:
    """W16-P1b: packed [T, 5*H] dspark_aux tensor preserves exact layer
    captures (2, 17, 32, 47, 62) across a 16-stage pipeline."""
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.spec_decode.utils import normalize_draft_config

    class _FakeDraftCfg:
        def to_dict(self):
            return {
                "dflash_config": {
                    "mask_token_id": 4,
                    "target_layer_ids": [1, 16, 31, 46, 61],
                }
            }

    norm = normalize_draft_config(_FakeDraftCfg())
    aux_layers = tuple(int(i) + 1 for i in norm["target_layer_ids"])
    assert aux_layers == (2, 17, 32, 47, 62)
    layer_to_slot = {lid: idx for idx, lid in enumerate(aux_layers)}

    torch.manual_seed(16)
    t, h = 8, 32
    expected = {lid: torch.randn(t, h, dtype=torch.bfloat16) for lid in aux_layers}

    carried: torch.Tensor | None = None
    final_slots: list[torch.Tensor] | None = None
    for stage in range(16):
        start, end = stage * 4, (stage + 1) * 4
        if stage == 0:
            slots = [torch.zeros(t, h, dtype=torch.bfloat16) for _ in aux_layers]
        else:
            assert carried is not None
            slots = list(carried.split(h, dim=-1))
        for lid in range(start, end):
            slot_idx = layer_to_slot.get(lid)
            if slot_idx is not None:
                slots[slot_idx] = expected[lid]
        if stage < 15:
            carried = torch.cat(slots, dim=-1)
            assert carried.shape == (t, 5 * h)
        else:
            final_slots = slots

    assert final_slots is not None
    assert len(final_slots) == 5
    for idx, lid in enumerate(aux_layers):
        assert torch.equal(final_slots[idx], expected[lid])


def test_ergo_config_allow_pp_opt_in(monkeypatch) -> None:
    """W16-P1c: TPUErgoConfig rejects PP>1 by default and admits it under ERGO_ALLOW_PP=1."""
    from vllm_torchtpu.models.ergo.config import TPUErgoConfig

    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=16,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            data_parallel_size=1,
            enable_expert_parallel=False,
            expert_placement_strategy="linear",
        )
    )
    monkeypatch.delenv("ERGO_ALLOW_PP", raising=False)
    with pytest.raises(ValueError, match="ERGO_ALLOW_PP=1"):
        TPUErgoConfig.verify_and_update_config(cfg)

    monkeypatch.setenv("ERGO_ALLOW_PP", "1")
    TPUErgoConfig.verify_and_update_config(cfg)


def test_hybrid_kv_draft_group_size_pp16_single_storage(monkeypatch) -> None:
    """W16-P1i: TPU_HYBRID_KV_DRAFT_GROUP_SIZE=1 splits the 5-layer DSpark bucket
    into 5 1-layer groups so PP=16 Worker_PP15 allocates 1 storage/block instead
    of 5 (default 0 preserves 9-group behavior)."""
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    from vllm_torchtpu.spec_decode.kv_group_patch import (
        parse_hybrid_kv_draft_group_size,
        patch_vllm_hybrid_kv_group_size,
    )

    torch = pytest.importorskip("torch")
    patch_vllm_hybrid_kv_group_size()

    kv_spec: dict[str, object] = {}
    for layer in range(64):
        name = f"model.layers.{layer}.attention.attn"
        if layer % 4 == 3:
            kv_spec[name] = FullAttentionSpec(
                block_size=512,
                num_kv_heads=8,
                head_size=128,
                dtype=torch.float8_e4m3fn,
            )
        else:
            kv_spec[name] = SlidingWindowSpec(
                block_size=512,
                num_kv_heads=8,
                head_size=128,
                dtype=torch.float8_e4m3fn,
                sliding_window=512,
            )
    for layer in range(64, 69):
        kv_spec[f"model.layers.{layer}.self_attn.attn"] = SlidingWindowSpec(
            block_size=512,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            sliding_window=32768,
        )

    monkeypatch.setenv("TPU_HYBRID_KV_GROUP_SIZE", "8")
    monkeypatch.delenv("TPU_HYBRID_KV_DRAFT_GROUP_SIZE", raising=False)
    assert parse_hybrid_kv_draft_group_size() is None
    groups_default = kv_cache_planning._get_kv_cache_groups_uniform_page_size(kv_spec)
    assert len(groups_default) == 9
    assert sorted(len(g.layer_names) for g in groups_default) == [5, 8, 8, 8, 8, 8, 8, 8, 8]

    monkeypatch.setenv("TPU_HYBRID_KV_DRAFT_GROUP_SIZE", "1")
    assert parse_hybrid_kv_draft_group_size() == 1
    groups_split = kv_cache_planning._get_kv_cache_groups_uniform_page_size(kv_spec)
    assert len(groups_split) == 13
    assert sorted(len(g.layer_names) for g in groups_split) == (
        [1, 1, 1, 1, 1, 8, 8, 8, 8, 8, 8, 8, 8]
    )
    # Every PP=16 stage (including Worker_PP15 with layers 60..63 + 64..68)
    # must have at most 1 local layer per KV group (storages == 1).
    for stage in range(16):
        local = {f"model.layers.{l}.attention.attn" for l in range(stage * 4, (stage + 1) * 4)}
        if stage == 15:
            local |= {f"model.layers.{l}.self_attn.attn" for l in range(64, 69)}
        assert max(sum(1 for ln in g.layer_names if ln in local) for g in groups_split) == 1

    monkeypatch.setenv("TPU_HYBRID_KV_DRAFT_GROUP_SIZE", "bad")
    with pytest.raises(ValueError, match="TPU_HYBRID_KV_DRAFT_GROUP_SIZE"):
        parse_hybrid_kv_draft_group_size()
