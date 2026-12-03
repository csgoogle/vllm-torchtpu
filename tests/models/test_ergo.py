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
"""CPU-runnable unit tests for Amazon Ergo onboarding on TPU."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_torchtpu.model_loader_patches import (
    _contiguous_expert_slice,
    _stacked_expert_byte_slice,
)


def test_contiguous_expert_slice() -> None:
    assert _contiguous_expert_slice(set()) is None
    assert _contiguous_expert_slice({0, 1, 2, 3}) == (0, 4)
    assert _contiguous_expert_slice({16, 17, 18, 19}) == (16, 20)
    assert _contiguous_expert_slice({0, 2, 3}) is None


def test_stacked_expert_byte_slice_ep16_and_ep32() -> None:
    # Ergo-mxfp8 up_proj: [256, 4096, 8192] F8_E4M3 (1 byte/elem = 8,589,934,592 B)
    full_bytes = 256 * 4096 * 8192
    meta = SimpleNamespace(
        name="layers.1.feed_forward.up_proj",
        shape=[256, 4096, 8192],
    )
    # EP=16 rank 3 -> experts [48, 64)
    res = _stacked_expert_byte_slice(meta, full_bytes, (48, 64))
    assert res is not None
    lead, kept, trail, sliced = res
    row_bytes = 4096 * 8192
    assert lead == 48 * row_bytes
    assert kept == 16 * row_bytes
    assert trail == (256 - 64) * row_bytes
    assert lead + kept + trail == full_bytes
    assert sliced.shape == [16, 4096, 8192]
    # Original metadata is not mutated.
    assert meta.shape == [256, 4096, 8192]

    # EP=32 rank 0 -> experts [0, 8) on expert_output_norm.scale [256, 8192] F32
    norm_meta = SimpleNamespace(
        name="layers.1.feed_forward.expert_output_norm.scale",
        shape=(256, 8192),
    )
    norm_bytes = 256 * 8192 * 4
    res2 = _stacked_expert_byte_slice(norm_meta, norm_bytes, (0, 8))
    assert res2 is not None
    lead2, kept2, trail2, sliced2 = res2
    assert lead2 == 0
    assert kept2 == 8 * 8192 * 4
    assert trail2 == 248 * 8192 * 4
    assert sliced2.shape == (8, 8192)

    # Non-Ergo tensor and full-range slice are untouched.
    dense_meta = SimpleNamespace(
        name="layers.1.attention.wqkv.weight",
        shape=[10240, 8192],
    )
    assert _stacked_expert_byte_slice(dense_meta, 10240 * 8192 * 2, (0, 16)) is None
    assert _stacked_expert_byte_slice(meta, full_bytes, (0, 256)) is None


def test_ergo_hf_config_predicates() -> None:
    pytest.importorskip("transformers")
    from vllm_torchtpu.models.ergo.hf_config import ErgoConfig

    cfg = ErgoConfig(
        hidden_size=8192,
        num_hidden_layers=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        num_experts=256,
        num_experts_per_tok=8,
        num_dense_blocks=1,
    )
    assert cfg.model_type == "ergo"
    assert cfg.head_dtype == "float32"
    # Every 4th layer (1-indexed: 3, 7, ..., 63) is global NoPE; others local SWA.
    global_layers = [i for i in range(64) if not cfg.is_local_layer(i)]
    assert global_layers == list(range(3, 64, 4))
    assert not cfg.is_moe_layer(0)
    assert all(cfg.is_moe_layer(i) for i in range(1, 64))


def test_ergo_residual_norm_preserving_stability() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import ErgoResidual

    scales = torch.tensor(
        [-50.0, -10.0, -1.0, 0.0, 0.5, 0.999, 1.0, 5.0, 20.0, 50.0],
        dtype=torch.float32,
    )
    res = ErgoResidual(len(scales))
    res.scale.data.copy_(scales)
    res.process_weights_after_loading()

    assert torch.isfinite(res.branch_coefficient).all()
    assert torch.isfinite(res.residual_coefficient).all()
    norm_sq = res.branch_coefficient.square() + res.residual_coefficient.square()
    torch.testing.assert_close(norm_sq, torch.ones_like(norm_sq), atol=1e-6, rtol=1e-6)


def test_ergo_residual_norm_matches_upstream_bf16_rounding() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import ergo_residual_norm

    torch.manual_seed(0)
    t, h = 4, 128
    eps = 1e-12
    branch = torch.randn(t, h, dtype=torch.bfloat16)
    shared = torch.randn(t, h, dtype=torch.bfloat16)
    shared_scale = torch.randn(h, dtype=torch.float32)
    residual = torch.randn(t, h, dtype=torch.float32)
    post_w = torch.randn(h, dtype=torch.float32)
    b_coef = torch.full((h,), 0.6, dtype=torch.float32)
    r_coef = torch.full((h,), 0.8, dtype=torch.float32)
    next_w = torch.randn(h, dtype=torch.float32)

    res_out, next_in = ergo_residual_norm(
        branch,
        residual,
        post_w,
        b_coef,
        r_coef,
        next_w,
        eps,
        shared=shared,
        shared_scale=shared_scale,
    )

    # Step-by-step reference matching vllm/models/ergo/nvidia/ops/norm.py
    s = shared.float()
    s_rms = torch.sqrt((s * s).sum(dim=-1, keepdim=True) / h + eps)
    s_norm = (s / s_rms * shared_scale).to(torch.bfloat16).float()
    b = (branch.float() + s_norm).to(torch.bfloat16).float()
    b_rstd = torch.rsqrt((b * b).sum(dim=-1, keepdim=True) / h + eps)
    b_post = b * b_rstd * post_w
    ref_res = b_coef * b_post + r_coef * residual
    ref_rstd = torch.rsqrt((ref_res * ref_res).sum(dim=-1, keepdim=True) / h + eps)
    ref_next = (ref_res * ref_rstd * next_w).to(torch.bfloat16)

    torch.testing.assert_close(res_out, ref_res, atol=1e-6, rtol=1e-6)
    assert torch.equal(next_in, ref_next)


def test_ergo_post_expert_finalize_and_ep_equivalence() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import ergo_post_expert_finalize

    torch.manual_seed(42)
    tokens, topk, hidden, num_experts = 5, 4, 64, 16
    eps = 1e-12
    rows = torch.randn(tokens, topk, hidden, dtype=torch.bfloat16)
    scales = torch.randn(num_experts, hidden, dtype=torch.float32)
    topk_ids = torch.randint(0, num_experts, (tokens, topk), dtype=torch.int32)
    topk_weights = torch.rand(tokens, topk, dtype=torch.float32)

    # Full non-EP output.
    full = ergo_post_expert_finalize(
        rows, scales, topk_weights, topk_ids, eps, round_routes=True
    )

    # Reference scalar loop matching upstream _post_expert_finalize_loop_kernel.
    ref = torch.zeros(tokens, hidden, dtype=torch.float32)
    for t in range(tokens):
        for k in range(topk):
            e = int(topk_ids[t, k])
            x = rows[t, k].float()
            y = x * torch.rsqrt((x * x).mean() + eps) * scales[e]
            y = y.to(torch.bfloat16).float()
            ref[t] += y * topk_weights[t, k]
    torch.testing.assert_close(full, ref, atol=1e-5, rtol=1e-5)

    # EP=4 equivalence: sum of 4 disjoint rank partials equals non-EP output.
    ep_size = 4
    per_rank = num_experts // ep_size
    ep_sum = torch.zeros_like(full)
    for rank in range(ep_size):
        start = rank * per_rank
        local_scales = scales[start : start + per_rank]
        owned = (topk_ids >= start) & (topk_ids < start + per_rank)
        masked_rows = rows.masked_fill(~owned.unsqueeze(-1), 0)
        partial = ergo_post_expert_finalize(
            masked_rows,
            local_scales,
            topk_weights,
            topk_ids,
            eps,
            experts_start=torch.tensor(start, dtype=torch.int32),
            round_routes=True,
        )
        ep_sum += partial
    torch.testing.assert_close(ep_sum, full, atol=1e-5, rtol=1e-5)


def test_ergo_cpu_reference_relu2_mxfp8_and_requant() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.layers.adapter.quantization.mxfp8 import (
        _requantize_mxfp8_weight,
        _to_gmm_scale,
    )
    from vllm_torchtpu.layers.core.quantization import (
        dequantize_tensor,
        e8m0_to_fp32_bits,
        quantize_tensor,
    )
    from vllm_torchtpu.models.ergo.layers import selected_ergo_expert_outputs_cpu

    torch.manual_seed(7)
    # Verify UE8M0 bit decoding edge cases.
    u8 = torch.tensor([0, 126, 127, 128, 254], dtype=torch.uint8)
    decoded = e8m0_to_fp32_bits(u8)
    expected = torch.tensor([2.0**-127, 0.5, 1.0, 2.0, 2.0**127], dtype=torch.float32)
    torch.testing.assert_close(decoded, expected, atol=0.0, rtol=0.0)

    # Verify MXFP8 block-32 CPU expert rows against explicit BF16 dequant.
    num_experts, hidden, inter, tokens, topk = 4, 128, 64, 3, 2
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, 3], [2, 0]], dtype=torch.int32)
    w1_f = torch.randn(num_experts, inter, hidden, dtype=torch.float32)
    w2_f = torch.randn(num_experts, hidden, inter, dtype=torch.float32)
    w1_q, w1_s_u8 = quantize_tensor(
        w1_f, torch.float8_e4m3fn, axis=-1, block_size=32, use_ue8m0=True
    )
    w2_q, w2_s_u8 = quantize_tensor(
        w2_f, torch.float8_e4m3fn, axis=-1, block_size=32, use_ue8m0=True
    )

    # Checkpoint layout vs K-major processed layout must match.
    rows_ckpt = selected_ergo_expert_outputs_cpu(x, ids, w1_q, w2_q, w1_s_u8, w2_s_u8)
    w1_kmajor = w1_q.transpose(1, 2).contiguous()
    w2_kmajor = w2_q.transpose(1, 2).contiguous()
    w1_s_4d = _to_gmm_scale(e8m0_to_fp32_bits(w1_s_u8))
    w2_s_4d = _to_gmm_scale(e8m0_to_fp32_bits(w2_s_u8))
    rows_kmajor = selected_ergo_expert_outputs_cpu(
        x, ids, w1_kmajor, w2_kmajor, w1_s_4d, w2_s_4d
    )
    torch.testing.assert_close(rows_ckpt, rows_kmajor, atol=0.0, rtol=0.0)

    # Requantize block-32 -> block-128 preserves shape and stays close.
    w1_req, s1_req = _requantize_mxfp8_weight(w1_q, e8m0_to_fp32_bits(w1_s_u8), 128)
    assert w1_req.shape == (num_experts, hidden, inter)
    assert s1_req.shape == (num_experts, hidden // 128, 1, inter)
    w1_orig_deq = dequantize_tensor(
        w1_q, e8m0_to_fp32_bits(w1_s_u8), axis=-1, out_dtype=torch.float32
    ).transpose(1, 2)
    w1_req_deq = dequantize_tensor(
        w1_req, s1_req.squeeze(2), axis=1, out_dtype=torch.float32
    )
    cos = torch.nn.functional.cosine_similarity(
        w1_orig_deq.flatten(), w1_req_deq.flatten(), dim=0
    )
    assert float(cos) > 0.99


def test_ergo_weights_mapper_and_transpose_in_out() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM

    mapper = ErgoForCausalLM.hf_to_vllm_mapper
    cases = {
        "tok_embeddings.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
        "layers.0.attention.wqkv.weight": "model.layers.0.attention.wqkv.weight",
        "layers.1.feed_forward.gate_kernel": "model.layers.1.feed_forward.gate.weight",
        "layers.1.feed_forward.shared_up_proj": (
            "model.layers.1.feed_forward.shared_up_proj.weight"
        ),
        "layers.1.feed_forward.shared_down_proj": (
            "model.layers.1.feed_forward.shared_down_proj.weight"
        ),
        "layers.1.feed_forward.expert_output_norm.scale": (
            "model.layers.1.feed_forward.expert_output_norm.scale"
        ),
        "layers.1.feed_forward.up_proj": "model.layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.up_proj_scale": (
            "model.layers.1.feed_forward.up_proj_scale"
        ),
    }
    for src, expected in cases.items():
        assert mapper._map_name(src) == expected

    sample = [
        ("layers.1.feed_forward.gate_kernel", torch.zeros(8, 4)),
        ("layers.1.feed_forward.shared_up_proj", torch.zeros(8, 16)),
        ("layers.1.feed_forward.shared_down_proj", torch.zeros(16, 8)),
        ("layers.1.attention.wo.weight", torch.zeros(8, 8)),
    ]
    out = dict(ErgoForCausalLM._transpose_in_out(sample))
    assert out["layers.1.feed_forward.gate_kernel"].shape == (4, 8)
    assert out["layers.1.feed_forward.shared_up_proj"].shape == (16, 8)
    assert out["layers.1.feed_forward.shared_down_proj"].shape == (8, 16)
    assert out["layers.1.attention.wo.weight"].shape == (8, 8)
