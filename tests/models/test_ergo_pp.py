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
