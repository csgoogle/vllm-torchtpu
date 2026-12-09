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
"""W16-P2c (``ERGO_PREFILL_REPLICATED_SHARED``): replicated shared expert on SP prefill."""

from __future__ import annotations

import pytest


def test_replicated_shared_flag_default_off(monkeypatch) -> None:
    pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import sp_replicated_shared_enabled

    monkeypatch.delenv("ERGO_PREFILL_REPLICATED_SHARED", raising=False)
    assert sp_replicated_shared_enabled() is False
    monkeypatch.setenv("ERGO_PREFILL_REPLICATED_SHARED", "1")
    assert sp_replicated_shared_enabled() is True
    monkeypatch.setenv("ERGO_PREFILL_REPLICATED_SHARED", "0")
    assert sp_replicated_shared_enabled() is False


def test_replicated_shared_matches_tp_sharded_rs() -> None:
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    torch.manual_seed(42)
    tp = 16
    t_total, h, inter = 64, 128, 256
    t_sp = t_total // tp
    x_full = torch.randn(t_total, h, dtype=torch.bfloat16)
    w_up = torch.randn(inter, h, dtype=torch.bfloat16) * 0.05
    w_down = torch.randn(h, inter, dtype=torch.bfloat16) * 0.05

    # Reference: ColumnParallel shared_up_proj + RowParallel shared_down_proj
    # on x_full [T, H], followed by reduce-scatter across TP ranks.
    partial_sum = torch.zeros(t_total, h, dtype=torch.float32)
    chunk_inter = inter // tp
    for r in range(tp):
        w_up_r = w_up[r * chunk_inter : (r + 1) * chunk_inter]
        w_down_r = w_down[:, r * chunk_inter : (r + 1) * chunk_inter]
        up_r = F.linear(x_full, w_up_r)
        act_r = F.relu(up_r.float()).square().to(torch.bfloat16)
        partial_sum = partial_sum + F.linear(act_r, w_down_r).float()
    ref_out = partial_sum.to(torch.bfloat16)

    # Replicated shared expert: each TP rank computes on its own x_sp [T/TP, H]
    # with full (w_up, w_down) and zero reduce-scatter.
    rep_shards = []
    for r in range(tp):
        x_sp = x_full[r * t_sp : (r + 1) * t_sp]
        up_sp = F.linear(x_sp, w_up)
        act_sp = F.relu(up_sp.float()).square().to(torch.bfloat16)
        rep_shards.append(F.linear(act_sp, w_down))
    rep_out = torch.cat(rep_shards, dim=0)

    cos = F.cosine_similarity(
        ref_out.float().reshape(-1), rep_out.float().reshape(-1), dim=0
    ).item()
    max_abs = (ref_out.float() - rep_out.float()).abs().max().item()
    assert cos > 0.99999, f"cos={cos}"
    assert max_abs < 0.05, f"max_abs={max_abs}"


def test_duplicate_replicated_shared_weight_stream() -> None:
    torch = pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM

    w_up = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    w_down = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    w_other = torch.ones(2, 2)
    raw = [
        ("layers.1.feed_forward.shared_up_proj", w_up),
        ("layers.1.feed_forward.shared_down_proj", w_down),
        ("layers.1.attention.wo.weight", w_other),
    ]
    transposed = list(ErgoForCausalLM._transpose_in_out(raw))
    duped = dict(ErgoForCausalLM._duplicate_replicated_shared(None, transposed))
    assert "layers.1.feed_forward.shared_up_proj" in duped
    assert "layers.1.feed_forward.shared_up_proj_rep.weight" in duped
    assert "layers.1.feed_forward.shared_down_proj" in duped
    assert "layers.1.feed_forward.shared_down_proj_rep.weight" in duped
    assert duped["layers.1.feed_forward.shared_up_proj_rep.weight"].shape == (4, 3)
    assert duped["layers.1.feed_forward.shared_down_proj_rep.weight"].shape == (3, 4)
    assert torch.equal(
        duped["layers.1.feed_forward.shared_up_proj"],
        duped["layers.1.feed_forward.shared_up_proj_rep.weight"],
    )
    assert torch.equal(
        duped["layers.1.feed_forward.shared_down_proj"],
        duped["layers.1.feed_forward.shared_down_proj_rep.weight"],
    )
    assert len(duped) == 5
