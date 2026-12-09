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
"""Unit tests for Wave-16 P2d (ERGO_SP_FP8_MOE_AG) and P2e (ERGO_SP_PACKED_ROUTER_AG)."""

from __future__ import annotations

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.models.ergo import model as ergo_model


def test_sp_gather_router_packed_bit_exact_with_and_without_scale():
    """Packed FP32 router AG round-trips weights, int32 expert IDs, and scales 0-ULP."""
    torch.manual_seed(0)
    t_sp, tp_size, top_k = 16, 4, 8
    num_tokens = t_sp * tp_size
    weights_shards = [torch.rand(t_sp, top_k, dtype=torch.float32) for _ in range(tp_size)]
    ids_shards = [
        torch.randint(0, 256, (t_sp, top_k), dtype=torch.int32) for _ in range(tp_size)
    ]
    scale_shards = [
        (torch.rand(t_sp, 1, dtype=torch.float32) + 1e-4) for _ in range(tp_size)
    ]

    calls = 0

    def fake_all_gather(tensor: torch.Tensor, n_tok: int) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert n_tok == num_tokens
        return torch.cat([tensor] * tp_size, dim=0)

    with mock.patch.object(
        ergo_model.dense_sequence_parallel,
        "all_gather_tokens",
        side_effect=fake_all_gather,
    ):
        w_full, id_full, extra = ergo_model._sp_gather_router_packed(
            weights_shards[0], ids_shards[0], num_tokens
        )
        assert calls == 1
        assert extra is None
        assert w_full.dtype == torch.float32
        assert id_full.dtype == torch.int32
        assert torch.equal(w_full[:t_sp], weights_shards[0])
        assert torch.equal(id_full[:t_sp], ids_shards[0])

        w_full2, id_full2, s_full2 = ergo_model._sp_gather_router_packed(
            weights_shards[0],
            ids_shards[0],
            num_tokens,
            extra_f32_col=scale_shards[0],
        )
        assert calls == 2
        assert s_full2 is not None
        assert s_full2.shape == (num_tokens, 1)
        assert s_full2.dtype == torch.float32
        assert torch.equal(w_full2[:t_sp], weights_shards[0])
        assert torch.equal(id_full2[:t_sp], ids_shards[0])
        assert torch.equal(s_full2[:t_sp], scale_shards[0])


def test_fp8_activations_quantize_dequantize_jax_roundtrip():
    """_quantize_fp8_activations_jax -> _dequantize_fp8_activations_jax preserves row scale."""
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (32, 128), dtype=jnp.bfloat16) * jnp.linspace(
        0.1, 10.0, 32, dtype=jnp.bfloat16
    )[:, None]
    x_q, x_scale = fp8_linear_op._quantize_fp8_activations_jax(x)
    assert x_q.dtype == jnp.uint8
    assert x_q.shape == x.shape
    assert x_scale.dtype == jnp.float32
    assert x_scale.shape == (32, 1)

    x_rec = fp8_linear_op._dequantize_fp8_activations_jax(x_q, x_scale)
    assert x_rec.dtype == jnp.bfloat16
    assert x_rec.shape == x.shape

    x_np = np.asarray(x, dtype=np.float32)
    rec_np = np.asarray(x_rec, dtype=np.float32)
    cos = float(
        np.sum(x_np * rec_np)
        / (np.linalg.norm(x_np) * np.linalg.norm(rec_np) + 1e-12)
    )
    assert cos > 0.998, f"FP8 round-trip cosine similarity too low: {cos}"


def test_flags_default_off(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ERGO_SP_FP8_MOE_AG", raising=False)
    monkeypatch.delenv("ERGO_SP_PACKED_ROUTER_AG", raising=False)
    assert ergo_model._env_bool("ERGO_SP_FP8_MOE_AG", False) is False
    assert ergo_model._env_bool("ERGO_SP_PACKED_ROUTER_AG", False) is False
