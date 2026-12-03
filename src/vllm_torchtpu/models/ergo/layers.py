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
"""Ergo FP32 norms, norm-preserving gated residual, and MoE finalize helpers.

Matches the exact numerical formulas and BF16 rounding boundaries of upstream
``vllm/models/ergo/nvidia/{norm.py,ops/norm.py}`` and
``vllm/model_executor/layers/fused_moe/post_expert_norm.py`` (vLLM PR #71117),
expressed as pure PyTorch ops for XLA fusion on TPU.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from vllm_torchtpu.layers.core.quantization import (
    dequantize_mxfp4_packed,
    dequantize_tensor,
    e8m0_to_fp32_bits,
)


class ErgoRMSNorm(nn.Module):
    """FP32 RMSNorm with explicit FP32 variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_size, dtype=torch.float32), requires_grad=False
        )

    def forward(
        self,
        x: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x_f32 = x.float()
        rstd = torch.rsqrt(
            x_f32.square().mean(dim=-1, keepdim=True) + self.variance_epsilon
        )
        y = x_f32 * rstd * self.weight.float()
        return y.to(out_dtype or x.dtype)


class ErgoNormScale(nn.Module):
    """A norm weight stored under the checkpoint's ``<name>.scale``."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.ones(shape, dtype=torch.float32), requires_grad=False
        )


class ErgoResidual(nn.Module):
    """Coefficients of ``sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual``."""

    branch_coefficient: torch.Tensor
    residual_coefficient: torch.Tensor

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(
            torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer(
            "branch_coefficient",
            torch.full((hidden_size,), 0.5, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "residual_coefficient",
            torch.full((hidden_size,), 0.75**0.5, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        scale = self.scale.data.float()
        sigmoid = torch.sigmoid(scale)
        self.branch_coefficient = sigmoid
        # The large-scale form avoids cancellation in 1 - sigmoid^2.
        self.residual_coefficient = torch.where(
            scale < 1.0,
            torch.sqrt(1.0 - sigmoid * sigmoid),
            sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
        )


def ergo_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary in FP32, matching upstream ``ops/norm.py``:

    1. Optional shared expert:
       ``shared = bf16(shared / rms(shared) * shared_scale)``
       ``branch = bf16(branch + shared)``
    2. Post-sublayer RMSNorm:
       ``branch = rms_norm_f32(branch) * post_weight``
    3. Gated FP32 residual mix:
       ``residual_out = branch_coef * branch + residual_coef * residual``
    4. Next sublayer input norm:
       ``next_input = bf16(rms_norm_f32(residual_out) * next_weight)``

    Returns:
        ``(residual_out_fp32, next_input_in_branch_dtype)``.
    """
    branch_dtype = branch.dtype
    b = branch.float()
    if shared is not None:
        assert shared_scale is not None
        s = shared.float()
        s_rms = torch.sqrt(s.square().mean(dim=-1, keepdim=True) + eps)
        s = (s / s_rms * shared_scale.float()).to(branch_dtype).float()
        b = (b + s).to(branch_dtype).float()

    b_rstd = torch.rsqrt(b.square().mean(dim=-1, keepdim=True) + eps)
    b = b * b_rstd * post_weight.float()

    residual_out = (
        branch_coef.float() * b + residual_coef.float() * residual.float()
    )
    next_rstd = torch.rsqrt(residual_out.square().mean(dim=-1, keepdim=True) + eps)
    next_input = (residual_out * next_rstd * next_weight.float()).to(branch_dtype)
    return residual_out, next_input


def ergo_post_expert_finalize(
    rows: torch.Tensor,
    expert_output_norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    eps: float,
    *,
    experts_start: torch.Tensor | None = None,
    round_routes: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Per-expert RMSNorm + top-k weighted sum over ``rows [T, K, H]``.

    Matches upstream ``fused_post_expert_finalize(..., round_routes=True)``.
    When ``experts_start`` is provided (EP), routes pointing to remote experts
    are masked to zero so only locally owned experts contribute to this rank's
    partial sum.
    """
    local_num_experts = expert_output_norm_scale.shape[0]
    if experts_start is not None:
        local_ids = topk_ids - experts_start
        local_mask = (local_ids >= 0) & (local_ids < local_num_experts)
        safe_ids = local_ids.clamp(0, local_num_experts - 1)
    else:
        local_mask = None
        safe_ids = topk_ids

    scale = expert_output_norm_scale[safe_ids.long()].float()
    x = rows.float()
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    y = x * rstd * scale
    if round_routes:
        y = y.to(rows.dtype).float()
    if local_mask is not None:
        y = torch.where(local_mask.unsqueeze(-1), y, torch.zeros_like(y))
    acc = (y * topk_weights.float().unsqueeze(-1)).sum(dim=1)
    return acc if out_dtype is None else acc.to(out_dtype)


def selected_ergo_expert_outputs_cpu(
    x: torch.Tensor,
    ids: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    *,
    is_mxfp4_packed: bool = False,
) -> torch.Tensor:
    """CPU reference for non-gated ReLU² expert rows ``[T, K, H]``.

    Supports BF16 weights (K-major ``[E, K, N]`` or checkpoint ``[E, N, K]``),
    MXFP8 (``[E, K, N]`` FP8 + ``[E, K//B, 1, N]`` FP32 scale, or checkpoint
    ``[E, N, K]`` + ``[E, N, K//32]`` UE8M0), and packed MXFP4.
    """
    tokens, top_k = ids.shape
    flat_ids = ids.reshape(-1).long()
    inputs = x[:, None, :].expand(-1, top_k, -1).reshape(-1, 1, x.shape[-1])

    def _materialize_kmajor(
        w: torch.Tensor, s: torch.Tensor | None, in_dim: int
    ) -> torch.Tensor:
        if is_mxfp4_packed:
            assert s is not None
            w_f = dequantize_mxfp4_packed(w, s, axis=-1, out_dtype=x.dtype)
            return w_f.transpose(1, 2).contiguous()
        if s is not None:
            if s.dtype == torch.uint8:
                s_f = e8m0_to_fp32_bits(s)
                w_f = dequantize_tensor(w, s_f, axis=-1, out_dtype=x.dtype)
                return w_f.transpose(1, 2).contiguous()
            # Processed K-major layout: w [E, K, N], s [E, num_blocks, 1, N]
            s_3d = s.squeeze(2) if s.ndim == 4 else s
            return dequantize_tensor(w, s_3d, axis=1, out_dtype=x.dtype)
        # Unquantized: K-major has shape[1] == in_dim.
        if w.shape[1] == in_dim:
            return w.to(x.dtype)
        return w.transpose(1, 2).to(x.dtype).contiguous()

    w1_mat = _materialize_kmajor(w1, w1_scale, x.shape[-1])
    inter = w1_mat.shape[-1]
    w2_mat = _materialize_kmajor(w2, w2_scale, inter)

    up = torch.bmm(inputs, w1_mat.index_select(0, flat_ids))
    activated = F.relu(up.float()).square().to(x.dtype)
    rows = torch.bmm(activated, w2_mat.index_select(0, flat_ids))
    return rows.reshape(tokens, top_k, x.shape[-1])
