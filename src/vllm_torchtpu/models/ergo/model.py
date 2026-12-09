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
"""Amazon Ergo MoE text model on TPU.

Upstream source: ``vllm/models/ergo/nvidia/`` (vLLM PR #71117).

TPU architecture notes:
- Keeps the FP32 residual stream, FP32 sandwich norms, norm-preserving gated
  residual (``ErgoResidual``), and exact BF16 rounding points from upstream.
- Shares a single FP32 interleaved (``is_neox_style=False``) RoPE module across
  all 48 local SWA-512 layers to avoid duplicating a 512 MB ``[1M, 128]``
  cos/sin table 48 times (and allocates 0 B when ``tpu_rope_in_graph=true``).
- Every 4th layer (1-indexed: layers 3, 7, ..., 63) is full causal NoPE.
- Layer 0 is a dense non-gated ReLU² MLP; layers 1..63 are 256-expert top-8
  non-gated ReLU² MoE with sigmoid + router bias + ``routed_scaling_factor``,
  per-expert output RMSNorm (``expert_output_norm.scale``) applied before the
  weighted sum via ``fused_moe_gmm(..., return_rows=True)``, plus a TP-sharded
  shared expert.
- Supports ``Ergo-mxfp8`` (native block-32 MXFP8 or optional requantized FP8),
  ``Ergo`` (native block-32/requantized MXFP4), and ``Ergo-bf16`` (unquantized
  BF16).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional as F
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, RoutedExperts
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_layers,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.sequence import IntermediateTensors

import vllm_torchtpu.envs as envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed import small_all_reduce_op
from vllm_torchtpu.layers.adapter import (
    dense_sequence_parallel,
    moe_routing,
    token_padding,
)
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    KEEP_VLLM_LAYOUT_ATTR,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import VllmMxfp4MoEMethod
from vllm_torchtpu.layers.adapter.quantization.mxfp8 import (
    VllmMxFp8Config,
    VllmMxFp8MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.moe_reference_parity import get_moe_reference_parity

from . import fused_residual_norm
from .layers import (
    ErgoDirectTPAllReduce,
    ErgoEPDirectWriteCombine,
    ErgoEPRaggedA2AMoE,
    ErgoNormScale,
    ErgoResidual,
    ErgoRMSNorm,
    ErgoSPHierAllGather,
    ErgoSPHierReduceScatter,
    ErgoSPUlyssesA2A,
    ergo_post_expert_finalize,
    ergo_residual_norm,
    maybe_enable_shared_expert_w8a16,
    sp_replicated_shared_enabled,
    sp_ulysses_wo_enabled,
    pack_ergo_dp_moe_inputs,
    pack_ergo_dp_moe_inputs_fp8,
    replicate_ergo_moe_weights_over_ep,
    resolve_ergo_expert_placement,
    selected_ergo_expert_outputs_cpu,
    unpack_ergo_dp_moe_inputs,
    unpack_ergo_dp_moe_inputs_fp8,
)

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts
    from vllm_torchtpu.models.ergo.hf_config import ErgoConfig


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Ergo pre-quantized MXFP8/MXFP4 checkpoints quantize only routed experts;
    attention, dense FFN, and shared-expert linears stay BF16."""
    if isinstance(quant_config, VllmMxFp8Config):
        return VllmUnquantizedConfig()
    if quant_config is None:
        return VllmUnquantizedConfig()
    return quant_config


def _sp_reduce_scatter(
    tensor: torch.Tensor,
    sp_hierrs_tc: ErgoSPHierReduceScatter | None,
    *,
    routed: bool = False,
) -> torch.Tensor:
    if sp_hierrs_tc is not None and sp_hierrs_tc.armed:
        return sp_hierrs_tc(tensor, routed=routed)
    return tensor_model_parallel_reduce_scatter(tensor.contiguous(), 0)


def _retain_linear_params(
    tensor: torch.Tensor, linear: nn.Module
) -> torch.Tensor:
    """Keep ``linear``'s lifted FX placeholders (weight, optional weight_scale)
    present across SP and non-SP ``shape_variants`` traces at zero runtime cost.

    Avoids ``.reshape(-1)[0]``: flattening a 2D ``T(32,128)`` FP8 weight forces
    XLA to emit two 64 MB relayout copies per retained weight per step (+11.2 ms
    on decode for P-SHARED-REP, +5.6 ms for P-ULYSSES-wo, +2.2 ms on prefill).
    Direct scalar indexing ``[(0,) * ndim]`` + integer ``* 0`` preserves the FX
    placeholder order while letting XLA fold the read away completely (0 B, 0 ms).
    """
    w = cast(torch.Tensor, linear.weight)
    z_i = w[(0,) * w.ndim].float().to(torch.int32) * 0
    scale = getattr(linear, "weight_scale", None)
    if isinstance(scale, torch.Tensor):
        z_i = z_i + scale[(0,) * scale.ndim].float().to(torch.int32) * 0
    return tensor + z_i.to(tensor.dtype)


def _sp_all_gather(
    tensor: torch.Tensor,
    num_tokens: int | torch.SymInt,
    sp_hierag_tc: ErgoSPHierAllGather | None,
) -> torch.Tensor:
    if sp_hierag_tc is not None and sp_hierag_tc.armed:
        return sp_hierag_tc(tensor).narrow(0, 0, num_tokens)
    return dense_sequence_parallel.all_gather_tokens(tensor.contiguous(), num_tokens)


def _sp_gather_router_packed(
    weights_sp: torch.Tensor,
    ids_sp: torch.Tensor,
    num_tokens: int | torch.SymInt,
    *,
    extra_f32_col: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Gather ``(weights_sp, ids_sp[, extra_f32_col])`` in one FP32 all-gather.

    Expert IDs are small integers (< 2^24) so ``ids_sp.to(torch.float32)``
    round-trips bit-exact (0-ULP) with zero bitcasts or NaN/subnormal patterns,
    collapsing 2-3 small SP router/scale all-gather barriers into one.
    """
    k = weights_sp.shape[-1]
    parts = [weights_sp.float(), ids_sp.to(torch.float32)]
    if extra_f32_col is not None:
        parts.append(extra_f32_col.float())
    packed_sp = torch.cat(parts, dim=-1).contiguous()
    packed_full = dense_sequence_parallel.all_gather_tokens(packed_sp, num_tokens)
    weights_full = packed_full[:, :k].to(weights_sp.dtype)
    ids_full = packed_full[:, k : 2 * k].to(ids_sp.dtype)
    extra_full = (
        packed_full[:, 2 * k :].contiguous() if extra_f32_col is not None else None
    )
    return weights_full, ids_full, extra_full


def _sp_quantize_all_gather_linear(
    linear: nn.Module,
    x_shard: torch.Tensor,
    num_tokens: int | torch.SymInt,
    sp_hierag_tc: ErgoSPHierAllGather | None,
    *,
    async_scale_ag: bool = False,
) -> torch.Tensor:
    if sp_hierag_tc is not None and sp_hierag_tc.armed:
        x_q_shard, x_scale_shard = fp8_linear_op.quantize_fp8_activations(x_shard)
        if async_scale_ag:
            # Launch the 1 KB scale all-gather before synchronous TC
            # hier_ag_stream16_u8_r32 so XLA overlaps it with the TC AG.
            x_scale_full = dense_sequence_parallel.all_gather_tokens(
                x_scale_shard, num_tokens
            )
            x_q_full = sp_hierag_tc(x_q_shard).narrow(0, 0, num_tokens)
        else:
            x_q_full = sp_hierag_tc(x_q_shard).narrow(0, 0, num_tokens)
            x_scale_full = dense_sequence_parallel.all_gather_tokens(
                x_scale_shard, num_tokens
            )
        return dense_sequence_parallel.apply_prequantized_fp8_linear(
            linear, x_q_full, x_scale_full
        )
    return dense_sequence_parallel.quantize_all_gather_linear(
        linear, x_shard, num_tokens
    )


def _supports_sp_prequantized_fp8(linear: nn.Module, sp_min_tokens: int) -> bool:
    """Whether ``linear`` can consume pre-quantized per-row FP8 activations on SP buckets.

    Mirrors ``VllmFp8LinearMethodTPU.validate_prequantized_config``, except it
    allows ``0 < w8a16_max_rows < sp_min_tokens`` because every SP bucket
    (``num_tokens >= sp_min_tokens``) already runs W8A8 FP8 and is therefore
    bit-exact with ``quantize_all_gather_linear``.
    """
    qm = getattr(linear, "quant_method", None)
    if not isinstance(qm, VllmFp8LinearMethodTPU):
        return False
    if qm.w8a16_max_rows and sp_min_tokens <= qm.w8a16_max_rows:
        return False
    if qm.online_fp8:
        policy = qm.online_fp8_policy
        if policy is not None and policy.weight_scheme == "per_block":
            return False
    else:
        _, requant_dtype, requant_block_size, blockwise_kernel = qm._linear_quant_config
        if (
            requant_dtype != torch.float8_e4m3fn
            or requant_block_size is not None
            or blockwise_kernel
        ):
            return False
    if getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False) or isinstance(
        linear, VocabParallelEmbedding
    ):
        return False
    return getattr(linear, "bias", None) is None


class ErgoAttention(nn.Module):
    """Ergo GQA attention with per-head FP32 QK RMSNorm.

    Local layers apply a 512-token sliding window with shared FP32 interleaved
    RoPE; global layers (every 4th) are full causal with NoPE.
    """

    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None,
        rotary_emb: nn.Module | None,
        prefix: str,
        direct_tp_ar: ErgoDirectTPAllReduce | None = None,
        sp_capable: bool = False,
        sp_hierrs_tc: ErgoSPHierReduceScatter | None = None,
        sp_hierag_tc: ErgoSPHierAllGather | None = None,
        sp_ulysses: ErgoSPUlyssesA2A | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        self._direct_tp_ar = (
            direct_tp_ar if direct_tp_ar is not None and direct_tp_ar.armed else None
        )
        self._sp_capable = bool(sp_capable)
        self._sp_hierrs_tc = (
            sp_hierrs_tc if sp_hierrs_tc is not None and sp_hierrs_tc.armed else None
        )
        self._sp_hierag_tc = (
            sp_hierag_tc if sp_hierag_tc is not None and sp_hierag_tc.armed else None
        )
        self._sp_async_scale_ag = _env_bool("ERGO_SP_ASYNC_SCALE_AG", False)
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=(self._direct_tp_ar is None and not self._sp_capable),
            prefix=f"{prefix}.wo",
        )
        # P-ULYSSES-wo (ERGO_PREFILL_ULYSSES_WO=1, default off): a replicated copy
        # of wo for SP prefill, fed from the same checkpoint tensor by
        # ErgoForCausalLM.load_weights. Decode keeps the RowParallel wo.
        self._sp_ulysses = (
            sp_ulysses
            if sp_ulysses is not None and sp_ulysses.armed and self._sp_capable
            else None
        )
        self.wo_rep: ReplicatedLinear | None = None
        if self._sp_ulysses is not None:
            self.wo_rep = ReplicatedLinear(
                config.num_attention_heads * config.head_dim,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.wo_rep",
            )
        self.num_heads = self.wqkv.num_heads
        self.num_kv_heads = self.wqkv.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary_emb = rotary_emb if is_local else None

        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        *,
        sp_reduce_scatter: bool = False,
        sp_fp8_ag: bool = False,
        num_tokens: int | torch.SymInt = 0,
    ) -> torch.Tensor:
        if sp_fp8_ag:
            qkv = _sp_quantize_all_gather_linear(
                self.wqkv,
                x.contiguous(),
                num_tokens,
                getattr(self, "_sp_hierag_tc", None),
                async_scale_ag=getattr(self, "_sp_async_scale_ag", False),
            )
        else:
            qkv, _ = self.wqkv(x)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.reshape(-1, self.num_heads, self.head_dim)
        k = k.reshape(-1, self.num_kv_heads, self.head_dim)
        if self.rotary_emb is not None:
            # Keep FP32 through QK-norm and interleaved RoPE, then round once.
            q = self.q_norm(q, out_dtype=torch.float32)
            k = self.k_norm(k, out_dtype=torch.float32)
            q, k = self.rotary_emb(positions, q, k)
            q = q.to(x.dtype)
            k = cast(torch.Tensor, k).to(x.dtype)
        else:
            q = self.q_norm(q, out_dtype=x.dtype)
            k = self.k_norm(k, out_dtype=x.dtype)
        attn_out = self.attn(q.flatten(1), k.flatten(1), v)
        uly = getattr(self, "_sp_ulysses", None)
        if (
            sp_reduce_scatter
            and uly is not None
            and self.wo_rep is not None
            and uly.is_eligible(attn_out)
        ):
            # Head-sharded [T, D/N] -> own tokens, all heads [T/N, D]; the
            # replicated wo then yields this rank's SP rows with no RS.
            # Retain wo BEFORE wo_rep so SP and non-SP shape_variants traces
            # lift (wo.*, wo_rep.*, _RANK) in the identical FX placeholder order.
            uly_in = _retain_linear_params(uly(attn_out), self.wo)
            out_sp, _ = self.wo_rep(uly_in)
            return small_all_reduce_op.retain(out_sp)
        output, _ = self.wo(attn_out)
        if self.wo_rep is not None and uly is not None:
            output = _retain_linear_params(output, self.wo_rep)
        if sp_reduce_scatter:
            # Keep small_all_reduce_op._RANK lifted at the identical FX
            # placeholder position as non-SP tensor_model_parallel_all_reduce.
            reduced = _sp_reduce_scatter(output, getattr(self, "_sp_hierrs_tc", None))
            output = small_all_reduce_op.retain(reduced)
        elif self._direct_tp_ar is not None:
            output = self._direct_tp_ar(output)
        elif self._sp_capable:
            output = tensor_model_parallel_all_reduce(output.contiguous())
        return output


class ErgoMLP(nn.Module):
    """Dense non-gated ReLU² MLP used on Ergo's leading dense layers."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sp_capable: bool = False,
        sp_hierrs_tc: ErgoSPHierReduceScatter | None = None,
        sp_hierag_tc: ErgoSPHierAllGather | None = None,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self._sp_capable = bool(sp_capable)
        self._sp_fp8_up_ag = False
        self._sp_hierrs_tc = (
            sp_hierrs_tc if sp_hierrs_tc is not None and sp_hierrs_tc.armed else None
        )
        self._sp_hierag_tc = (
            sp_hierag_tc if sp_hierag_tc is not None and sp_hierag_tc.armed else None
        )
        self._sp_async_scale_ag = _env_bool("ERGO_SP_ASYNC_SCALE_AG", False)
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=not self._sp_capable,
            prefix=f"{prefix}.down",
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        sp_reduce_scatter: bool = False,
        sp_fp8_ag: bool = False,
        num_tokens: int | torch.SymInt = 0,
    ) -> torch.Tensor:
        if sp_fp8_ag:
            up = _sp_quantize_all_gather_linear(
                self.up,
                x.contiguous(),
                num_tokens,
                getattr(self, "_sp_hierag_tc", None),
                async_scale_ag=getattr(self, "_sp_async_scale_ag", False),
            )
        else:
            up, _ = self.up(x)
        activated = F.relu(up.float()).square().to(x.dtype)
        output, _ = self.down(activated)
        if sp_reduce_scatter:
            output = _sp_reduce_scatter(output, getattr(self, "_sp_hierrs_tc", None))
        elif self._sp_capable:
            output = tensor_model_parallel_all_reduce(output.contiguous())
        return output


class ErgoRoutedExperts(RoutedExperts):
    """Ergo routed experts loaded directly from 3D stacked checkpoint tensors.

    Checkpoints store ``up_proj``, ``down_proj`` (and ``*_scale`` for MXFP8 /
    MXFP4) as stacked ``[E, ...]`` tensors. This loader slices this rank's
    contiguous linear-EP expert range (or accepts an already-sliced ``[E_local,
    ...]`` tensor from EP-filtered Run:AI streaming) and optional TP partition
    in one vectorized copy.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(
            self.quant_method,
            (
                VllmUnquantizedFusedMoEMethod,
                VllmMxFp8MoEMethod,
                VllmMxfp4MoEMethod,
            ),
        ):
            raise ValueError(
                f"Ergo TPU experts support BF16, MXFP8, or MXFP4, got "
                f"{type(self.quant_method).__name__} on {self.layer_name}."
            )

    def _select_local_experts(self, tensor: torch.Tensor) -> torch.Tensor:
        local_n = self.local_num_experts
        custom_ids: tuple[int, ...] | None = getattr(
            self, "_ergo_local_expert_ids", None
        )
        if custom_ids is not None:
            if tensor.shape[0] == local_n:
                return tensor
            if tensor.shape[0] != self.global_num_experts:
                raise ValueError(
                    f"{self.layer_name}: ERGO_EXPERT_PLACEMENT requires stacked "
                    f"tensors of dim 0={self.global_num_experts} (global) or "
                    f"{local_n} (pre-selected local), got {tuple(tensor.shape)}."
                )
            idx = torch.tensor(custom_ids, dtype=torch.long, device=tensor.device)
            return tensor.index_select(0, idx)
        if tensor.shape[0] == local_n:
            return tensor
        if tensor.shape[0] != self.global_num_experts:
            raise ValueError(
                f"{self.layer_name}: expected dim 0 to be {self.global_num_experts} "
                f"(global) or {local_n} (local), got {tuple(tensor.shape)}."
            )
        if not self.moe_config.moe_parallel_config.use_ep:
            return tensor
        start = moe_routing.get_experts_start(self)
        assert start is not None
        return tensor[start : start + local_n]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        tp_size = self.moe_config.tp_size
        tp_rank = self.moe_config.tp_rank
        use_ep = self.moe_config.moe_parallel_config.use_ep
        # Pre-quantized checkpoints store [E, out, in]; BF16 stores [E, in, out].
        transpose_in_out = isinstance(self.quant_method, VllmUnquantizedFusedMoEMethod)

        for name, tensor in weights:
            is_up = name.startswith("up_proj")
            if not is_up and not name.startswith("down_proj"):
                raise ValueError(f"Unexpected Ergo expert tensor: {name}")
            is_scale = name.endswith("_scale")
            if is_up:
                param_name = "w13_weight_scale" if is_scale else "w13_weight"
            else:
                param_name = "w2_weight_scale" if is_scale else "w2_weight"

            param = getattr(self, param_name, None)
            if param is None:
                raise ValueError(
                    f"{self.layer_name} has no parameter {param_name!r} for {name!r}."
                )

            shard = self._select_local_experts(tensor)
            if transpose_in_out and not is_scale:
                shard = shard.transpose(1, 2)

            if tp_size > 1 and not use_ep:
                # up_proj / up_proj_scale shard output dim (dim 1);
                # down_proj / down_proj_scale shard input dim (dim 2).
                shard_dim = 1 if is_up else 2
                shard_size = shard.shape[shard_dim] // tp_size
                shard = shard.narrow(shard_dim, tp_rank * shard_size, shard_size)

            if param.shape != shard.shape:
                raise ValueError(
                    f"{self.layer_name}.{param_name}: shape mismatch, param "
                    f"{tuple(param.shape)} vs loaded {tuple(shard.shape)}."
                )
            param.data.copy_(shard.to(dtype=param.dtype, device=param.device))
            loaded.add(param_name)
        return loaded


def _env_bool(name: str, default: bool = True) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() not in ("0", "false", "no", "off")


# Which tensor feeds DSpark/EAGLE3 aux hidden states: "residual" (default,
# the FP32 residual entering the layer) or "normed" (its attention_norm output).
_ERGO_AUX_CAPTURE = os.environ.get("ERGO_AUX_CAPTURE", "residual").strip().lower()


def _expert_rows(
    experts: RoutedExperts,
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    """Unweighted expert rows ``[tokens, top_k, hidden]`` from local experts."""
    layer = cast("TpuRoutedExperts", experts)
    if x.device.type == "tpu":
        method = cast(TpuMoEActivationMixin, layer.quant_method)
        w1_scale = getattr(layer, "w13_weight_scale", None)
        w2_scale = getattr(layer, "w2_weight_scale", None)
        return fused_moe_gmm(
            x,
            layer.w13_weight,
            layer.w2_weight,
            w1_scale,
            w2_scale,
            None,
            None,
            weights,
            ids,
            layer._experts_start,
            topk=ids.shape[-1],
            activation="relu2_no_mul",
            topk_weights_float32=method._tpu_topk_weights_float32,
            return_rows=True,
        )
    # CPU reference fallback for unit tests.
    owned = None
    local_ids = ids
    if layer._experts_start is not None:
        local_ids = ids - layer._experts_start
        owned = (local_ids >= 0) & (local_ids < layer.w13_weight.shape[0])
        local_ids = local_ids.clamp(0, layer.w13_weight.shape[0] - 1)
    is_mxfp4_packed = layer.w13_weight.dtype == torch.uint8
    rows = selected_ergo_expert_outputs_cpu(
        x,
        local_ids,
        layer.w13_weight,
        layer.w2_weight,
        getattr(layer, "w13_weight_scale", None),
        getattr(layer, "w2_weight_scale", None),
        is_mxfp4_packed=is_mxfp4_packed,
    )
    return rows if owned is None else rows.masked_fill(~owned[..., None], 0)


def _fused_expert_output(
    experts: RoutedExperts,
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    expert_output_norm_scale: torch.Tensor,
    eps: float,
    *,
    skip_padded_tokens: bool,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    overlap_tensor: torch.Tensor | None = None,
    return_sorted: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Routed expert output ``[tokens, hidden]`` with per-expert FP32 RMSNorm
    fused in sorted expert-major order before unpermute/combine."""
    layer = cast("TpuRoutedExperts", experts)
    if x.device.type == "tpu":
        w1_scale = getattr(layer, "w13_weight_scale", None)
        w2_scale = getattr(layer, "w2_weight_scale", None)
        return fused_moe_gmm(
            x,
            layer.w13_weight,
            layer.w2_weight,
            w1_scale,
            w2_scale,
            None,
            None,
            weights,
            ids,
            layer._experts_start,
            topk=ids.shape[-1],
            activation="relu2_no_mul",
            skip_padded_tokens=skip_padded_tokens,
            topk_weights_float32=True,
            return_rows=False,
            expert_output_norm_scale=expert_output_norm_scale,
            expert_output_norm_eps=eps,
            ep_num_replicas=ep_num_replicas,
            ep_size=ep_size,
            overlap_tensor=overlap_tensor,
            return_sorted=return_sorted,
        )
    # CPU reference fallback for unit tests.
    rows = _expert_rows(experts, x, weights, ids)
    out = ergo_post_expert_finalize(
        rows,
        expert_output_norm_scale,
        weights,
        ids,
        eps,
        experts_start=layer._experts_start,
        round_routes=True,
        out_dtype=x.dtype,
    )
    if overlap_tensor is not None:
        return out, overlap_tensor
    return out


def _patch_allow_non_gated_moe_on_tpu() -> None:
    """Allow ``is_act_and_mul=False`` (e.g. ``relu2_no_mul``) in vLLM's
    ``FusedMoEConfig.__post_init__`` on TPU."""
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
    from vllm.platforms import current_platform

    if getattr(FusedMoEConfig, "_tpu_allow_non_gated_patched", False):
        return
    orig_post_init = FusedMoEConfig.__post_init__

    def _wrapped_post_init(self) -> None:
        try:
            orig_post_init(self)
        except NotImplementedError as exc:
            if (
                (current_platform.is_tpu() or current_platform.device_type == "tpu")
                and not self.is_act_and_mul
                and "is_act_and_mul=False" in str(exc)
            ):
                return
            raise

    FusedMoEConfig.__post_init__ = _wrapped_post_init  # type: ignore[method-assign]
    FusedMoEConfig._tpu_allow_non_gated_patched = True  # type: ignore[attr-defined]


class ErgoMoE(nn.Module):
    """Sigmoid-routed non-gated ReLU² experts with per-expert output RMSNorm,
    plus a TP-sharded shared expert."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
        layer_id: int = -1,
        direct_tp_ar: ErgoDirectTPAllReduce | None = None,
        ep_ragged_a2a: ErgoEPRaggedA2AMoE | None = None,
        sp_capable: bool = False,
        sp_hierrs_tc: ErgoSPHierReduceScatter | None = None,
        sp_hierag_tc: ErgoSPHierAllGather | None = None,
        ep_direct_write_combine: ErgoEPDirectWriteCombine | None = None,
    ) -> None:
        _patch_allow_non_gated_moe_on_tpu()
        super().__init__()
        self._direct_tp_ar = (
            direct_tp_ar if direct_tp_ar is not None and direct_tp_ar.armed else None
        )
        self._ep_ragged_a2a = (
            ep_ragged_a2a if ep_ragged_a2a is not None and ep_ragged_a2a.armed else None
        )
        self._sp_hierrs_tc = (
            sp_hierrs_tc if sp_hierrs_tc is not None and sp_hierrs_tc.armed else None
        )
        self._sp_hierag_tc = (
            sp_hierag_tc if sp_hierag_tc is not None and sp_hierag_tc.armed else None
        )
        self._ep_direct_write_combine = (
            ep_direct_write_combine
            if ep_direct_write_combine is not None and ep_direct_write_combine.armed
            else None
        )
        self.tp_rank = get_tensor_model_parallel_rank()
        self._layer_id = int(layer_id)
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true.")

        self.eps = config.rms_norm_eps
        self.tp_size = get_tensor_model_parallel_world_size()
        self.use_ep = vllm_config.parallel_config.enable_expert_parallel
        self.dp_group = get_dp_group() if self.use_ep else None
        self.dp_size = self.dp_group.world_size if self.dp_group is not None else 1
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        self.n_logical_experts = num_experts
        self.n_redundant_experts = 0
        self.n_physical_experts = num_experts

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.zeros(num_experts, dtype=torch.float32), requires_grad=False
        )
        # Attributes consumed by moe_routing.select_experts.
        self.gate.e_score_correction_bias = self.router_bias
        self.gate.routed_scaling_factor = self.routed_scaling_factor
        # pyrefly: ignore[bad-argument-type]
        self.gate.use_grouped_topk = False

        quant_config = vllm_config.quant_config or VllmUnquantizedConfig()
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            params_dtype=torch.bfloat16,
            renormalize=True,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            activation="relu2_no_mul",
            ckpt_names=("up_proj", "down_proj", None),
            routed_experts_cls=ErgoRoutedExperts,
        ).routed_experts

        self.n_local_physical_experts = self.experts.local_num_experts
        self._ergo_slot_order: tuple[int, ...] | None = None
        self._ergo_local_expert_ids: tuple[int, ...] | None = None
        if self.use_ep and self.experts.moe_config.ep_size > 1:
            slot_order = resolve_ergo_expert_placement(
                num_experts, self.experts.moe_config.ep_size, layer_id
            )
            if slot_order is not None:
                start = moe_routing.get_experts_start(self.experts)
                assert start is not None
                local_ids = slot_order[start : start + self.n_local_physical_experts]
                self._ergo_slot_order = slot_order
                self._ergo_local_expert_ids = local_ids
                setattr(self.experts, "_ergo_local_expert_ids", local_ids)
        self.expert_output_norm = ErgoNormScale(
            self.n_local_physical_experts, hidden_size
        )
        set_weight_attrs(
            self.expert_output_norm.scale,
            {"weight_loader": self._load_expert_output_norm_scale},
        )

        self.use_fused_expert_norm = _env_bool("ERGO_FUSED_EXPERT_NORM", True) and (
            self.use_ep or self.tp_size == 1
        )
        req_replicas = int(os.environ.get("ERGO_EXPERT_REPLICAS", "1"))
        self.ep_size = self.experts.moe_config.ep_size if self.use_ep else 1
        if (
            req_replicas > 1
            and self.use_ep
            and self.ep_size > 1
            and self.use_fused_expert_norm
        ):
            if req_replicas > self.ep_size:
                raise ValueError(
                    f"ERGO_EXPERT_REPLICAS ({req_replicas}) exceeds ep_size ({self.ep_size})."
                )
            self.ep_num_replicas = req_replicas
        else:
            self.ep_num_replicas = 1
        self.use_bf16_combine = _env_bool("ERGO_BF16_COMBINE", True)
        self.use_pack_collectives = _env_bool("ERGO_PACK_COLLECTIVES", True)
        self.use_fp8_dp_ag = _env_bool("ERGO_FP8_DP_ALL_GATHER", False)
        self.fp8_dp_ag_block_size = 128
        self.fp8_dp_ag_min_tokens = int(
            os.environ.get("ERGO_FP8_DP_AG_MIN_TOKENS", "16")
        )
        self.skip_padded_tokens = envs.TPU_MOE_SKIP_PADDED_TOKENS
        self._pack_tp_ar = (
            self.use_pack_collectives
            and self.use_bf16_combine
            and self.use_ep
            and self.tp_size > 1
        )
        self._pack_tp_ar_max_tokens = int(
            os.environ.get("ERGO_PACK_TP_AR_MAX_TOKENS", "288")
        )
        _split_ar_raw = (
            os.environ.get("ERGO_SPLIT_SHARED_ASYNC_AR", "0").strip().lower()
        )
        if _split_ar_raw in ("", "0", "false", "no", "off"):
            self._split_shared_async_ar_mode = "off"
        elif _split_ar_raw in ("fp32", "float32", "f32"):
            self._split_shared_async_ar_mode = "fp32"
        else:
            self._split_shared_async_ar_mode = "bf16"
        self._split_shared_async_ar = self._split_shared_async_ar_mode != "off"
        _sp_rs_raw = (
            os.environ.get("ERGO_SP_SHARED_ASYNC_RS", "0").strip().lower()
        )
        if _sp_rs_raw in ("", "0", "false", "no", "off"):
            self._sp_shared_async_rs_mode = "off"
        elif _sp_rs_raw in ("fp32", "float32", "f32"):
            self._sp_shared_async_rs_mode = "fp32"
        else:
            self._sp_shared_async_rs_mode = "bf16"
        self._sp_shared_async_rs = self._sp_shared_async_rs_mode != "off"
        self._sp_overlap_shared_gather = _env_bool(
            "ERGO_SP_OVERLAP_SHARED_GATHER", False
        )
        self._sp_sharded_router = _env_bool("ERGO_SP_SHARDED_ROUTER", False)
        self._sp_packed_router_ag = _env_bool("ERGO_SP_PACKED_ROUTER_AG", False)
        self._sp_fp8_moe_ag = False
        self._sp_fp8_shared_up = False
        self._hist_log_dir = os.environ.get("ERGO_LOG_EXPERT_HIST_DIR", "").strip()
        if self._hist_log_dir:
            self.register_buffer(
                "_hist_counts",
                torch.zeros(
                    num_experts, dtype=torch.int32, device=self.router_bias.device
                ),
                persistent=False,
            )
            if self._ergo_slot_order is not None:
                self.register_buffer(
                    "_hist_slot_map",
                    torch.tensor(
                        self._ergo_slot_order,
                        dtype=torch.int64,
                        device=self.router_bias.device,
                    ),
                    persistent=False,
                )
            else:
                self._hist_slot_map: torch.Tensor | None = None
        else:
            self._hist_counts: torch.Tensor | None = None
            self._hist_slot_map = None
        self._pack_tp_rows_ar = (
            self.use_pack_collectives
            and not self.use_ep
            and self.tp_size > 1
            and not self.use_fused_expert_norm
        )
        self._pack_dp_ag = (
            self.use_pack_collectives
            and self.dp_size > 1
            and self.n_logical_experts <= 32768
        )

        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            quant_config=linear_quant_config,
            reduce_results=not (self._pack_tp_ar or self._pack_tp_rows_ar),
            prefix=f"{prefix}.shared_down_proj",
        )
        maybe_enable_shared_expert_w8a16(
            self.shared_up_proj,
            self.shared_down_proj,
            local_intermediate_size=config.shared_intermediate_size // max(1, self.tp_size),
        )
        # W16-P2c (ERGO_PREFILL_REPLICATED_SHARED=1, default off): replicated
        # copies of shared_up_proj/shared_down_proj for SP prefill, fed from the
        # same checkpoint tensors by ErgoForCausalLM.load_weights. Runs directly
        # on x_sp [T/TP, H] (TPx smaller activations) with zero shared_partial RS.
        self.shared_up_proj_rep: ReplicatedLinear | None = None
        self.shared_down_proj_rep: ReplicatedLinear | None = None
        if sp_capable and self.tp_size > 1 and sp_replicated_shared_enabled():
            self.shared_up_proj_rep = ReplicatedLinear(
                hidden_size,
                config.shared_intermediate_size,
                bias=False,
                quant_config=linear_quant_config,
                prefix=f"{prefix}.shared_up_proj_rep",
            )
            self.shared_down_proj_rep = ReplicatedLinear(
                config.shared_intermediate_size,
                hidden_size,
                bias=False,
                quant_config=linear_quant_config,
                prefix=f"{prefix}.shared_down_proj_rep",
            )
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

        if self.use_fused_expert_norm:
            prebuild_fused_moe_kernel(
                topk=self.top_k,
                activation="relu2_no_mul",
                use_ep=self.use_ep,
                skip_padded_tokens=self.skip_padded_tokens,
                topk_weights_float32=True,
                return_rows=False,
                has_expert_output_norm=True,
                expert_output_norm_eps=self.eps,
                ep_num_replicas=self.ep_num_replicas,
                ep_size=self.ep_size,
            )
            if self._pack_tp_ar and self._sp_overlap_shared_gather:
                prebuild_fused_moe_kernel(
                    topk=self.top_k,
                    activation="relu2_no_mul",
                    use_ep=self.use_ep,
                    skip_padded_tokens=self.skip_padded_tokens,
                    topk_weights_float32=True,
                    return_rows=False,
                    has_expert_output_norm=True,
                    expert_output_norm_eps=self.eps,
                    ep_num_replicas=self.ep_num_replicas,
                    ep_size=self.ep_size,
                    has_overlap_tensor=True,
                )
            if (
                self._ep_direct_write_combine is not None
                and self.use_ep
                and self.tp_size > 1
                and self.ep_num_replicas == 1
            ):
                prebuild_fused_moe_kernel(
                    topk=self.top_k,
                    activation="relu2_no_mul",
                    use_ep=self.use_ep,
                    skip_padded_tokens=self.skip_padded_tokens,
                    topk_weights_float32=True,
                    return_rows=False,
                    has_expert_output_norm=True,
                    expert_output_norm_eps=self.eps,
                    ep_num_replicas=self.ep_num_replicas,
                    ep_size=self.ep_size,
                    return_sorted=True,
                )
        else:
            parity = get_moe_reference_parity(get_current_vllm_config_or_none())
            prebuild_fused_moe_kernel(
                topk=self.top_k,
                activation="relu2_no_mul",
                use_ep=self.use_ep,
                skip_padded_tokens=self.skip_padded_tokens,
                topk_weights_float32=parity.topk_weights_float32,
                return_rows=True,
            )

    def _load_expert_output_norm_scale(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        if self._ergo_local_expert_ids is not None:
            if loaded_weight.shape[0] == self.n_local_physical_experts:
                shard = loaded_weight
            elif loaded_weight.shape[0] == self.n_logical_experts:
                idx = torch.tensor(
                    self._ergo_local_expert_ids,
                    dtype=torch.long,
                    device=loaded_weight.device,
                )
                shard = loaded_weight.index_select(0, idx)
            else:
                raise ValueError(
                    "ERGO_EXPERT_PLACEMENT requires expert_output_norm.scale "
                    f"of dim 0={self.n_logical_experts} (global) or "
                    f"{self.n_local_physical_experts} (pre-selected local), "
                    f"got {tuple(loaded_weight.shape)}."
                )
        elif loaded_weight.shape[0] == self.n_local_physical_experts:
            shard = loaded_weight
        elif self.use_ep:
            start = moe_routing.get_experts_start(self.experts)
            assert start is not None
            shard = loaded_weight[start : start + self.n_local_physical_experts]
        else:
            shard = loaded_weight
        default_weight_loader(param, shard)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name.startswith(("up_proj", "down_proj")):
                experts_loaded = self.experts.load_weights([(name, weight)])
                loaded.update(f"experts.{n}" for n in experts_loaded)
                continue
            if self._ergo_slot_order is not None and name in (
                "gate.weight",
                "router_bias",
            ):
                perm = torch.tensor(
                    self._ergo_slot_order, dtype=torch.long, device=weight.device
                )
                weight = weight.index_select(0, perm)
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute FP32 routing weights and int32 expert ids for each token."""
        router_logits, _ = self.gate(x)
        return moe_routing.select_experts(
            x,
            router_logits,
            topk=self.top_k,
            renormalize=True,
            scoring_fn="sigmoid",
            layer=self.gate,
            topk_weights_float32=True,
        )

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.shared_up_proj(x)
        activated = F.relu(up.float()).square().to(x.dtype)
        shared, _ = self.shared_down_proj(activated)
        if (
            self.shared_up_proj_rep is not None
            and self.shared_down_proj_rep is not None
        ):
            shared = _retain_linear_params(shared, self.shared_up_proj_rep)
            shared = _retain_linear_params(shared, self.shared_down_proj_rep)
        return shared

    def _shared_expert_replicated(self, x_sp: torch.Tensor) -> torch.Tensor:
        assert (
            self.shared_up_proj_rep is not None
            and self.shared_down_proj_rep is not None
        )
        # Retain sharded shared_up/down BEFORE replicated copies so SP and
        # non-SP shape_variants traces lift all 4 parameter groups in identical
        # FX placeholder order (383428b pattern).
        x_in = _retain_linear_params(
            _retain_linear_params(x_sp, self.shared_up_proj),
            self.shared_down_proj,
        )
        up, _ = self.shared_up_proj_rep(x_in)
        activated = F.relu(up.float()).square().to(x_sp.dtype)
        shared, _ = self.shared_down_proj_rep(activated)
        return shared

    def _shared_expert_prequantized(
        self, x_q: torch.Tensor, x_scale: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        up = dense_sequence_parallel.apply_prequantized_fp8_linear(
            self.shared_up_proj, x_q, x_scale
        )
        activated = F.relu(up.float()).square().to(out_dtype)
        shared, _ = self.shared_down_proj(activated)
        if (
            self.shared_up_proj_rep is not None
            and self.shared_down_proj_rep is not None
        ):
            shared = _retain_linear_params(shared, self.shared_up_proj_rep)
            shared = _retain_linear_params(shared, self.shared_down_proj_rep)
        return shared

    def _tp_all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._direct_tp_ar is not None:
            return self._direct_tp_ar(tensor.contiguous())
        return tensor_model_parallel_all_reduce(tensor.contiguous())

    def _tp_all_reduce_async(self, tensor: torch.Tensor) -> torch.Tensor:
        """TP all-reduce via native async XLA collective so XLA can overlap it
        behind routed MoE compute instead of running synchronous Pallas
        ``small_all_reduce`` / ``_direct_tp_ar``.

        When ``ERGO_SPLIT_SHARED_ASYNC_AR=fp32``, promotes the reduction to
        FP32 (matching ``small_all_reduce``'s FP32 accumulator) before casting
        back to ``tensor.dtype``.
        """
        # A 3D view [1, T, H] bypasses small_all_reduce_op._fits (dim == 2)
        # with identical physical TPU tiling (minor dims T, H) and zero copy.
        mode = getattr(self, "_split_shared_async_ar_mode", "bf16")
        if mode == "fp32":
            out = (
                tensor_model_parallel_all_reduce(
                    tensor.float().unsqueeze(0).contiguous()
                )
                .squeeze(0)
                .to(tensor.dtype)
            )
        else:
            out = tensor_model_parallel_all_reduce(
                tensor.unsqueeze(0).contiguous()
            ).squeeze(0)
        return small_all_reduce_op.retain(out)

    def _record_expert_hist(self, weights: torch.Tensor, ids: torch.Tensor) -> None:
        if self._hist_counts is None:
            return
        valid = (weights > 0).to(torch.int32)
        safe_ids = torch.where(valid > 0, ids.to(torch.int64), 0)
        if self._hist_slot_map is not None:
            safe_ids = self._hist_slot_map.index_select(0, safe_ids.reshape(-1)).reshape(
                safe_ids.shape
            )
        counts = (
            F.one_hot(safe_ids, self.n_logical_experts).to(torch.int32)
            * valid.unsqueeze(-1)
        ).sum(dim=(0, 1))
        self._hist_counts.copy_(self._hist_counts + counts)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._ep_ragged_a2a is not None
            and self.use_ep
            and self.use_fused_expert_norm
            and x.device.type == "tpu"
        ):
            layer = cast("TpuRoutedExperts", self.experts)
            w1_scale = getattr(layer, "w13_weight_scale", None)
            w2_scale = getattr(layer, "w2_weight_scale", None)
            if w1_scale is not None and w2_scale is not None:
                weights, ids = self.route(x)
                if self.skip_padded_tokens:
                    ids, weights = token_padding.zero_routing_weights_for_padding(
                        ids, weights, is_local_tensor=True
                    )
                if self._pack_tp_ar and self._ep_ragged_a2a.has_packed_shared:
                    shared_partial = self._shared_expert(x)
                    packed_out = self._ep_ragged_a2a.call_with_shared(
                        x.contiguous(),
                        weights.contiguous(),
                        ids.contiguous(),
                        shared_partial.contiguous(),
                        layer.w13_weight,
                        layer.w2_weight,
                        w1_scale,
                        w2_scale,
                        self.expert_output_norm.scale,
                    )
                    routed, shared = packed_out.split(x.shape[0], dim=0)
                    return routed.to(x.dtype), shared
                routed = self._ep_ragged_a2a(
                    x.contiguous(),
                    weights.contiguous(),
                    ids.contiguous(),
                    layer.w13_weight,
                    layer.w2_weight,
                    w1_scale,
                    w2_scale,
                    self.expert_output_norm.scale,
                )
                shared = self._shared_expert(x)
                if self._pack_tp_ar:
                    shared = tensor_model_parallel_all_reduce(shared.contiguous())
                return routed.to(x.dtype), shared

        split_shared_ar = (
            self._pack_tp_ar
            and self._pack_tp_ar_max_tokens > 0
            and shape_variants.can_branch_on_token_count()
            and x.shape[0] > self._pack_tp_ar_max_tokens
        )
        if self.use_pack_collectives:
            # Launch routing + async DP all-gather BEFORE shared-expert compute
            # so XLA overlaps ICI communication with shared-expert MXU matmuls.
            weights, ids = self.route(x)
            if self.skip_padded_tokens:
                ids, weights = token_padding.zero_routing_weights_for_padding(
                    ids, weights, is_local_tensor=True
                )
            self._record_expert_hist(weights, ids)
            packed_gathered: torch.Tensor | None = None
            packed_fp8_gathered: tuple[torch.Tensor, torch.Tensor] | None = None
            if self.dp_size > 1:
                assert self.dp_group is not None
                if (
                    self._pack_dp_ag
                    and self.use_fp8_dp_ag
                    and x.dtype == torch.bfloat16
                    and x.shape[-1] % self.fp8_dp_ag_block_size == 0
                ):
                    x_i8_in, meta_in = pack_ergo_dp_moe_inputs_fp8(
                        x, weights, ids, block_size=self.fp8_dp_ag_block_size
                    )
                    packed_fp8_gathered = (
                        self.dp_group.all_gather(x_i8_in, dim=0),
                        self.dp_group.all_gather(meta_in, dim=0),
                    )
                elif self._pack_dp_ag and x.dtype == torch.bfloat16:
                    packed_in = pack_ergo_dp_moe_inputs(x, weights, ids)
                    packed_gathered = self.dp_group.all_gather(packed_in, dim=0)
                else:
                    routed_x = self.dp_group.all_gather(x, dim=0)
                    weights = self.dp_group.all_gather(weights, dim=0)
                    ids = self.dp_group.all_gather(ids, dim=0)
            else:
                routed_x = x

            shared = self._shared_expert(x)
            if split_shared_ar:
                shared = (
                    self._tp_all_reduce_async(shared)
                    if getattr(self, "_split_shared_async_ar", False)
                    else self._tp_all_reduce(shared)
                )

            if packed_fp8_gathered is not None:
                routed_x, weights, ids = unpack_ergo_dp_moe_inputs_fp8(
                    packed_fp8_gathered[0],
                    packed_fp8_gathered[1],
                    x.shape[-1],
                    self.top_k,
                    x.dtype,
                    block_size=self.fp8_dp_ag_block_size,
                )
            elif packed_gathered is not None:
                routed_x, weights, ids = unpack_ergo_dp_moe_inputs(
                    packed_gathered, x.shape[-1], self.top_k
                )
        else:
            shared = self._shared_expert(x)
            if split_shared_ar:
                shared = (
                    self._tp_all_reduce_async(shared)
                    if getattr(self, "_split_shared_async_ar", False)
                    else self._tp_all_reduce(shared)
                )
            weights, ids = self.route(x)
            if self.skip_padded_tokens:
                ids, weights = token_padding.zero_routing_weights_for_padding(
                    ids, weights, is_local_tensor=True
                )
            self._record_expert_hist(weights, ids)
            routed_x = x
            if self.dp_size > 1:
                assert self.dp_group is not None
                routed_x = self.dp_group.all_gather(routed_x, dim=0)
                weights = self.dp_group.all_gather(weights, dim=0)
                ids = self.dp_group.all_gather(ids, dim=0)

        combine_dtype = x.dtype if self.use_bf16_combine else torch.float32
        if self.use_fused_expert_norm:
            routed = _fused_expert_output(
                self.experts,
                routed_x,
                weights,
                ids,
                self.expert_output_norm.scale,
                self.eps,
                skip_padded_tokens=self.skip_padded_tokens,
                ep_num_replicas=self.ep_num_replicas,
                ep_size=self.ep_size,
            )
            if routed.dtype != combine_dtype:
                routed = routed.to(combine_dtype)
        else:
            rows = _expert_rows(self.experts, routed_x, weights, ids)
            if self._pack_tp_rows_ar:
                rows_flat = rows.reshape(-1, rows.shape[-1])
                packed_ar = torch.cat([rows_flat, shared], dim=0).contiguous()
                packed_ar = tensor_model_parallel_all_reduce(packed_ar)
                rows_flat, shared = packed_ar.split(
                    [rows_flat.shape[0], shared.shape[0]], dim=0
                )
                rows = rows_flat.reshape(rows.shape)
            elif self.tp_size > 1 and not self.use_ep:
                # TP-sharded experts hold partial hidden rows; reduce whole rows
                # before per-expert RMSNorm.
                rows = tensor_model_parallel_all_reduce(rows.contiguous())

            experts_start = cast("TpuRoutedExperts", self.experts)._experts_start
            routed = ergo_post_expert_finalize(
                rows,
                self.expert_output_norm.scale,
                weights,
                ids,
                self.eps,
                experts_start=experts_start,
                round_routes=True,
                out_dtype=combine_dtype,
            )

        if self.dp_size > 1:
            assert self.dp_group is not None
            routed = self.dp_group.reduce_scatter(routed.contiguous(), dim=0)
        if self._pack_tp_ar and not split_shared_ar:
            packed_ar = self._tp_all_reduce(torch.cat([routed, shared], dim=0))
            routed, shared = packed_ar.split(x.shape[0], dim=0)
        elif split_shared_ar or (self.use_ep and self.tp_size > 1):
            # Under EP=DP*TP each TP rank owns disjoint experts; sum partial
            # token outputs across TP.
            routed = self._tp_all_reduce(routed)
        return routed.to(x.dtype), shared

    def forward_sp(
        self,
        x_sp: torch.Tensor,
        num_tokens: int | torch.SymInt,
        tp_rank_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequence-parallel prefill MoE on pre-sharded ``x_sp [T/TP, H]``.

        Eliminates the 32 MB output TP ``all_gather`` (when ``_ep_ragged_a2a``
        is armed) or halves MoE combine bytes (``reduce_scatter`` vs ``all_reduce``
        on ``L_R1``), overlaps ``shared_down_proj`` ``reduce_scatter`` with
        routed MoE compute, and shards sandwich norms across TP ranks.
        """
        if self._ep_ragged_a2a is None:
            sp_hierag_tc = getattr(self, "_sp_hierag_tc", None)
            x_q_full: torch.Tensor | None = None
            x_scale_full: torch.Tensor | None = None
            if getattr(self, "_sp_fp8_moe_ag", False):
                # W16-P2d: quantize [T/TP, H] -> uint8 FP8 + f32 scale so the
                # MoE input all-gather transfers 1 B/elem via hier_ag_u8.
                x_q_sp, x_scale_sp = fp8_linear_op.quantize_fp8_activations(
                    x_sp.contiguous()
                )
                if getattr(self, "_sp_sharded_router", False):
                    weights_sp, ids_sp = self.route(x_sp)
                    # Launch packed (weights, ids, x_scale) XLA AG before
                    # synchronous TC hier_ag_u8 to overlap and collapse 3 -> 1.
                    weights_full, ids_full, x_scale_full = _sp_gather_router_packed(
                        weights_sp, ids_sp, num_tokens, extra_f32_col=x_scale_sp
                    )
                    assert x_scale_full is not None
                    x_q_full = _sp_all_gather(x_q_sp, num_tokens, sp_hierag_tc)
                    x_full = fp8_linear_op.dequantize_fp8_activations(
                        x_q_full, x_scale_full
                    )
                else:
                    x_scale_full = dense_sequence_parallel.all_gather_tokens(
                        x_scale_sp.contiguous(), num_tokens
                    )
                    x_q_full = _sp_all_gather(x_q_sp, num_tokens, sp_hierag_tc)
                    x_full = fp8_linear_op.dequantize_fp8_activations(
                        x_q_full, x_scale_full
                    )
                    weights_full, ids_full = self.route(x_full)
            elif getattr(self, "_sp_sharded_router", False):
                # P-M3: run gate + sigmoid + topk on [T/TP, H] (16x smaller)
                # and gather the 64 KB [T, K] routing outputs alongside x_full.
                weights_sp, ids_sp = self.route(x_sp)
                if getattr(self, "_sp_packed_router_ag", False):
                    # W16-P2e: single packed FP32 AG overlapped before TC AG.
                    weights_full, ids_full, _ = _sp_gather_router_packed(
                        weights_sp, ids_sp, num_tokens
                    )
                    x_full = _sp_all_gather(x_sp, num_tokens, sp_hierag_tc)
                else:
                    x_full = _sp_all_gather(x_sp, num_tokens, sp_hierag_tc)
                    weights_full = dense_sequence_parallel.all_gather_tokens(
                        weights_sp.contiguous(), num_tokens
                    )
                    ids_full = dense_sequence_parallel.all_gather_tokens(
                        ids_sp.contiguous(), num_tokens
                    )
            else:
                x_full = _sp_all_gather(x_sp, num_tokens, sp_hierag_tc)
                weights_full, ids_full = self.route(x_full)
            if self.skip_padded_tokens:
                ids_full, weights_full = token_padding.zero_routing_weights_for_padding(
                    ids_full, weights_full, is_local_tensor=True
                )
            self._record_expert_hist(weights_full, ids_full)
            use_rep_shared = (
                self.shared_up_proj_rep is not None
                and self.shared_down_proj_rep is not None
            )
            sp_hierrs_tc = getattr(self, "_sp_hierrs_tc", None)

            def _reduce_shared(t: torch.Tensor) -> torch.Tensor:
                rs_mode = getattr(self, "_sp_shared_async_rs_mode", None)
                if rs_mode is None:
                    rs_mode = (
                        "bf16"
                        if getattr(self, "_sp_shared_async_rs", False)
                        else "off"
                    )
                if rs_mode == "fp32":
                    return tensor_model_parallel_reduce_scatter(
                        t.float().contiguous(), 0
                    ).to(x_sp.dtype)
                if rs_mode == "bf16":
                    return _sp_reduce_scatter(t, None)
                return _sp_reduce_scatter(t, sp_hierrs_tc)

            shared_partial: torch.Tensor | None = None
            shared_sp_precomputed: torch.Tensor | None = None
            if use_rep_shared:
                # W16-P2c: compute shared expert directly on x_sp [T/TP, H]
                # with zero shared_partial reduce-scatter.
                shared_sp_precomputed = self._shared_expert_replicated(x_sp)
            elif (
                x_q_full is not None
                and x_scale_full is not None
                and getattr(self, "_sp_fp8_shared_up", False)
            ):
                shared_partial = self._shared_expert_prequantized(
                    x_q_full, x_scale_full, x_sp.dtype
                )
            else:
                shared_partial = self._shared_expert(x_full)

            ep_dw = getattr(self, "_ep_direct_write_combine", None)
            if (
                ep_dw is not None
                and self.use_fused_expert_norm
                and self.use_ep
                and self.tp_size > 1
                and self.ep_num_replicas == 1
                and ep_dw.is_eligible(x_full, self.top_k, ep_dw.num_devices)
            ):
                if shared_sp_precomputed is not None:
                    shared_sp = shared_sp_precomputed
                elif self._pack_tp_ar:
                    assert shared_partial is not None
                    shared_sp = _reduce_shared(shared_partial)
                else:
                    assert shared_partial is not None
                    shared_sp = dense_sequence_parallel.slice_token_shard(
                        shared_partial, num_tokens, tp_rank_buf, self.tp_size
                    )
                weights_sp = dense_sequence_parallel.slice_token_shard(
                    weights_full, num_tokens, tp_rank_buf, self.tp_size
                )
                sorted_out = _fused_expert_output(
                    self.experts,
                    x_full,
                    weights_full,
                    ids_full,
                    self.expert_output_norm.scale,
                    self.eps,
                    skip_padded_tokens=self.skip_padded_tokens,
                    ep_num_replicas=self.ep_num_replicas,
                    ep_size=self.ep_size,
                    return_sorted=True,
                )
                assert isinstance(sorted_out, tuple) and len(sorted_out) == 3
                sorted_rows, route_ids, local_count = sorted_out
                routed_sp = ep_dw(sorted_rows, route_ids, local_count, weights_sp)
                return routed_sp.to(x_sp.dtype), shared_sp

            if (
                shared_sp_precomputed is None
                and self._pack_tp_ar
                and getattr(self, "_sp_overlap_shared_gather", False)
            ):
                assert shared_partial is not None
                routed_out = _fused_expert_output(
                    self.experts,
                    x_full,
                    weights_full,
                    ids_full,
                    self.expert_output_norm.scale,
                    self.eps,
                    skip_padded_tokens=self.skip_padded_tokens,
                    ep_num_replicas=self.ep_num_replicas,
                    ep_size=self.ep_size,
                    overlap_tensor=shared_partial,
                )
                assert isinstance(routed_out, tuple)
                routed_full, shared_partial = routed_out
                shared_sp = _reduce_shared(shared_partial)
            else:
                if shared_sp_precomputed is not None:
                    shared_sp = shared_sp_precomputed
                elif self._pack_tp_ar:
                    assert shared_partial is not None
                    shared_sp = _reduce_shared(shared_partial)
                routed_full = cast(
                    torch.Tensor,
                    _fused_expert_output(
                        self.experts,
                        x_full,
                        weights_full,
                        ids_full,
                        self.expert_output_norm.scale,
                        self.eps,
                        skip_padded_tokens=self.skip_padded_tokens,
                        ep_num_replicas=self.ep_num_replicas,
                        ep_size=self.ep_size,
                    ),
                )
            combine_dtype = x_sp.dtype if self.use_bf16_combine else torch.float32
            if routed_full.dtype != combine_dtype:
                routed_full = routed_full.to(combine_dtype)
            if self.use_ep and self.tp_size > 1:
                routed_sp = _sp_reduce_scatter(routed_full, sp_hierrs_tc, routed=True)
            else:
                routed_sp = dense_sequence_parallel.slice_token_shard(
                    routed_full, num_tokens, tp_rank_buf, self.tp_size
                )
            if shared_sp_precomputed is None and not self._pack_tp_ar:
                assert shared_partial is not None
                shared_sp = dense_sequence_parallel.slice_token_shard(
                    shared_partial, num_tokens, tp_rank_buf, self.tp_size
                )
            return routed_sp.to(x_sp.dtype), shared_sp

        layer = cast("TpuRoutedExperts", self.experts)
        w1_scale = getattr(layer, "w13_weight_scale", None)
        w2_scale = getattr(layer, "w2_weight_scale", None)
        assert w1_scale is not None and w2_scale is not None

        weights_sp, ids_sp = self.route(x_sp)
        if self.skip_padded_tokens and token_padding._padding_state is not None:
            pad_mask = dense_sequence_parallel.slice_token_shard(
                token_padding._padding_state.get_local_padding_mask(num_tokens),
                num_tokens,
                tp_rank_buf,
                self.tp_size,
            )
            weights_sp = torch.where(
                pad_mask[:, None], torch.zeros_like(weights_sp), weights_sp
            )
        use_rep_shared = (
            self.shared_up_proj_rep is not None
            and self.shared_down_proj_rep is not None
        )
        if use_rep_shared:
            shared_sp = self._shared_expert_replicated(x_sp)
            routed_sp = self._ep_ragged_a2a.call_sp(
                x_sp.contiguous(),
                weights_sp.contiguous(),
                ids_sp.contiguous(),
                layer.w13_weight,
                layer.w2_weight,
                w1_scale,
                w2_scale,
                self.expert_output_norm.scale,
            )
            return routed_sp, shared_sp
        if self._pack_tp_ar and self._ep_ragged_a2a.has_packed_shared:
            # Match ErgoMoE.forward's FX parameter lift order (shared weights
            # before expert weights) so SP and non-SP shape_variants traces
            # share an identical FX input signature.
            x_full = _sp_all_gather(
                x_sp, num_tokens, getattr(self, "_sp_hierag_tc", None)
            )
            shared_partial = self._shared_expert(x_full)
            routed_sp = self._ep_ragged_a2a.call_sp(
                x_sp.contiguous(),
                weights_sp.contiguous(),
                ids_sp.contiguous(),
                layer.w13_weight,
                layer.w2_weight,
                w1_scale,
                w2_scale,
                self.expert_output_norm.scale,
            )
        else:
            routed_sp = self._ep_ragged_a2a.call_sp(
                x_sp.contiguous(),
                weights_sp.contiguous(),
                ids_sp.contiguous(),
                layer.w13_weight,
                layer.w2_weight,
                w1_scale,
                w2_scale,
                self.expert_output_norm.scale,
            )
            x_full = _sp_all_gather(
                x_sp, num_tokens, getattr(self, "_sp_hierag_tc", None)
            )
            shared_partial = self._shared_expert(x_full)
        if self._pack_tp_ar:
            shared_sp = tensor_model_parallel_reduce_scatter(
                shared_partial.contiguous(), 0
            )
        else:
            shared_sp = dense_sequence_parallel.slice_token_shard(
                shared_partial, num_tokens, tp_rank_buf, self.tp_size
            )
        return routed_sp, shared_sp


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        rotary_emb: nn.Module | None,
        prefix: str,
        direct_tp_ar: ErgoDirectTPAllReduce | None = None,
        ep_ragged_a2a: ErgoEPRaggedA2AMoE | None = None,
        sp_capable: bool = False,
        sp_hierrs_tc: ErgoSPHierReduceScatter | None = None,
        sp_hierag_tc: ErgoSPHierAllGather | None = None,
        ep_direct_write_combine: ErgoEPDirectWriteCombine | None = None,
        sp_ulysses: ErgoSPUlyssesA2A | None = None,
    ) -> None:
        super().__init__()
        config = cast("ErgoConfig", vllm_config.model_config.hf_config)
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        if fused_residual_norm.fused_residual_norm_enabled():
            # R-5: build the custom ops outside torch.compile tracing.
            fused_residual_norm.register_fused_residual_norm_ops(eps)
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self._sp_hierag_tc = (
            sp_hierag_tc if sp_hierag_tc is not None and sp_hierag_tc.armed else None
        )

        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config,
            linear_quant_config,
            rotary_emb=rotary_emb,
            prefix=f"{prefix}.attention",
            direct_tp_ar=direct_tp_ar,
            sp_capable=sp_capable,
            sp_hierrs_tc=sp_hierrs_tc,
            sp_hierag_tc=sp_hierag_tc,
            sp_ulysses=sp_ulysses,
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet.")
        self.feed_forward: nn.Module
        if config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMoE(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
                layer_id=layer_id,
                direct_tp_ar=direct_tp_ar,
                ep_ragged_a2a=ep_ragged_a2a,
                sp_capable=sp_capable,
                sp_hierrs_tc=sp_hierrs_tc,
                sp_hierag_tc=sp_hierag_tc,
                ep_direct_write_combine=ep_direct_write_combine,
            )
        else:
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
                sp_capable=sp_capable,
                sp_hierrs_tc=sp_hierrs_tc,
                sp_hierag_tc=sp_hierag_tc,
            )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: ErgoRMSNorm | None,
        *,
        sp_active: bool = False,
        num_tokens: int | torch.SymInt = 0,
        tp_rank_buf: torch.Tensor | None = None,
        sp_fp8_attn_ag: bool = False,
        gather_next: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sp_active:
            assert tp_rank_buf is not None
            attn_sp = self.attention(
                positions,
                attention_input,
                sp_reduce_scatter=True,
                sp_fp8_ag=sp_fp8_attn_ag,
                num_tokens=num_tokens,
            )
            residual, ffn_input_sp = ergo_residual_norm(
                attn_sp,
                residual,
                self.post_attention_norm.weight,
                self.post_attention_residual.branch_coefficient,
                self.post_attention_residual.residual_coefficient,
                self.ffn_norm.weight,
                self.post_attention_norm.variance_epsilon,
            )
            shared_sp = shared_scale = None
            if isinstance(self.feed_forward, ErgoMoE):
                ffn_sp, shared_sp = self.feed_forward.forward_sp(
                    ffn_input_sp, num_tokens, tp_rank_buf
                )
                shared_scale = self.feed_forward.shared_expert_output_norm.scale
            elif getattr(self.feed_forward, "_sp_fp8_up_ag", False):
                ffn_sp = self.feed_forward(
                    ffn_input_sp,
                    sp_reduce_scatter=True,
                    sp_fp8_ag=True,
                    num_tokens=num_tokens,
                )
            else:
                ffn_input_full = _sp_all_gather(
                    ffn_input_sp, num_tokens, getattr(self, "_sp_hierag_tc", None)
                )
                ffn_sp = self.feed_forward(ffn_input_full, sp_reduce_scatter=True)
            residual, next_sp = ergo_residual_norm(
                ffn_sp,
                residual,
                self.post_ffn_norm.weight,
                self.post_ffn_residual.branch_coefficient,
                self.post_ffn_residual.residual_coefficient,
                next_norm.weight if next_norm is not None else None,
                self.post_ffn_norm.variance_epsilon,
                shared=shared_sp,
                shared_scale=shared_scale,
            )
            next_out = (
                _sp_all_gather(
                    next_sp, num_tokens, getattr(self, "_sp_hierag_tc", None)
                )
                if (gather_next and next_norm is not None)
                else next_sp
            )
            return residual, next_out

        attn_out = self.attention(positions, attention_input)
        residual, ffn_input = ergo_residual_norm(
            attn_out,
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.variance_epsilon,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_output = self.feed_forward(ffn_input)
        return ergo_residual_norm(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight if next_norm is not None else None,
            self.post_ffn_norm.variance_epsilon,
            shared=shared,
            shared_scale=shared_scale,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class ErgoModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.prefix = prefix
        config = cast("ErgoConfig", vllm_config.model_config.hf_config)
        self.config = config
        self.dtype = cast(torch.dtype, vllm_config.model_config.dtype)
        pp_group = get_pp_group()
        self._pp_size = int(pp_group.world_size)
        self._pp_is_first = bool(pp_group.is_first_rank)
        self._pp_is_last = bool(pp_group.is_last_rank)
        self._pp_bf16_handoff = _env_bool("ERGO_PP_BF16_HANDOFF", False)
        spec_cfg = vllm_config.speculative_config
        self._pp_dspark_producer = bool(
            self._pp_size > 1
            and _env_bool("ERGO_PP_DSPARK_PRODUCER", False)
            and spec_cfg is not None
            and spec_cfg.method == "dspark"
        )
        # Under ERGO_PP_DSPARK_PRODUCER=1, Ergo-dspark has has_own_embed_tokens=False
        # and shares target_model.model.embed_tokens on the last PP stage.
        if self._pp_is_first or (self._pp_is_last and self._pp_dspark_producer):
            self.embed_tokens: nn.Module = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                params_dtype=torch.float32,
                prefix=f"{prefix}.embed_tokens",
            )
            model_device = self.embed_tokens.weight.device
        else:
            self.embed_tokens = PPMissingLayer()
            model_device = torch.empty((), dtype=self.dtype).device
        # Share one FP32 interleaved RoPE instance across all local layers so
        # the [max_position_embeddings, head_dim] cache is allocated once (or
        # 0 B under tpu_rope_in_graph=true) instead of per layer.
        has_local = any(
            config.is_local_layer(i) for i in range(config.num_hidden_layers)
        )
        self.local_rotary_emb: nn.Module | None = (
            get_rope(
                config.head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                dtype=torch.float32,
            )
            if has_local
            else None
        )
        self._tp_size = get_tensor_model_parallel_world_size()
        self.direct_tp_ar: ErgoDirectTPAllReduce | None = None
        if self._tp_size > 1 and _env_bool("ERGO_DIRECT_TP_AR", False):
            max_rows = int(os.environ.get("ERGO_DIRECT_TP_AR_MAX_ROWS", "32"))
            candidate = ErgoDirectTPAllReduce(config.hidden_size, max_rows=max_rows)
            if candidate.arm(model_device):
                self.direct_tp_ar = candidate
        self.ep_ragged_a2a: ErgoEPRaggedA2AMoE | None = None
        if (
            self._tp_size > 1
            and _env_bool("ERGO_EP_RAGGED_A2A", False)
            and vllm_config.parallel_config.enable_expert_parallel
        ):
            min_tok = int(os.environ.get("ERGO_EP_RAGGED_A2A_MIN_TOKENS", "64"))
            cap_f = int(os.environ.get("ERGO_EP_RAGGED_A2A_CAP_FACTOR", "8"))
            fp8_m = int(os.environ.get("ERGO_EP_RAGGED_A2A_FP8", "0"))
            chunks = int(os.environ.get("ERGO_EP_RAGGED_A2A_CHUNKS", "1"))
            ep_reps = max(1, int(os.environ.get("ERGO_EXPERT_REPLICAS", "1")))
            a2a_cand = ErgoEPRaggedA2AMoE(
                config.rms_norm_eps,
                min_tokens=min_tok,
                cap_factor=cap_f,
                fp8_mode=fp8_m,
                chunks=chunks,
                ep_num_replicas=ep_reps,
            )
            if a2a_cand.arm(model_device):
                self.ep_ragged_a2a = a2a_cand
        sp_capable_moe = (
            self.ep_ragged_a2a is not None
            and self.ep_ragged_a2a._op_sp_scaled is not None
            and vllm_config.quant_config is not None
        ) or (
            self.ep_ragged_a2a is None
            and vllm_config.parallel_config.enable_expert_parallel
            and _env_bool("ERGO_FUSED_EXPERT_NORM", True)
            and get_dp_group().world_size == 1
        )
        self._sp_residual_enabled = (
            _env_bool("ERGO_SP_RESIDUAL", False)
            and self._tp_size > 1
            and self._pp_size == 1
            and sp_capable_moe
        )
        _sp_embed_rs_raw = os.environ.get("ERGO_SP_EMBED_RS", "0").strip().lower()
        if _sp_embed_rs_raw in ("", "0", "false", "no", "off"):
            self._sp_embed_rs_mode = "off"
        elif _sp_embed_rs_raw in ("fp32", "float32", "f32"):
            self._sp_embed_rs_mode = "fp32"
        else:
            self._sp_embed_rs_mode = "bf16"
        self._sp_min_tokens_per_rank = int(
            os.environ.get("ERGO_SP_RESIDUAL_MIN_PER_RANK", "128")
        )
        self._sp_min_tokens = max(
            self.ep_ragged_a2a.min_tokens if self.ep_ragged_a2a is not None else 0,
            self._sp_min_tokens_per_rank * self._tp_size,
        )
        self.sp_hierrs_tc: ErgoSPHierReduceScatter | None = None
        if self._sp_residual_enabled and (
            _env_bool("ERGO_SP_HIERRS_TC", False)
            or _env_bool("ERGO_SP_HIERRS_TC_16", False)
        ):
            hierrs_cand = ErgoSPHierReduceScatter()
            if hierrs_cand.arm(model_device):
                self.sp_hierrs_tc = hierrs_cand
        self.sp_hierag_tc: ErgoSPHierAllGather | None = None
        if self._sp_residual_enabled and _env_bool("ERGO_SP_HIERAG_TC_16", False):
            hierag_cand = ErgoSPHierAllGather()
            if hierag_cand.arm(model_device):
                self.sp_hierag_tc = hierag_cand
        self.ep_direct_write_combine: ErgoEPDirectWriteCombine | None = None
        if (
            self._sp_residual_enabled
            and self.ep_ragged_a2a is None
            and _env_bool("ERGO_PREFILL_GMM_FUSED_RS", False)
        ):
            dw_cand = ErgoEPDirectWriteCombine()
            if dw_cand.arm(model_device):
                self.ep_direct_write_combine = dw_cand
        self.sp_ulysses: ErgoSPUlyssesA2A | None = None
        if self._sp_residual_enabled and sp_ulysses_wo_enabled():
            uly_cand = ErgoSPUlyssesA2A()
            if uly_cand.arm(model_device):
                self.sp_ulysses = uly_cand
        if self._pp_size > 1:
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.num_hidden_layers,
                lambda prefix: ErgoDecoderLayer(
                    vllm_config,
                    int(prefix.rsplit(".", 1)[-1]),
                    rotary_emb=self.local_rotary_emb,
                    prefix=prefix,
                    direct_tp_ar=self.direct_tp_ar,
                    ep_ragged_a2a=self.ep_ragged_a2a,
                    sp_capable=self._sp_residual_enabled,
                    sp_hierrs_tc=self.sp_hierrs_tc,
                    sp_hierag_tc=self.sp_hierag_tc,
                    ep_direct_write_combine=self.ep_direct_write_combine,
                    sp_ulysses=self.sp_ulysses,
                ),
                prefix=f"{prefix}.layers",
            )
            if not self._pp_is_first and self.start_layer < self.end_layer:
                first_param = next(
                    self.layers[self.start_layer].parameters(), None
                )
                if first_param is not None:
                    model_device = first_param.device
        else:
            self.start_layer = 0
            self.end_layer = config.num_hidden_layers
            self.layers = nn.ModuleList(
                [
                    ErgoDecoderLayer(
                        vllm_config,
                        layer_id,
                        rotary_emb=self.local_rotary_emb,
                        prefix=f"{prefix}.layers.{layer_id}",
                        direct_tp_ar=self.direct_tp_ar,
                        ep_ragged_a2a=self.ep_ragged_a2a,
                        sp_capable=self._sp_residual_enabled,
                        sp_hierrs_tc=self.sp_hierrs_tc,
                        sp_hierag_tc=self.sp_hierag_tc,
                        ep_direct_write_combine=self.ep_direct_write_combine,
                        sp_ulysses=self.sp_ulysses,
                    )
                    for layer_id in range(config.num_hidden_layers)
                ]
            )
        self.register_buffer(
            "_tp_rank_buf",
            torch.tensor(
                [get_tensor_model_parallel_rank()],
                dtype=torch.int32,
                device=model_device,
            ),
            persistent=False,
        )
        if self._pp_is_last:
            self.norm: nn.Module = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self._sp_fp8_attn_ag = False
        if (
            self._sp_residual_enabled
            and _env_bool("ERGO_SP_FP8_ATTN_AG", False)
            and _ERGO_AUX_CAPTURE != "normed"
            and self.dtype == torch.bfloat16
            and model_device.type == "tpu"
        ):
            stage_layers = [
                self.layers[i] for i in range(self.start_layer, self.end_layer)
            ]
            attn_ok = len(stage_layers) > 0 and all(
                _supports_sp_prequantized_fp8(
                    cast(ErgoDecoderLayer, layer).attention.wqkv,
                    self._sp_min_tokens,
                )
                for layer in stage_layers
            )
            up_layers: list[ErgoMLP] = []
            for layer in stage_layers:
                ff = cast(ErgoDecoderLayer, layer).feed_forward
                if isinstance(ff, ErgoMLP) and _supports_sp_prequantized_fp8(
                    ff.up, self._sp_min_tokens
                ):
                    up_layers.append(ff)
            if attn_ok or up_layers:
                fp8_linear_op.register_fp8_linear_ops()
                self._sp_fp8_attn_ag = attn_ok
                for ff in up_layers:
                    ff._sp_fp8_up_ag = True
                from vllm_torchtpu.logger import init_logger

                init_logger(__name__).info(
                    "ERGO_SP_FP8_ATTN_AG armed: attn_layers=%d dense_up_layers=%d "
                    "(sp_min_tokens=%d, tp_size=%d)",
                    len(stage_layers) if attn_ok else 0,
                    len(up_layers),
                    self._sp_min_tokens,
                    self._tp_size,
                )
        if (
            self._sp_residual_enabled
            and _env_bool("ERGO_SP_FP8_MOE_AG", False)
            and self.dtype == torch.bfloat16
            and self.embed_tokens.weight.device.type == "tpu"
        ):
            moe_layers: list[ErgoMoE] = []
            shared_up_preq = 0
            for i in range(self.start_layer, self.end_layer):
                ff = cast(ErgoDecoderLayer, self.layers[i]).feed_forward
                if isinstance(ff, ErgoMoE) and ff._ep_ragged_a2a is None:
                    moe_layers.append(ff)
            if moe_layers:
                fp8_linear_op.register_fp8_linear_ops()
                for ff in moe_layers:
                    ff._sp_fp8_moe_ag = True
                    if _supports_sp_prequantized_fp8(
                        ff.shared_up_proj, self._sp_min_tokens
                    ):
                        ff._sp_fp8_shared_up = True
                        shared_up_preq += 1
                from vllm_torchtpu.logger import init_logger

                init_logger(__name__).info(
                    "ERGO_SP_FP8_MOE_AG armed: moe_layers=%d shared_up_preq=%d "
                    "(sp_min_tokens=%d, tp_size=%d, hierag_tc=%s)",
                    len(moe_layers),
                    shared_up_preq,
                    self._sp_min_tokens,
                    self._tp_size,
                    self.sp_hierag_tc is not None,
                )
        # Wave-16 P1b (opt-in ERGO_PP_DSPARK_PRODUCER=1): carry the DSpark
        # target_layer_ids aux hidden states across PP stages in one packed
        # side tensor ("dspark_aux": [T, N_aux * H]) so the last stage can
        # populate DSpark's 5 sw=32768 KV layers for Raiden P->D transfer.
        self._pp_dspark_target_layers: tuple[int, ...] = ()
        self._pp_dspark_layer_to_slot: dict[int, int] = {}
        if (
            self._pp_dspark_producer
            and spec_cfg is not None
            and spec_cfg.draft_model_config is not None
        ):
            from vllm_torchtpu.spec_decode.utils import normalize_draft_config

            dflash_cfg = normalize_draft_config(spec_cfg.draft_model_config.hf_config)
            target_ids = dflash_cfg.get("target_layer_ids")
            if target_ids:
                aux_offset = int(os.environ.get("TPU_DFLASH_AUX_LAYER_OFFSET", "1"))
                self._pp_dspark_target_layers = tuple(
                    int(i) + aux_offset for i in target_ids
                )
                self._pp_dspark_layer_to_slot = {
                    lid: idx for idx, lid in enumerate(self._pp_dspark_target_layers)
                }

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        # Ergo carries an FP32 residual stream; handing it across PP stages in
        # FP32 (default) is 0-ULP bit-exact with single-stage execution.
        # ERGO_PP_BF16_HANDOFF=1 optionally halves inter-stage P2P bytes.
        handoff_dtype = dtype if self._pp_bf16_handoff else torch.float32
        tensors: dict[str, torch.Tensor] = {
            "hidden_states": torch.zeros(
                (batch_size, self.config.hidden_size),
                dtype=handoff_dtype,
                device=device,
            ),
            "residual": torch.zeros(
                (batch_size, self.config.hidden_size),
                dtype=handoff_dtype,
                device=device,
            ),
        }
        if self._pp_dspark_target_layers:
            tensors["dspark_aux"] = torch.zeros(
                (
                    batch_size,
                    len(self._pp_dspark_target_layers) * self.config.hidden_size,
                ),
                dtype=dtype,
                device=device,
            )
        return IntermediateTensors(tensors)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _embed_input_ids_sp_rs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Vocab-parallel embedding with reduce-scatter directly to SP shard.

        Replaces the 134 MB FP32 TP all-reduce + ``slice_token_shard`` on SP
        prefill buckets with a 33.5 MB BF16 (``ERGO_SP_EMBED_RS=bf16``) or
        67 MB FP32 (``ERGO_SP_EMBED_RS=fp32``) reduce-scatter while lifting the
        exact same ``embed_tokens`` shard-bound buffers as ``patched_forward``.
        """
        embed = self.embed_tokens
        si = embed.shard_indices
        masked_input, input_mask = get_masked_input_and_mask(
            input_ids,
            getattr(embed, "org_vocab_start_index", si.org_vocab_start_index),
            getattr(embed, "org_vocab_end_index", si.org_vocab_end_index),
            getattr(embed, "num_org_vocab_padding", si.num_org_vocab_padding),
            getattr(embed, "added_vocab_start_index", si.added_vocab_start_index),
            getattr(embed, "added_vocab_end_index", si.added_vocab_end_index),
        )
        local_emb = embed.quant_method.embedding(embed, masked_input.long())
        local_emb = local_emb.masked_fill(input_mask.unsqueeze(-1), 0)
        if self._sp_embed_rs_mode == "bf16":
            return _sp_reduce_scatter(
                local_emb.to(self.dtype), getattr(self, "sp_hierrs_tc", None)
            ).float()
        return tensor_model_parallel_reduce_scatter(
            local_emb.contiguous(), 0
        ).float()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        num_tokens = positions.shape[-1]
        if self._sp_residual_enabled:
            sp_active = (
                shape_variants.can_branch_on_token_count()
                and num_tokens >= self._sp_min_tokens
                and num_tokens % self._tp_size == 0
            )
        else:
            sp_active = False
        first_layer = cast(ErgoDecoderLayer, self.layers[self.start_layer])
        if self._pp_is_first:
            use_embed_rs = (
                sp_active
                and inputs_embeds is None
                and getattr(self, "_sp_embed_rs_mode", "off") != "off"
                and self._tp_size > 1
                and not getattr(self.embed_tokens, "_tpu_dp_vocab", False)
            )
            if use_embed_rs:
                assert input_ids is not None
                torch._check(input_ids.shape[0] == num_tokens)
                residual = self._embed_input_ids_sp_rs(input_ids)
                # Keep _tp_rank_buf at the identical FX placeholder position as
                # the non-SP trace (zero runtime cost: XLA simplifies * 0.0 away).
                residual = residual + (self._tp_rank_buf.float() * 0.0)
                hidden_sp = first_layer.attention_norm(residual, out_dtype=self.dtype)
                hidden_states = (
                    hidden_sp
                    if self._sp_fp8_attn_ag
                    else _sp_all_gather(
                        hidden_sp, num_tokens, getattr(self, "sp_hierag_tc", None)
                    )
                )
            else:
                if inputs_embeds is None:
                    assert input_ids is not None
                    inputs_embeds = self.embed_input_ids(input_ids)
                if self._sp_residual_enabled:
                    # Unify inputs_embeds.shape[0] with num_tokens across BOTH
                    # SP and non-SP shape_variants traces so their FX input
                    # signatures match.
                    torch._check(inputs_embeds.shape[0] == num_tokens)
                if sp_active:
                    residual = dense_sequence_parallel.slice_token_shard(
                        inputs_embeds.float(),
                        num_tokens,
                        self._tp_rank_buf,
                        self._tp_size,
                    )
                    hidden_sp = first_layer.attention_norm(
                        residual, out_dtype=self.dtype
                    )
                    hidden_states = (
                        hidden_sp
                        if self._sp_fp8_attn_ag
                        else _sp_all_gather(
                            hidden_sp, num_tokens, getattr(self, "sp_hierag_tc", None)
                        )
                    )
                else:
                    residual = inputs_embeds.float()
                    if self._sp_residual_enabled:
                        # Keep _tp_rank_buf at the identical FX placeholder
                        # position as the SP trace (XLA folds * 0.0 away).
                        residual = residual + (self._tp_rank_buf.float() * 0.0)
                    hidden_states = first_layer.attention_norm(
                        residual, out_dtype=self.dtype
                    )
        else:
            assert intermediate_tensors is not None
            torch._check(intermediate_tensors["hidden_states"].shape[0] == num_tokens)
            torch._check(intermediate_tensors["residual"].shape[0] == num_tokens)
            residual = (
                intermediate_tensors["hidden_states"].float()
                + intermediate_tensors["residual"].float()
            )
            hidden_states = first_layer.attention_norm(
                residual, out_dtype=self.dtype
            )
        aux_hidden_states: list[torch.Tensor] = []
        pp_dspark_slots: list[torch.Tensor] | None = None
        if self._pp_dspark_target_layers:
            h_dim = self.config.hidden_size
            if self._pp_is_first:
                pp_dspark_slots = [
                    torch.zeros(
                        (residual.shape[0], h_dim),
                        dtype=self.dtype,
                        device=residual.device,
                    )
                    for _ in self._pp_dspark_target_layers
                ]
            else:
                assert intermediate_tensors is not None
                torch._check(intermediate_tensors["dspark_aux"].shape[0] == num_tokens)
                pp_dspark_slots = list(
                    intermediate_tensors["dspark_aux"].split(h_dim, dim=-1)
                )
        for layer_id in range(self.start_layer, self.end_layer):
            layer = cast(ErgoDecoderLayer, self.layers[layer_id])
            # Aux state for layer i is the residual entering layer i (output of
            # i-1). ERGO_AUX_CAPTURE=normed captures that layer's attention_norm
            # output instead (the tensor the layer actually consumes), for the
            # DSpark acceptance bisect.
            if pp_dspark_slots is not None:
                slot_idx = self._pp_dspark_layer_to_slot.get(layer_id)
                if slot_idx is not None:
                    pp_dspark_slots[slot_idx] = (
                        hidden_states.to(self.dtype)
                        if _ERGO_AUX_CAPTURE == "normed"
                        else residual.to(self.dtype)
                    )
            elif layer_id in self.aux_hidden_state_layers:
                aux_hidden_states.append(
                    hidden_states.to(self.dtype)
                    if _ERGO_AUX_CAPTURE == "normed"
                    else residual.to(self.dtype)
                )
            is_last_in_stage = layer_id + 1 == self.end_layer
            if not is_last_in_stage:
                next_norm: ErgoRMSNorm | None = cast(
                    ErgoDecoderLayer, self.layers[layer_id + 1]
                ).attention_norm
            elif self._pp_is_last:
                next_norm = cast(ErgoRMSNorm, self.norm)
            else:
                next_norm = None
            is_last = is_last_in_stage and self._pp_is_last
            residual, hidden_states = layer(
                positions,
                residual,
                hidden_states,
                next_norm,
                sp_active=sp_active,
                num_tokens=num_tokens,
                tp_rank_buf=self._tp_rank_buf if sp_active else None,
                sp_fp8_attn_ag=self._sp_fp8_attn_ag,
                gather_next=(not self._sp_fp8_attn_ag) or is_last,
            )
        if not self._pp_is_last:
            handoff_dtype = self.dtype if self._pp_bf16_handoff else torch.float32
            out_res = residual.to(handoff_dtype)
            out_tensors: dict[str, torch.Tensor] = {
                "hidden_states": out_res,
                "residual": torch.zeros_like(out_res),
            }
            if pp_dspark_slots is not None:
                out_tensors["dspark_aux"] = torch.cat(pp_dspark_slots, dim=-1)
            return IntermediateTensors(out_tensors)
        if pp_dspark_slots is not None and self.aux_hidden_state_layers:
            return hidden_states, pp_dspark_slots
        if aux_hidden_states:
            if sp_active and _ERGO_AUX_CAPTURE != "normed":
                aux_hidden_states = [
                    dense_sequence_parallel.all_gather_tokens(
                        a.contiguous(), num_tokens
                    )
                    for a in aux_hidden_states
                ]
            return hidden_states, aux_hidden_states
        return hidden_states


class ErgoForCausalLM(nn.Module, SupportsEagle3, MixtureOfExperts, SupportsPP):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".shared_up_proj": ".shared_up_proj.weight",
            ".shared_down_proj": ".shared_down_proj.weight",
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = cast("ErgoConfig", vllm_config.model_config.hf_config)
        self.config = config
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("Ergo on TPU requires --dtype bfloat16.")
        if config.tie_word_embeddings:
            raise ValueError("Ergo on TPU expects untied word embeddings.")

        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.use_ep = vllm_config.parallel_config.enable_expert_parallel
        self.ep_size = get_ep_group().world_size if self.use_ep else 1
        if self.use_ep and config.num_experts % self.ep_size != 0:
            raise ValueError(
                f"Ergo num_experts ({config.num_experts}) must be divisible by "
                f"EP size ({self.ep_size})."
            )

        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        if get_pp_group().is_last_rank:
            self.lm_head: nn.Module = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}lm_head",
            )
        else:
            self.lm_head = PPMissingLayer()
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self._tp_size = get_tensor_model_parallel_world_size()
        self._vocab_size = int(config.vocab_size)
        additional_cfg = vllm_config.additional_config or {}
        vps_mode = str(additional_cfg.get("tpu_vocab_parallel_sampling", "off")).lower()
        self._bf16_lm_head_ag = (
            _env_bool("ERGO_BF16_LM_HEAD_AG", False)
            and not _env_bool("TPU_GREEDY_TOP_TOKENS", False)
            and vps_mode in ("", "off", "none", "false", "0")
        )

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]
        self._moe_ffns = moe_ffns
        self._hist_log_dir = os.environ.get("ERGO_LOG_EXPERT_HIST_DIR", "").strip()
        self._hist_per_step = _env_bool("ERGO_LOG_EXPERT_HIST_PER_STEP", False)
        self._hist_min_pairs = max(
            0, int(os.environ.get("ERGO_LOG_EXPERT_HIST_MIN_PAIRS", "8192"))
        )
        self._hist_flush_steps = max(
            1,
            int(
                os.environ.get(
                    "ERGO_LOG_EXPERT_HIST_FLUSH_STEPS",
                    "1" if self._hist_per_step else "20",
                )
            ),
        )
        self._hist_steps = 0
        self._hist_prev_rows: list[list[int]] | None = None
        self.moe_layers = [m.experts for m in moe_ffns]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        if moe_ffns:
            example = moe_ffns[0]
            self.num_logical_experts = example.n_logical_experts
            self.num_physical_experts = example.n_physical_experts
            self.num_local_physical_experts = example.n_local_physical_experts
            self.num_routed_experts = example.n_logical_experts
            self.num_redundant_experts = example.n_redundant_experts
        else:
            self.num_logical_experts = config.num_experts
            self.num_physical_experts = config.num_experts
            self.num_local_physical_experts = (
                config.num_experts // self.ep_size if self.use_ep else config.num_experts
            )
            self.num_routed_experts = config.num_experts
            self.num_redundant_experts = 0
        self.num_shared_experts = 0

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        raise NotImplementedError("Ergo does not support elastic EP.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def _maybe_reset_expert_hist(self) -> None:
        if not self._hist_log_dir:
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        reset_flag = os.path.join(self._hist_log_dir, "RESET")
        if os.path.exists(reset_flag):
            for moe in self._moe_ffns:
                if moe._hist_counts is not None:
                    moe._hist_counts.zero_()
            self._hist_steps = 0
            self._hist_prev_rows = None
            steps_path = os.path.join(self._hist_log_dir, "hist_steps_rank0.jsonl")
            if os.path.exists(steps_path):
                try:
                    os.remove(steps_path)
                except OSError:
                    pass
            try:
                os.remove(reset_flag)
            except OSError:
                pass

    def _maybe_flush_expert_hist(self) -> None:
        if not self._hist_log_dir:
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        self._hist_steps += 1
        if self._hist_steps != 1 and (self._hist_steps % self._hist_flush_steps) != 0:
            return
        active_moes = [m for m in self._moe_ffns if m._hist_counts is not None]
        counts_t = torch.stack([m._hist_counts for m in active_moes], dim=0)
        rows = counts_t.detach().cpu().tolist()
        os.makedirs(self._hist_log_dir, exist_ok=True)
        if self._hist_per_step:
            prev = self._hist_prev_rows
            deltas = (
                [
                    [c - p for c, p in zip(cur_row, prev_row)]
                    for cur_row, prev_row in zip(rows, prev)
                ]
                if prev is not None and len(prev) == len(rows)
                else rows
            )
            self._hist_prev_rows = rows
            step_pairs = sum(deltas[0]) if deltas else 0
            if step_pairs >= self._hist_min_pairs:
                steps_path = os.path.join(
                    self._hist_log_dir, "hist_steps_rank0.jsonl"
                )
                with open(steps_path, "a") as sf:
                    sf.write(
                        json.dumps(
                            {
                                "step": self._hist_steps,
                                "pairs": step_pairs,
                                "layers": {
                                    str(m._layer_id): d
                                    for m, d in zip(active_moes, deltas)
                                },
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
        layers_out = {str(m._layer_id): row for m, row in zip(active_moes, rows)}
        out_path = os.path.join(self._hist_log_dir, "hist_rank0.json")
        tmp_path = f"{out_path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(
                {
                    "num_experts": self.num_logical_experts,
                    "steps": self._hist_steps,
                    "layers": layers_out,
                },
                f,
                separators=(",", ":"),
            )
        os.replace(tmp_path, out_path)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        self._maybe_reset_expert_hist()
        out = self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
        self._maybe_flush_expert_hist()
        return out

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self._bf16_lm_head_ag and self._tp_size > 1:
            from vllm_torchtpu.layers.adapter.dp_vocab_parallel import DP_VOCAB_ATTR

            if not getattr(self.lm_head, DP_VOCAB_ATTR, False):
                local_logits = self.logits_processor(
                    self.lm_head, hidden_states, skip_gather=True
                )
                if local_logits is None:
                    return None
                # Keep FP32 GEMM accumulation on each shard; halve ICI AG bytes via bf16.
                gathered = get_tp_group().all_gather(
                    local_logits.to(torch.bfloat16), dim=-1
                )
                if gathered.shape[-1] > self._vocab_size:
                    gathered = gathered[..., : self._vocab_size]
                return gathered.to(torch.float32)
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of ``compute_logits``, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def process_weights_after_loading(self) -> None:
        moe_to_rep: list[ErgoMoE] = []
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.process_weights_after_loading()
            elif (
                isinstance(module, ErgoMoE)
                and module.ep_num_replicas > 1
                and module.experts.w13_weight.device.type == "tpu"
            ):
                moe_to_rep.append(module)
        if moe_to_rep:
            from vllm_torchtpu.logger import init_logger

            r_cnt = moe_to_rep[0].ep_num_replicas
            elapsed_ms = replicate_ergo_moe_weights_over_ep(moe_to_rep, r_cnt)
            init_logger(__name__).info(
                "Replicated %d ErgoMoE layers over EP ICI (ERGO_EXPERT_REPLICAS=%d, "
                "local_experts=%d, %.1f ms, selftest PASS)",
                len(moe_to_rep),
                r_cnt,
                int(moe_to_rep[0].experts.w13_weight.shape[0]),
                elapsed_ms,
            )

    @staticmethod
    def _transpose_in_out(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Router and shared-expert weights are stored ``[in, out]``."""
        for name, weight in weights:
            if name.endswith((".gate_kernel", ".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def _duplicate_ulysses_wo(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """P-ULYSSES-wo: feed each ``attention.wo.weight`` to ``wo_rep`` as well."""
        for name, weight in weights:
            yield name, weight
            if name.endswith(".attention.wo.weight"):
                yield name[: -len(".wo.weight")] + ".wo_rep.weight", weight

    def _duplicate_replicated_shared(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """W16-P2c (P-SHARED-REP): feed each ``shared_{up,down}_proj`` weight
        to ``shared_{up,down}_proj_rep.weight`` as well."""
        for name, weight in weights:
            yield name, weight
            for stem in (".shared_up_proj", ".shared_down_proj"):
                if name.endswith(stem):
                    yield name + "_rep.weight", weight
                elif name.endswith(stem + ".weight"):
                    yield name[: -len(".weight")] + "_rep.weight", weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        uly_attn = [
            m
            for m in self.modules()
            if isinstance(m, ErgoAttention) and getattr(m, "wo_rep", None) is not None
        ]
        rep_shared = [
            m
            for m in self.modules()
            if isinstance(m, ErgoMoE)
            and getattr(m, "shared_up_proj_rep", None) is not None
            and getattr(m, "shared_down_proj_rep", None) is not None
        ]
        if uly_attn:
            weights = self._duplicate_ulysses_wo(weights)
        weights = self._transpose_in_out(weights)
        if rep_shared:
            weights = self._duplicate_replicated_shared(weights)
        loaded = AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
        if uly_attn:
            n_rep = sum(1 for n in loaded if n.endswith(".attention.wo_rep.weight"))
            if n_rep != len(uly_attn):
                # Never run an unloaded replica: fall back to RowParallel wo + RS.
                from vllm_torchtpu.logger import init_logger

                init_logger(__name__).warning(
                    "ERGO_PREFILL_ULYSSES_WO disabled: loaded %d/%d wo_rep weights",
                    n_rep,
                    len(uly_attn),
                )
                for m in uly_attn:
                    m._sp_ulysses = None
        if rep_shared:
            n_up = sum(1 for n in loaded if n.endswith(".shared_up_proj_rep.weight"))
            n_down = sum(
                1 for n in loaded if n.endswith(".shared_down_proj_rep.weight")
            )
            if n_up != len(rep_shared) or n_down != len(rep_shared):
                from vllm_torchtpu.logger import init_logger

                init_logger(__name__).warning(
                    "ERGO_PREFILL_REPLICATED_SHARED disabled: loaded up=%d/%d down=%d/%d",
                    n_up,
                    len(rep_shared),
                    n_down,
                    len(rep_shared),
                )
                for m in rep_shared:
                    m.shared_up_proj_rep = None
                    m.shared_down_proj_rep = None
        return loaded
