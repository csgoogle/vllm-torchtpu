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
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, RoutedExperts
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.model_executor.utils import set_weight_attrs
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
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

from .layers import (
    ErgoNormScale,
    ErgoResidual,
    ErgoRMSNorm,
    ergo_post_expert_finalize,
    ergo_residual_norm,
    selected_ergo_expert_outputs_cpu,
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
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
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
            prefix=f"{prefix}.wo",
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

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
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
        output, _ = self.wo(attn_out)
        return output


class ErgoMLP(nn.Module):
    """Dense non-gated ReLU² MLP used on Ergo's leading dense layers."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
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
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(x)
        activated = F.relu(up.float()).square().to(x.dtype)
        output, _ = self.down(activated)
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
    ) -> None:
        _patch_allow_non_gated_moe_on_tpu()
        super().__init__()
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
        self.expert_output_norm = ErgoNormScale(
            self.n_local_physical_experts, hidden_size
        )
        set_weight_attrs(
            self.expert_output_norm.scale,
            {"weight_loader": self._load_expert_output_norm_scale},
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
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

        parity = get_moe_reference_parity(get_current_vllm_config_or_none())
        prebuild_fused_moe_kernel(
            topk=self.top_k,
            activation="relu2_no_mul",
            use_ep=self.use_ep,
            topk_weights_float32=parity.topk_weights_float32,
            return_rows=True,
        )

    def _load_expert_output_norm_scale(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        if loaded_weight.shape[0] == self.n_local_physical_experts:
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
        return shared

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self._shared_expert(x)
        weights, ids = self.route(x)
        routed_x = x
        if self.dp_size > 1:
            assert self.dp_group is not None
            routed_x = self.dp_group.all_gather(routed_x, dim=0)
            weights = self.dp_group.all_gather(weights, dim=0)
            ids = self.dp_group.all_gather(ids, dim=0)

        rows = _expert_rows(self.experts, routed_x, weights, ids)
        if self.tp_size > 1 and not self.use_ep:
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
            out_dtype=torch.float32,
        )
        if self.dp_size > 1:
            assert self.dp_group is not None
            routed = self.dp_group.reduce_scatter(routed.contiguous(), dim=0)
        if self.use_ep and self.tp_size > 1:
            # Under EP=DP*TP each TP rank owns disjoint experts; sum partial
            # token outputs across TP.
            routed = tensor_model_parallel_all_reduce(routed.contiguous())
        return routed.to(x.dtype), shared


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        rotary_emb: nn.Module | None,
        prefix: str,
    ) -> None:
        super().__init__()
        config = cast("ErgoConfig", vllm_config.model_config.hf_config)
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)

        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config,
            linear_quant_config,
            rotary_emb=rotary_emb,
            prefix=f"{prefix}.attention",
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
            )
        else:
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
            )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: ErgoRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
            next_norm.weight,
            self.post_ffn_norm.variance_epsilon,
            shared=shared,
            shared_scale=shared_scale,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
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
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=f"{prefix}.embed_tokens",
        )
        # Share one FP32 interleaved RoPE instance across all 48 local layers so
        # the [max_position_embeddings, head_dim] cache is allocated once (or
        # 0 B under tpu_rope_in_graph=true) instead of 48 times.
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
        self.layers = nn.ModuleList(
            [
                ErgoDecoderLayer(
                    vllm_config,
                    layer_id,
                    rotary_emb=self.local_rotary_emb,
                    prefix=f"{prefix}.layers.{layer_id}",
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        residual = inputs_embeds.float()
        hidden_states = self.layers[0].attention_norm(residual, out_dtype=self.dtype)
        aux_hidden_states: list[torch.Tensor] = []
        for layer_id, layer in enumerate(self.layers):
            # Aux state for layer i is the residual entering layer i (output of i-1).
            if layer_id in self.aux_hidden_state_layers:
                aux_hidden_states.append(residual.to(self.dtype))
            next_norm = (
                self.layers[layer_id + 1].attention_norm
                if layer_id + 1 < len(self.layers)
                else self.norm
            )
            residual, hidden_states = layer(
                positions, residual, hidden_states, next_norm
            )
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class ErgoForCausalLM(nn.Module, SupportsEagle3, MixtureOfExperts):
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
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}lm_head",
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]
        self.moe_layers = [m.experts for m in moe_ffns]
        example = moe_ffns[0]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        raise NotImplementedError("Ergo does not support elastic EP.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of ``compute_logits``, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def process_weights_after_loading(self) -> None:
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.process_weights_after_loading()

    @staticmethod
    def _transpose_in_out(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Router and shared-expert weights are stored ``[in, out]``."""
        for name, weight in weights:
            if name.endswith((".gate_kernel", ".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            self._transpose_in_out(weights), mapper=self.hf_to_vllm_mapper
        )
