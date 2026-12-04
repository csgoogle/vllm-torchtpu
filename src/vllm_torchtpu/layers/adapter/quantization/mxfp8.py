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
"""MXFP8 quantization support for TPU (block-32 E4M3 weights + UE8M0 scales).

Loads checkpoints with ``quant_method: "mxfp8"`` / ``"modelopt_mxfp8"`` (such as
``Amazon-FMR/Ergo-mxfp8``) where routed experts are stored as ``float8_e4m3fn``
with per-32 UE8M0 scales along the contracting dimension, and non-expert linear
layers remain BF16.

By default, weights stay at native block-32 (lossless) and run on ``gmm_v2`` in
W8A16 mode (dequantized inside VMEM before MXU matmul). Setting
``ERGO_MXFP8_REQUANT_BLOCK_SIZE`` (or ``MOE_REQUANTIZE_BLOCK_SIZE``) to a
block size ``>= 128`` (e.g. 128, 256, 512) requantizes the weights at load time
so ``gmm_v2`` uses W8A8 FP8 MXU compute.
"""

from __future__ import annotations

import math
import os
import zlib
from typing import TYPE_CHECKING, cast

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import (
    QuantizationMethods,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMxFp8Config,
    ModelOptMxFp8FusedMoE,
)

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.configs import VllmQuantConfig
from vllm_torchtpu.layers.core.quant_methods import MXFP8, get_tpu_quant_method
from vllm_torchtpu.layers.core.quantization import (
    dequantize_tensor,
    e8m0_to_fp32_bits,
    quantize_tensor,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts

logger = init_logger(__name__)

MXFP8_BLOCK_SIZE = 32


def _use_compact_mxfp8_scales() -> bool:
    val = os.environ.get("ERGO_MXFP8_COMPACT_SCALES")
    if val is None or val == "":
        return True
    return val.strip().lower() not in ("0", "false", "no", "off")


def _to_gmm_scale(scale_f32: torch.Tensor) -> torch.Tensor:
    """Convert ``[E, N, num_blocks]`` FP32 scales to ``gmm_v2`` layout
    ``[E, num_blocks, 1, N]``."""
    return fresh_buffer(scale_f32.movedim(-1, 1).unsqueeze(-2))


def _to_compact_gmm_scale(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert ``[E, N, num_blocks]`` UE8M0 uint8 scales to compact 3D
    ``gmm_v2`` layout ``[E, num_blocks, N]`` (decoded to FP32 in VMEM)."""
    return fresh_buffer(scale_u8.movedim(-1, 1).contiguous())


def _requantize_mxfp8_weight(
    weight_fp8: torch.Tensor,
    scale_f32: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize block-32 MXFP8 ``[E, N, K]`` and requantize along ``K`` to
    ``block_size`` FP8 in K-major GMM layout ``([E, K, N], [E, K//B, 1, N])``.

    Processes experts in slices so peak device memory stays bounded on large
    MoE checkpoints.
    """
    num_experts, n_dim, k_dim = weight_fp8.shape
    if k_dim % block_size != 0:
        raise ValueError(
            f"MXFP8 requantization requires contracting dim {k_dim} to be "
            f"divisible by block_size={block_size}."
        )
    # Chunk along experts to cap transient FP32 dequant buffer at <= ~1 GiB.
    bytes_per_expert = n_dim * k_dim * 4
    chunk_experts = max(1, (1 << 30) // max(1, bytes_per_expert))

    out_weights: list[torch.Tensor] = []
    out_scales: list[torch.Tensor] = []
    for start in range(0, num_experts, chunk_experts):
        end = min(start + chunk_experts, num_experts)
        dequant = dequantize_tensor(
            weight_fp8[start:end],
            scale_f32[start:end],
            axis=-1,
            out_dtype=torch.float32,
        )
        q_w, q_s = quantize_tensor(
            dequant,
            quant_dtype=torch.float8_e4m3fn,
            axis=-1,
            block_size=block_size,
        )
        out_weights.append(q_w.transpose(1, 2).contiguous())
        out_scales.append(q_s.movedim(-1, 1).unsqueeze(-2).contiguous())

    if len(out_weights) == 1:
        return fresh_buffer(out_weights[0]), fresh_buffer(out_scales[0])
    return (
        fresh_buffer(torch.cat(out_weights, dim=0)),
        fresh_buffer(torch.cat(out_scales, dim=0)),
    )


@register_quantization_config(get_tpu_quant_method(MXFP8))
class VllmMxFp8Config(ModelOptMxFp8Config, VllmQuantConfig):
    """TPU-specific MXFP8 quantization configuration.

    Registered under ``"tpu-mxfp8"``. Non-expert linear layers delegate to
    ``VllmUnquantizedConfig`` (keeping BF16 and honoring
    ``QUANTIZE_ON_LOAD_PREFIXES``), while ``RoutedExperts`` uses
    ``VllmMxFp8MoEMethod``.
    """

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return MXFP8

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                VllmUnquantizedConfig,
            )

            return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)

        if isinstance(layer, RoutedExperts):
            moe_config = self.get_moe_config(layer)
            return VllmMxFp8MoEMethod(self, moe_config)

        if isinstance(layer, Attention):
            return None

        return None


class VllmMxFp8MoEMethod(TpuMoEActivationMixin, ModelOptMxFp8FusedMoE):
    """TPU-native MXFP8 MoE quantization method backed by ``gmm_v2``.

    Inherits ``create_weights`` from upstream ``ModelOptMxFp8FusedMoE`` while
    bypassing its CUDA-only ``__init__`` backend selection.
    """

    def __init__(
        self,
        quant_config: ModelOptMxFp8Config,
        moe_config: FusedMoEConfig,
    ) -> None:
        FusedMoEMethodBase.__init__(self, moe_config)
        self.quant_config = quant_config
        self.weight_block_size = [1, MXFP8_BLOCK_SIZE]

    @property
    def is_monolithic(self) -> bool:
        return True

    @property
    def supports_internal_mk(self) -> bool:
        return enable_pipelined_collective_and_compute()

    def _initialize_dummy_quantized_weights(self, layer: TpuRoutedExperts) -> None:
        """Populate finite, non-zero MXFP8 weights and UE8M0 scales under
        ``--load-format dummy`` so uninitialized ``0xff`` scale bytes never
        produce NaNs or Infs."""
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return
        load_format = vllm_config.load_config.load_format
        load_format = getattr(load_format, "value", load_format)
        if str(load_format).lower() != "dummy":
            return
        seed = zlib.crc32(str(getattr(layer, "layer_name", "experts")).encode())
        seed += 1234 + int(self.moe.ep_rank) * 104729 + int(self.moe.tp_rank)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for weight_param, scale_param in (
            (layer.w13_weight, layer.w13_weight_scale),
            (layer.w2_weight, layer.w2_weight_scale),
        ):
            signs = torch.randint(
                0,
                2,
                weight_param.shape,
                dtype=torch.int8,
                device="cpu",
                generator=generator,
            )
            vals = (signs.to(torch.bfloat16) * 1.0 - 0.5).to(torch.float8_e4m3fn)
            weight_param.data.copy_(vals.to(weight_param.device))
            fan_in = weight_param.shape[-1]
            scale_code = max(0, min(254, 127 - round(0.5 * math.log2(max(1, fan_in)))))
            scale_param.data.fill_(scale_code)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        assert not self.moe.has_bias, "TPU MXFP8 MoE path does not support bias."

        self._initialize_dummy_quantized_weights(layer)
        activation_str = self._set_tpu_activation(layer)

        w13_weight_raw = layer.w13_weight.data
        w2_weight_raw = layer.w2_weight.data
        w13_scale_raw = layer.w13_weight_scale.data
        w2_scale_raw = layer.w2_weight_scale.data

        if activation_str == "swigluoai":
            w13_weight_raw = torch.cat(
                [w13_weight_raw[:, ::2, :], w13_weight_raw[:, 1::2, :]], dim=1
            ).contiguous()
            w13_scale_raw = torch.cat(
                [w13_scale_raw[:, ::2, :], w13_scale_raw[:, 1::2, :]], dim=1
            ).contiguous()

        requant_block = (
            envs.ERGO_MXFP8_REQUANT_BLOCK_SIZE or envs.MOE_REQUANTIZE_BLOCK_SIZE
        )
        # Compact 3D uint8 UE8M0 scales require num_blocks to be a multiple of
        # TPU uint8 sublane tiling (32 on v7x/v6e, 16 on v5) so gmm_v2 can tile
        # K without padding. Keep 4x smaller HBM footprint and lossless decode.
        can_compact = (
            requant_block is None
            and _use_compact_mxfp8_scales()
            and w13_scale_raw.dtype == torch.uint8
            and w2_scale_raw.dtype == torch.uint8
            and w13_scale_raw.shape[-1] % 32 == 0
            and w2_scale_raw.shape[-1] % 32 == 0
        )
        if requant_block is not None:
            w13_scale_f32 = e8m0_to_fp32_bits(w13_scale_raw)
            w2_scale_f32 = e8m0_to_fp32_bits(w2_scale_raw)
            w13_weight, w13_scale_out = _requantize_mxfp8_weight(
                w13_weight_raw, w13_scale_f32, requant_block
            )
            w2_weight, w2_scale_out = _requantize_mxfp8_weight(
                w2_weight_raw, w2_scale_f32, requant_block
            )
            mode = f"FP8 requant block-{requant_block}"
        elif can_compact:
            w13_weight = fresh_buffer(w13_weight_raw.transpose(1, 2).contiguous())
            w2_weight = fresh_buffer(w2_weight_raw.transpose(1, 2).contiguous())
            w13_scale_out = _to_compact_gmm_scale(w13_scale_raw)
            w2_scale_out = _to_compact_gmm_scale(w2_scale_raw)
            mode = "MXFP8 native block-32 (compact uint8 UE8M0)"
        else:
            # Native block-32 MXFP8 with expanded FP32 [E, K//32, 1, N] scales.
            w13_scale_f32 = e8m0_to_fp32_bits(w13_scale_raw)
            w2_scale_f32 = e8m0_to_fp32_bits(w2_scale_raw)
            w13_weight = fresh_buffer(w13_weight_raw.transpose(1, 2).contiguous())
            w2_weight = fresh_buffer(w2_weight_raw.transpose(1, 2).contiguous())
            w13_scale_out = _to_gmm_scale(w13_scale_f32)
            w2_scale_out = _to_gmm_scale(w2_scale_f32)
            mode = "MXFP8 native block-32"

        layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale_out, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale_out, requires_grad=False)

        if layer.w13_weight.device.type == "tpu":
            synchronize_tensors(
                [
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.w13_weight_scale,
                    layer.w2_weight_scale,
                ]
            )

        logger.info_once(
            "MXFP8 MoE weights processed (%s): w13=%s, w2=%s, "
            "w13_scale=%s, w2_scale=%s",
            mode,
            tuple(layer.w13_weight.shape),
            tuple(layer.w2_weight.shape),
            tuple(layer.w13_weight_scale.shape),
            tuple(layer.w2_weight_scale.shape),
        )
        use_ep = layer.moe_config.moe_parallel_config.use_ep
        if use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=use_ep,
            skip_padded_tokens=envs.TPU_MOE_SKIP_PADDED_TOKENS,
        )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )
        pipelined = enable_pipelined_collective_and_compute()
        if envs.TPU_MOE_SKIP_PADDED_TOKENS:
            topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
                topk_ids,
                topk_weights,
                is_local_tensor=pipelined,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )
        kwargs = {
            "topk_weights_float32": self._tpu_topk_weights_float32,
            "hidden_states": x,
            "w1": layer.w13_weight,
            "w2": layer.w2_weight,
            "w1_scale": layer.w13_weight_scale,
            "w2_scale": layer.w2_weight_scale,
            "w1_bias": None,
            "w2_bias": None,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "skip_padded_tokens": envs.TPU_MOE_SKIP_PADDED_TOKENS,
        }
        if pipelined:
            return pipelined_fused_moe_gmm(
                **kwargs,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )
        return fused_moe_gmm(**kwargs)
