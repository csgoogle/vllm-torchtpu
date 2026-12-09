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
"""TPU config validation hook and lazy HF config registration for Ergo.

Must remain free of torch, jax, torch_tpu, and numpy imports at module load
time so ``tests/models/test_model_directories.py`` passes its import-free check.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def try_register_ergo_hf_config() -> None:
    """Register ``ErgoConfig`` into vLLM and transformers if absent.

    vLLM v0.34.0 predates upstream Ergo support (vLLM PR #71117). Registering
    ``ErgoConfig`` lazily here lets vLLM parse ``model_type: "ergo"``
    checkpoints out of the box, while staying a no-op once upstream vLLM
    ships ``ErgoConfig`` or under import-free unit-test sandboxes.
    """
    # Under test_model_directories's sandbox, frameworks are blocked via None
    # entries in sys.modules; skip HF/vLLM config registration there.
    if "numpy" in sys.modules and sys.modules["numpy"] is None:
        return
    try:
        from vllm.transformers_utils.config import _CONFIG_REGISTRY
    except Exception:
        return

    if "ergo" in _CONFIG_REGISTRY:
        return

    from vllm_torchtpu.models.ergo.hf_config import ErgoConfig

    _CONFIG_REGISTRY["ergo"] = ErgoConfig
    try:
        from transformers import CONFIG_MAPPING

        if "ergo" not in CONFIG_MAPPING:
            CONFIG_MAPPING.register("ergo", ErgoConfig)
    except Exception:
        return


class TPUErgoConfig(VerifyAndUpdateConfig):
    """TPU-specific config validation for ``ErgoForCausalLM``."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        parallel = vllm_config.parallel_config
        allow_pp = os.environ.get("ERGO_ALLOW_PP", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if parallel.pipeline_parallel_size != 1 and not allow_pp:
            raise ValueError(
                "Ergo on TPU requires pipeline_parallel_size=1 "
                "(set ERGO_ALLOW_PP=1 to opt into experimental PP)."
            )
        allow_dcp = os.environ.get("ERGO_ALLOW_DCP", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if parallel.prefill_context_parallel_size != 1 or (
            parallel.decode_context_parallel_size != 1 and not allow_dcp
        ):
            raise ValueError(
                "Ergo on TPU does not support prefill/decode context parallelism yet "
                "(set ERGO_ALLOW_DCP=1 to opt into experimental DCP)."
            )
        if parallel.enable_eplb:
            raise ValueError("Ergo on TPU does not support EPLB yet.")
        if os.environ.get("TPU_MOE_SEQUENCE_PARALLEL", "").lower() in (
            "1",
            "true",
            "yes",
        ):
            raise ValueError(
                "Ergo on TPU does not support sequence-parallel MoE yet; "
                "unset TPU_MOE_SEQUENCE_PARALLEL."
            )
        if parallel.data_parallel_size > 1 and not parallel.enable_expert_parallel:
            raise ValueError(
                "Ergo DP attention on TPU requires --enable-expert-parallel."
            )
        if (
            parallel.enable_expert_parallel
            and parallel.expert_placement_strategy != "linear"
        ):
            raise ValueError("Ergo EP on TPU requires linear expert placement.")
