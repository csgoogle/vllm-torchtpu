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

Kept import-free at module level per ``docs/developers_guide/model_directories.md``.
"""


def register() -> None:
    """Register Ergo architecture, config hook, and HF config shim."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.ergo.config import (
        TPUErgoConfig,
        try_register_ergo_hf_config,
    )

    ModelRegistry.register_model(
        "ErgoForCausalLM",
        "vllm_torchtpu.models.ergo.model:ErgoForCausalLM",
    )
    MODELS_CONFIG_MAP["ErgoForCausalLM"] = TPUErgoConfig
    try_register_ergo_hf_config()
