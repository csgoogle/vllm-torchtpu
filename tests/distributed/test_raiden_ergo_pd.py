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
"""Deviceless unit tests for pure-FA + DFlash/DSpark Raiden Stage-3 admission."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import seq_on_lane as sol
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPURaidenConnectorWorker
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer

from .raiden_test_utils import FakeTensor

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"


@pytest.fixture(autouse=True)
def _restore_lazy_tpu_env_attributes():
    original = {
        key: vars(tpu_envs)[key]
        for key in tpu_envs.environment_variables
        if key in vars(tpu_envs)
    }
    yield
    for key in tpu_envs.environment_variables:
        if key in original:
            setattr(tpu_envs, key, original[key])
        else:
            vars(tpu_envs).pop(key, None)


def _make_ergo_worker(
    *,
    is_producer: bool = True,
    tp_rank: int = 0,
    tp_size: int = 16,
    dcp_size: int = 1,
    block_size: int = 512,
    num_hidden_layers: int = 64,
    num_kv_heads: int = 8,
    dst_dcp_size: int = 1,
) -> TPURaidenConnectorWorker:
    cfg = MagicMock()
    cfg.speculative_config = None
    cfg.additional_config = {}
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.kv_transfer_config.kv_role = "kv_producer" if is_producer else "kv_consumer"
    cfg.kv_transfer_config.is_kv_producer = is_producer
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cfg.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": dst_dcp_size,
    }
    cfg.cache_config.block_size = block_size
    cfg.cache_config.enable_prefix_caching = True
    cfg.model_config.max_model_len = 1048576
    cfg.model_config.architecture = "ErgoForCausalLM"
    cfg.model_config.hf_config = SimpleNamespace(
        num_hidden_layers=num_hidden_layers,
        num_key_value_heads=num_kv_heads,
        linear_num_key_heads=0,
        linear_num_value_heads=0,
    )
    cfg.model_config.hf_text_config = cfg.model_config.hf_config
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.tensor_parallel_size = tp_size
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = dcp_size
    cfg.parallel_config.cp_kv_cache_interleave_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    with (
        patch(f"{_MOD}.get_tensor_model_parallel_rank", return_value=tp_rank),
        patch(f"{_MOD}.get_tensor_model_parallel_world_size", return_value=tp_size),
        patch(f"{_MOD}.dist_utils.get_kv_transfer_port", return_value=9100),
    ):
        return TPURaidenConnectorWorker(cfg)


def _setup_sol_env(monkeypatch, *, dst_shards: int = 16, per_layer_tags: bool = False):
    monkeypatch.setattr(tpu_envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", True, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_QWEN35_ADMISSION", True, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_RESHARD_IMPL", "store", raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_ADVERTISE_HOST", "10.0.0.1", raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_RESHARD_PORT_BASE", 27000, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_STORE_DISPATCH_PORT_BASE", 27100, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_TRANSFER_PARALLELISM", 16, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_DST_SHARDS", dst_shards, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_POOL_TAGS_PER_LAYER", per_layer_tags, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_JOB_NAME", "prefill", raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_ENGINE_ID", "ergo-8p8d", raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_KV_RESHARD_TRANSPORT", "raiden", raising=False)
    monkeypatch.setattr(tc, "_raiden_seq_on_lane_layout", lambda: True)


def _ergo_sol_runner(*, drafter=None, target_layers=4, draft_layer_names=()):
    # [pages, kv_rows=2 (1 local KV head K+V), packed_rows=32 (128/4), packing=4, page_tokens=128]
    # 16 pages = 2048 tokens = 4 logical blocks of 512 tokens.
    named = {
        f"model.layers.{i}.attention.attn": FakeTensor(
            (16, 2, 32, 4, 128), 1, dtype="torch.float8_e4m3fn"
        )
        for i in range(target_layers)
    }
    for name in draft_layer_names:
        named[name] = FakeTensor(
            (16, 2, 32, 4, 128), 1, dtype="torch.float8_e4m3fn"
        )
    group = SimpleNamespace(
        layer_names=tuple(named.keys()),
        kv_cache_spec=SimpleNamespace(
            block_size=512,
            num_kv_heads=1,
            head_size=128,
        ),
    )
    runner = SimpleNamespace(
        kv_caches=list(named.values()),
        kv_cache_raw_tensors=(),
        kv_cache_config=SimpleNamespace(kv_cache_groups=(group,)),
        bm_pool_layout=None,
        drafter=drafter,
    )
    return named, runner


@pytest.mark.parametrize("proposer_cls", [DFlashProposer, DSparkProposer])
@pytest.mark.parametrize(
    "draft_names,expected_indices",
    [
        # Ergo-dspark names draft layers starting at num_hidden_layers (64..66).
        (
            [
                "model.layers.64.self_attn.attn",
                "model.layers.65.self_attn.attn",
                "model.layers.66.self_attn.attn",
            ],
            [0, 1, 2, 3, 64, 65, 66],
        ),
        # Standalone draft module names starting at layers.0..1 must offset past target.
        (
            [
                "draft.layers.0.self_attn.attn",
                "draft.layers.1.self_attn.attn",
            ],
            [0, 1, 2, 3, 64, 65],
        ),
    ],
)
def test_pure_fa_dflash_dspark_admission_orders_draft_layers_without_gdn(
    monkeypatch, proposer_cls, draft_names, expected_indices
):
    _setup_sol_env(monkeypatch, dst_shards=16, per_layer_tags=False)
    worker = _make_ergo_worker(is_producer=True, tp_rank=0, tp_size=16)

    # Create a lightweight proposer instance without touching TPU device setup.
    drafter = object.__new__(proposer_cls)
    drafter._draft_attn_layer_names = set(draft_names)

    named, runner = _ergo_sol_runner(
        drafter=drafter,
        target_layers=4,
        draft_layer_names=list(reversed(draft_names)),
    )
    worker.named_kv_caches = named

    captured = {}

    def fake_register(*, engine, manifest, controller_address):
        captured["manifest"] = manifest
        return {"registered": True}

    fake_engine = MagicMock()
    fake_engine.register_pools.return_value = {}
    monkeypatch.setattr(worker, "_maybe_host_reshard_store", lambda: None)
    monkeypatch.setattr(
        worker, "_construct_raiden_transfer_engine", lambda _s: fake_engine
    )
    monkeypatch.setattr(worker, "_register_raiden_stage3_work_unit", fake_register)
    monkeypatch.setattr(
        worker,
        "_gdn_head_geometry",
        lambda: (_ for _ in ()).throw(AssertionError("_gdn_head_geometry must not be called")),
    )

    worker._admit_raiden_hybrid_kv_cache(runner)

    manifest = captured["manifest"]
    assert worker._stage3_state_group_count == 0
    assert worker._stage3_state_pool_spans(None, 0, 16) == []
    assert len(manifest.pools) == 4 + len(draft_names)
    assert all(p.tag == "fa" for p in manifest.pools)
    # Every draft layer must order strictly after all target layers (0..3).
    assert [p.layer_name for p in manifest.pools[:4]] == [
        f"model.layers.{i}.attention.attn" for i in range(4)
    ]
    assert [p.layer_name for p in manifest.pools[4:]] == draft_names
    assert [
        int(p.layer_name.split(".layers.")[1].split(".")[0])
        for p in manifest.pools
    ] == [0, 1, 2, 3] + [
        int(n.split(".layers.")[1].split(".")[0]) for n in draft_names
    ]
    assert len(expected_indices) == 4 + len(draft_names)


def test_pure_fa_errored_dst_dcp_still_fails_before_host_store(monkeypatch):
    _setup_sol_env(monkeypatch, dst_shards=16)
    worker = _make_ergo_worker(is_producer=True, tp_rank=0, tp_size=16, dst_dcp_size=3)
    named, runner = _ergo_sol_runner(drafter=None, target_layers=2)
    worker.named_kv_caches = named

    host_store = MagicMock()
    monkeypatch.setattr(worker, "_maybe_host_reshard_store", host_store)

    with pytest.raises(ValueError, match="destination DCP size"):
        worker._admit_raiden_hybrid_kv_cache(runner)
    host_store.assert_not_called()


def test_mamba_spec_with_zero_gdn_heads_still_fails_closed(monkeypatch):
    from vllm.v1.kv_cache_interface import MambaSpec

    _setup_sol_env(monkeypatch, dst_shards=16)
    worker = _make_ergo_worker(is_producer=True, tp_rank=0, tp_size=16)
    named, runner = _ergo_sol_runner(drafter=None, target_layers=1)
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=(
            runner.kv_cache_config.kv_cache_groups[0],
            SimpleNamespace(
                layer_names=("model.layers.1.linear_attn",),
                kv_cache_spec=MambaSpec(
                    shapes=((1, 4, 8), (1, 8, 128, 128)),
                    dtypes=("torch.bfloat16", "torch.float32"),
                    block_size=512,
                ),
            ),
        )
    )
    worker.named_kv_caches = named
    monkeypatch.setattr(worker, "_maybe_host_reshard_store", lambda: None)

    with pytest.raises(ValueError, match="GDN head counts and parallel size must be positive"):
        worker._admit_raiden_hybrid_kv_cache(runner)


def test_stage3_group_window_tokens_handles_mixed_and_swa_uniform_specs():
    mixed = SimpleNamespace(
        kv_cache_specs={
            "model.layers.0.attention.attn": SimpleNamespace(sliding_window=512),
            "model.layers.3.attention.attn": SimpleNamespace(sliding_window=None),
        }
    )
    assert tc._stage3_group_window_tokens(mixed) is None

    pure_swa = SimpleNamespace(
        kv_cache_specs={
            "model.layers.0.self_attn": SimpleNamespace(sliding_window=512),
            "model.layers.2.self_attn": SimpleNamespace(sliding_window=512),
        }
    )
    assert tc._stage3_group_window_tokens(pure_swa) == 512


def test_patched_promote_unifies_ergo_plus_dspark_under_disable_hybrid_kv():
    import torch
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        SlidingWindowSpec,
        UniformTypeKVCacheSpecs,
    )
    from vllm_torchtpu import _patch_vllm_hybrid_pcp_block_sizes

    _patch_vllm_hybrid_pcp_block_sizes()

    specs = {
        "model.layers.0.attention.attn": SlidingWindowSpec(
            block_size=512, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn, sliding_window=512
        ),
        "model.layers.3.attention.attn": FullAttentionSpec(
            block_size=512, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn
        ),
        "model.layers.64.self_attn.attn": SlidingWindowSpec(
            block_size=512, num_kv_heads=1, head_size=128, dtype=torch.float8_e4m3fn, sliding_window=32768
        ),
    }
    promoted = kv_cache_planning._promote_local_kv_cache_specs(dict(specs))
    assert all(isinstance(s, FullAttentionSpec) for s in promoted.values())
    assert all(s.sliding_window is None for s in promoted.values())

    uniform = UniformTypeKVCacheSpecs.from_specs(promoted)
    assert uniform is not None
    groups = kv_cache_planning._get_kv_cache_groups_uniform_type(uniform)
    assert len(groups) == 1
    transfer_groups = tc._stage3_transfer_groups(groups, multi_group=False)
    assert len(transfer_groups) == 1
    assert transfer_groups[0].window_tokens is None


def test_sol_lowering_for_ergo_tp16_replicated_kv_heads():
    # Ergo nkv=8 at TP=16 producer -> TP=16 DCP=1 consumer (2 replicas per KV head).
    # Pairs of producer replicas (r, r^1) share one KV head; only matching
    # replica delivers spans to the corresponding consumer shard.
    geometry = sol.SolFaGeometry(kv_rows=2, packed_rows=32, page_tokens=128)
    total_spans = 0
    dst_shards_hit: set[int] = set()
    for tp_rank in range(16):
        reg = sol.lower_fa_spans_sol(
            num_tokens=640,  # 5 kernel pages = 2 manager blocks of 512 tokens
            transfer_rank=0,
            parallelism=1,
            interleave_tokens=1,
            page_tokens=512,
            geometry=geometry,
            dst_shards=16,
            block_ids=[10, 11],
            producer_tp_size=16,
            producer_tp_rank=tp_rank,
            total_kv_heads=8,
            dst_dcp_size=1,
        )
        assert len(reg.spans) == 5
        dst_shards_hit.update(s.dst_unit_ordinal for s in reg.spans)
        total_spans += len(reg.spans)
    assert dst_shards_hit == set(range(16))
    assert total_spans == 16 * 5
