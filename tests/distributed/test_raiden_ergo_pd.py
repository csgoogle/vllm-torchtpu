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


# ---------------------------------------------------------------------------
# Opt-in SOL multi-group HMA (TPU_RAIDEN_SOL_MULTI_GROUP=1) + sticky proxy
# ---------------------------------------------------------------------------


def _ergo_kvg8_hma_runner(*, dcp_size: int = 1, num_pages: int = 1024):
    """Exact 9-group Ergo + DSpark HMA layout (kvg=8):
      g0..g5: 6 groups x 8 SWA-512 layers   (48 layers, window=512)
      g6..g7: 2 groups x 8 Full-NoPE layers (16 layers, window=None)
      g8:     1 group  x 5 DSpark-32K layers (5 layers, window=32768)
    On DCP>1, SlidingWindowSpec sets dcp_sharded=False while FullAttentionSpec
    keeps dcp_sharded=True (matching kv_cache_manager.py:486-506).
    """
    swa_layers = [
        f"model.layers.{i}.attention.attn" for i in range(64) if i % 4 != 3
    ]
    full_layers = [
        f"model.layers.{i}.attention.attn" for i in range(64) if i % 4 == 3
    ]
    draft_layers = [f"model.layers.{64 + i}.self_attn.attn" for i in range(5)]
    assert len(swa_layers) == 48 and len(full_layers) == 16 and len(draft_layers) == 5

    named = {
        name: FakeTensor((num_pages, 2, 32, 4, 128), 1, dtype="torch.float8_e4m3fn")
        for name in (*swa_layers, *full_layers, *draft_layers)
    }
    groups = []
    # 6 SWA-512 groups of 8 layers each
    for g in range(6):
        groups.append(
            SimpleNamespace(
                layer_names=tuple(swa_layers[g::6]),
                kv_cache_spec=SimpleNamespace(
                    block_size=512,
                    num_kv_heads=1,
                    head_size=128,
                    sliding_window=512,
                    dcp_sharded=(dcp_size == 1),
                ),
            )
        )
    # 2 Full-NoPE groups of 8 layers each
    for g in range(2):
        groups.append(
            SimpleNamespace(
                layer_names=tuple(full_layers[g::2]),
                kv_cache_spec=SimpleNamespace(
                    block_size=512,
                    num_kv_heads=1,
                    head_size=128,
                    sliding_window=None,
                    dcp_sharded=True,
                ),
            )
        )
    # 1 DSpark-32K group of 5 real layers (3 HBM padding slots absent from named)
    groups.append(
        SimpleNamespace(
            layer_names=tuple(draft_layers),
            kv_cache_spec=SimpleNamespace(
                block_size=512,
                num_kv_heads=1,
                head_size=128,
                sliding_window=32768,
                dcp_sharded=(dcp_size == 1),
            ),
        )
    )
    drafter = object.__new__(DSparkProposer)
    drafter._draft_attn_layer_names = set(draft_layers)
    runner = SimpleNamespace(
        kv_caches=list(named.values()),
        kv_cache_raw_tensors=(),
        kv_cache_config=SimpleNamespace(kv_cache_groups=tuple(groups)),
        bm_pool_layout=None,
        drafter=drafter,
    )
    return named, runner


def _admit_hma_worker(
    monkeypatch,
    *,
    is_producer: bool,
    tp_rank: int = 0,
    tp_size: int = 16,
    dcp_size: int = 1,
    dst_shards: int = 16,
    dst_dcp_size: int = 1,
    per_layer_tags: bool = False,
):
    _setup_sol_env(monkeypatch, dst_shards=dst_shards, per_layer_tags=per_layer_tags)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_SOL_MULTI_GROUP", True, raising=False)
    worker = _make_ergo_worker(
        is_producer=is_producer,
        tp_rank=tp_rank,
        tp_size=tp_size,
        dcp_size=dcp_size,
        dst_dcp_size=dst_dcp_size,
    )
    named, runner = _ergo_kvg8_hma_runner(dcp_size=dcp_size)
    worker.named_kv_caches = named
    fake_engine = MagicMock()
    fake_engine.register_pools.return_value = {}
    monkeypatch.setattr(worker, "_maybe_host_reshard_store", lambda: None)
    monkeypatch.setattr(
        worker, "_construct_raiden_transfer_engine", lambda _s: fake_engine
    )
    monkeypatch.setattr(
        worker,
        "_register_raiden_stage3_work_unit",
        lambda *, engine, manifest, controller_address: {"registered": True},
    )
    worker._admit_raiden_hybrid_kv_cache(runner)
    return worker, runner


def test_sol_multi_group_default_off_guard_preserves_single_group(monkeypatch):
    _setup_sol_env(monkeypatch, dst_shards=16)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_SOL_MULTI_GROUP", False, raising=False)
    assert not tc._use_raiden_sol_multi_group()

    _, runner = _ergo_kvg8_hma_runner(dcp_size=1)
    with pytest.raises(ValueError, match="exactly one full-attention KV cache group"):
        tc._stage3_transfer_groups(
            runner.kv_cache_config.kv_cache_groups,
            multi_group=False,
            allow_multi_group=tc._use_raiden_sol_multi_group(),
        )

    # Single-group fingerprint omits fa_group_tags (byte-identical to baseline).
    named_1g, runner_1g = _ergo_sol_runner(drafter=None, target_layers=4)
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    manifest_1g = sol.build_qwen35_pool_manifest_sol(
        named_kv_caches=named_1g,
        kv_cache_groups=runner_1g.kv_cache_config.kv_cache_groups,
        raw_tensors=(),
        gdn_geometry=rpm.GdnHeadGeometry(0, 0, 1, 1, 4),
    )
    _, payload_1g = sol.measured_sol_layout_fingerprint(
        manifest_1g,
        layout_getter=lambda _t: (sol.EXPECTED_SOL_MINOR_TO_MAJOR, sol.EXPECTED_SOL_TILES, 8),
        package_version=lambda _pkg: "0.0-test",
    )
    assert "fa_group_tags" not in payload_1g


def test_sol_multi_group_kvg8_manifest_and_fingerprint_parity(monkeypatch):
    layout_getter = lambda _t: (sol.EXPECTED_SOL_MINOR_TO_MAJOR, sol.EXPECTED_SOL_TILES, 8)
    pkg_ver = lambda _pkg: "0.0-test"

    p_worker, _ = _admit_hma_worker(
        monkeypatch, is_producer=True, tp_size=16, dcp_size=1, dst_shards=16, dst_dcp_size=2
    )
    d_dcp2_worker, _ = _admit_hma_worker(
        monkeypatch, is_producer=False, tp_size=16, dcp_size=2, dst_shards=16, dst_dcp_size=2
    )
    d_tp8_worker, _ = _admit_hma_worker(
        monkeypatch, is_producer=False, tp_size=8, dcp_size=1, dst_shards=8, dst_dcp_size=1
    )

    assert len(p_worker._stage3_sol_transfer_groups) == 9
    assert len(p_worker._raiden_manifest.pools) == 69
    expected_tags = [f"fa.g{i}" for i in range(9)]
    assert sorted(p_worker._raiden_manifest.tag_counts()) == expected_tags
    # 6 x 8 SWA + 2 x 8 Full + 1 x 5 DSpark (3 padding slots never transferred)
    assert [p_worker._raiden_manifest.tag_counts()[t] for t in expected_tags] == [
        8, 8, 8, 8, 8, 8, 8, 8, 5,
    ]
    assert sol.sol_fa_page_tokens(p_worker._raiden_manifest) == 512

    fp_p, payload_p = sol.measured_sol_layout_fingerprint(
        p_worker._raiden_manifest, layout_getter=layout_getter, package_version=pkg_ver
    )
    fp_d_dcp2, _ = sol.measured_sol_layout_fingerprint(
        d_dcp2_worker._raiden_manifest, layout_getter=layout_getter, package_version=pkg_ver
    )
    fp_d_tp8, _ = sol.measured_sol_layout_fingerprint(
        d_tp8_worker._raiden_manifest, layout_getter=layout_getter, package_version=pkg_ver
    )
    assert payload_p["fa_group_tags"] == expected_tags
    assert fp_p == fp_d_dcp2 == fp_d_tp8


def _make_hma_block_tables(num_tokens: int, *, dcp_size: int = 1) -> list[list[int]]:
    """Build realistic per-group block tables with block 0 for freed SWA pages."""
    tables: list[list[int]] = []
    next_bid = 100
    specs = [(512, 512)] * 6 + [(512 * dcp_size, None)] * 2 + [(512, 32768)]
    for logical_bs, win in specs:
        n_blocks = (num_tokens + logical_bs - 1) // logical_bs
        dropped = tc._stage3_skipped_window_pages(
            num_tokens=num_tokens, page_tokens=logical_bs, window_tokens=win
        )
        ids = [0] * min(dropped, n_blocks)
        for _ in range(n_blocks - len(ids)):
            ids.append(next_bid)
            next_bid += 1
        tables.append(ids)
    return tables


@pytest.mark.parametrize("num_tokens", [131072, 130559])
def test_sol_multi_group_1p16_to_1d16_dcp2_producer_lowering_and_trimming(
    monkeypatch, num_tokens
):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        SendMeta,
        TPUConnectorMetadata,
    )

    p_tables = _make_hma_block_tables(num_tokens, dcp_size=1)
    dst_shards_by_tag: dict[str, set[int]] = {f"fa.g{i}": set() for i in range(9)}
    bytes_by_tag: dict[str, int] = {f"fa.g{i}": 0 for i in range(9)}

    for tp_rank in range(16):
        worker, _ = _admit_hma_worker(
            monkeypatch,
            is_producer=True,
            tp_rank=tp_rank,
            tp_size=16,
            dcp_size=1,
            dst_shards=16,
            dst_dcp_size=2,
        )
        worker._raiden_work_unit = f"unit-{tp_rank}"
        facade = MagicMock()
        monkeypatch.setattr(worker, "_require_stage3_controller", lambda: (facade, "addr"))

        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req-1"] = SendMeta(
            uuid=42,
            local_block_ids=list(p_tables[0]),
            num_tokens=num_tokens,
            expiration_time=9999999999.0,
            group_block_ids=[list(t) for t in p_tables],
        )
        worker._register_stage3_request_blocks(meta)
        facade.register_request_blocks.assert_called_once()
        kwargs = facade.register_request_blocks.call_args.kwargs
        regs = {reg.tag: reg for reg in kwargs["pool_spans"]}

        if tp_rank % 2 == 0:
            # Even ranks ship Full-NoPE (split across 2 DCP lanes) + even SWA/DSpark.
            assert set(regs) == {f"fa.g{i}" for i in range(9)}
        else:
            # Odd ranks ship ONLY odd SWA/DSpark (Full-NoPE already shipped by even).
            assert set(regs) == {f"fa.g{i}" for i in (0, 1, 2, 3, 4, 5, 8)}

        for tag, reg in regs.items():
            bytes_by_tag[tag] += reg.declared_bytes
            for span in reg.spans:
                dst_shards_by_tag[tag].add(span.dst_unit_ordinal)

    # Every single group must cover all 16 destination shards!
    for tag, shards in dst_shards_by_tag.items():
        assert shards == set(range(16)), f"{tag} missed shards: {shards}"

    # Verify window trimming shrunk SWA-512 & DSpark-32K drastically vs Full-NoPE:
    # Full-NoPE has 1x copy split across DCP=2; SWA/DSpark are replicated across 2 DCP
    # lanes (2x), yet trimmed to ~1-2 blocks (SWA) and ~64-65 blocks (DSpark).
    assert bytes_by_tag["fa.g0"] < bytes_by_tag["fa.g6"] // 50
    assert bytes_by_tag["fa.g8"] <= bytes_by_tag["fa.g6"]


def test_sol_multi_group_consumer_dcp2_cold_and_prefix_aware_loads(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import LoadMeta

    num_tokens = 131072
    d_tables = _make_hma_block_tables(num_tokens, dcp_size=2)
    worker, runner = _admit_hma_worker(
        monkeypatch,
        is_producer=False,
        tp_rank=0,
        tp_size=16,
        dcp_size=2,
        dst_shards=16,
        dst_dcp_size=2,
    )
    geo = sol.sol_fa_geometry_from_manifest(worker._raiden_manifest)

    # 1. Cold load (skip_tokens=0): Full-NoPE=128 blks, SWA-512=1 blk, DSpark=64 blks.
    cold_meta = LoadMeta(
        uuid=7,
        source_req_id="src-1",
        local_block_ids=list(d_tables[0]),
        num_tokens=num_tokens,
        src_controller_address="10.0.0.1:27000",
        src_job_name="prefill",
        src_engine_id="ergo-p",
        src_data_replica_idx=0,
        src_parallelism=16,
        group_block_ids=[list(t) for t in d_tables],
        skip_tokens=0,
    )
    tags, dst_blocks, dst_counts, clip_kwargs, skip_tok, skip_b = (
        worker._stage3_load_wire_args(cold_meta, list(d_tables[0]), num_tokens)
    )
    assert tags == [f"fa.g{i}" for i in range(9)]
    assert dst_counts == [1, 1, 1, 1, 1, 1, 128, 128, 64]
    assert len(dst_blocks) == sum(dst_counts)
    assert clip_kwargs == {}
    assert skip_tok == 0 and skip_b == 0

    # 2. Warm prefix-aware load (skip_tokens=130048 = 127*1024 = 254*512):
    # - SWA-512 (g0..g5): dropped=255 > prefix=254 -> 1 blk, skip=0
    # - Full-NoPE (g6..g7): dropped=0, prefix=127 -> 1 blk [ids[127]], skip=127*512
    # - DSpark-32K (g8): dropped=192, prefix=254 -> skip_live=62 -> 2 blks [254,255]
    warm_meta = LoadMeta(
        uuid=8,
        source_req_id="src-2",
        local_block_ids=list(d_tables[0]),
        num_tokens=num_tokens,
        src_controller_address="10.0.0.1:27000",
        src_job_name="prefill",
        src_engine_id="ergo-p",
        src_data_replica_idx=0,
        src_parallelism=16,
        group_block_ids=[list(t) for t in d_tables],
        skip_tokens=130048,
    )
    tags, dst_blocks, dst_counts, clip_kwargs, skip_tok, _ = (
        worker._stage3_load_wire_args(warm_meta, list(d_tables[0]), num_tokens)
    )
    assert dst_counts == [1, 1, 1, 1, 1, 1, 1, 1, 2]
    expected_nope_skip = sol.sol_fa_skip_bytes(127 * 512, geometry=geo, dst_shards=1)
    expected_dspark_skip = sol.sol_fa_skip_bytes(62 * 512, geometry=geo, dst_shards=1)
    assert clip_kwargs["dst_skip_bytes"] == [
        0, 0, 0, 0, 0, 0,
        expected_nope_skip, expected_nope_skip,
        expected_dspark_skip,
    ]
    # Verify DSpark suffix pulls ONLY the trailing 2 newly-allocated blocks (no cached overwrite).
    assert dst_blocks[-2:] == d_tables[8][254:]
    assert dst_blocks[-4:-2] == [d_tables[6][127], d_tables[7][127]]

    # 3. Scheduler-side validation under DCP=2: accepts 1024-aligned skip, fails closed on 512.
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_PREFIX_AWARE_LOAD", True, raising=False)
    monkeypatch.setattr(tc, "_prefix_aware_load_supported", lambda: True)
    sched = tc.TPURaidenConnectorScheduler(worker.vllm_config)
    sched._stage3_transfer_groups = worker._stage3_sol_transfer_groups
    sched._stage3_fa_group_index = 0

    def _make_req(req_id: str):
        return SimpleNamespace(
            request_id=req_id,
            num_computed_tokens=0,
            kv_transfer_params={
                "req_id": f"src-{req_id}",
                "uuid": 99,
                "num_tokens": num_tokens,
                "src_controller_address": "10.0.0.1:27000",
                "src_job_name": "prefill",
                "src_engine_id": "ergo-p",
                "src_data_replica_idx": 0,
                "src_parallelism": 16,
            },
        )

    blocks_obj = SimpleNamespace(get_block_ids=lambda: tuple(d_tables))
    req_ok = _make_req("ok")
    sched._update_stage3_state_after_alloc(req_ok, blocks_obj, num_external_tokens=1024)
    assert not sched.reqs_to_load["ok"].fail_only
    assert sched.reqs_to_load["ok"].skip_tokens == 130048

    req_bad = _make_req("misaligned")
    sched._update_stage3_state_after_alloc(req_bad, blocks_obj, num_external_tokens=512)
    assert sched.reqs_to_load["misaligned"].fail_only


def test_sol_multi_group_heterogeneous_1p16_to_2d8_and_swa_partial_prefix_hit(
    monkeypatch,
):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        LoadMeta,
        SendMeta,
        TPUConnectorMetadata,
    )

    # num_tokens=130561 (256 blocks, last block has 1 token), skip=130560 (255 blocks):
    # SWA-512 dropped=254, prefix=255 -> skip_live_pages=1 (pulls ONLY block 255!).
    num_tokens = 130561
    p_tables = _make_hma_block_tables(num_tokens, dcp_size=1)
    dst_shards_by_tag: dict[str, set[int]] = {f"fa.g{i}": set() for i in range(9)}

    for tp_rank in range(16):
        worker, _ = _admit_hma_worker(
            monkeypatch,
            is_producer=True,
            tp_rank=tp_rank,
            tp_size=16,
            dcp_size=1,
            dst_shards=8,
            dst_dcp_size=1,
        )
        worker._raiden_work_unit = f"unit-{tp_rank}"
        facade = MagicMock()
        monkeypatch.setattr(worker, "_require_stage3_controller", lambda: (facade, "addr"))
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req-het"] = SendMeta(
            uuid=55,
            local_block_ids=list(p_tables[0]),
            num_tokens=num_tokens,
            expiration_time=9999999999.0,
            group_block_ids=[list(t) for t in p_tables],
        )
        worker._register_stage3_request_blocks(meta)
        kwargs = facade.register_request_blocks.call_args.kwargs
        if tp_rank % 2 == 0:
            assert len(kwargs["pool_spans"]) == 9
            for reg in kwargs["pool_spans"]:
                for span in reg.spans:
                    dst_shards_by_tag[reg.tag].add(span.dst_unit_ordinal)
        else:
            # Odd P ranks own 0 shards on TP=8 D and immediately self-complete.
            assert kwargs["pool_spans"] == []
            assert kwargs["block_ids"] == []
            assert worker._stage3_send_outcomes["req-het"] == "done"

    for tag, shards in dst_shards_by_tag.items():
        assert shards == set(range(8)), f"{tag} missed TP=8 shards: {shards}"

    # Consumer (4c TP=8, DCP=1) with 130560-token prefix hit:
    d_worker, _ = _admit_hma_worker(
        monkeypatch,
        is_producer=False,
        tp_rank=0,
        tp_size=8,
        dcp_size=1,
        dst_shards=8,
        dst_dcp_size=1,
    )
    d_tables = _make_hma_block_tables(num_tokens, dcp_size=1)
    geo = sol.sol_fa_geometry_from_manifest(d_worker._raiden_manifest)
    load_meta = LoadMeta(
        uuid=55,
        source_req_id="req-het",
        local_block_ids=list(d_tables[0]),
        num_tokens=num_tokens,
        src_controller_address="10.0.0.1:27000",
        src_job_name="prefill",
        src_engine_id="ergo-p",
        src_data_replica_idx=0,
        src_parallelism=16,
        group_block_ids=[list(t) for t in d_tables],
        skip_tokens=130560,
    )
    _, dst_blocks, dst_counts, clip_kwargs, _, _ = d_worker._stage3_load_wire_args(
        load_meta, list(d_tables[0]), num_tokens
    )
    # Every group pulls ONLY the single newly-allocated tail block (block 255).
    assert dst_counts == [1] * 9
    assert dst_blocks == [t[255] for t in d_tables]
    assert clip_kwargs["dst_skip_bytes"] == [
        sol.sol_fa_skip_bytes(1 * 512, geometry=geo, dst_shards=1),
    ] * 6 + [
        sol.sol_fa_skip_bytes(255 * 512, geometry=geo, dst_shards=1),
    ] * 2 + [
        sol.sol_fa_skip_bytes(64 * 512, geometry=geo, dst_shards=1),
    ]


@pytest.mark.parametrize("dst_tp", [16, 32])
def test_sol_multi_group_1p16_to_dcp1_decode_tp16_and_tp32(monkeypatch, dst_tp):
    """P (TP16) -> D (TP16 or TP32, DCP=1): every destination shard of every
    group is covered by the producer spans, and the DCP=1 consumer loads the
    window-trimmed tail of each group."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        LoadMeta,
        SendMeta,
        TPUConnectorMetadata,
    )

    num_tokens = 93943  # e % 512 = 247: SWA keeps blocks 182..183
    p_tables = _make_hma_block_tables(num_tokens, dcp_size=1)
    covered: dict[str, set[int]] = {f"fa.g{i}": set() for i in range(9)}
    for tp_rank in range(16):
        worker, _ = _admit_hma_worker(
            monkeypatch,
            is_producer=True,
            tp_rank=tp_rank,
            tp_size=16,
            dcp_size=1,
            dst_shards=dst_tp,
            dst_dcp_size=1,
        )
        worker._raiden_work_unit = f"unit-{tp_rank}"
        facade = MagicMock()
        monkeypatch.setattr(worker, "_require_stage3_controller", lambda: (facade, "addr"))
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req-dcp1"] = SendMeta(
            uuid=66,
            local_block_ids=list(p_tables[0]),
            num_tokens=num_tokens,
            expiration_time=9999999999.0,
            group_block_ids=[list(t) for t in p_tables],
        )
        worker._register_stage3_request_blocks(meta)
        for reg in facade.register_request_blocks.call_args.kwargs["pool_spans"]:
            for span in reg.spans:
                covered[reg.tag].add(span.dst_unit_ordinal)
    for tag, shards in covered.items():
        assert shards == set(range(dst_tp)), f"{tag} missed shards: {shards}"

    d_worker, _ = _admit_hma_worker(
        monkeypatch,
        is_producer=False,
        tp_rank=0,
        tp_size=dst_tp,
        dcp_size=1,
        dst_shards=dst_tp,
        dst_dcp_size=1,
    )
    d_tables = _make_hma_block_tables(num_tokens, dcp_size=1)
    load_meta = LoadMeta(
        uuid=66,
        source_req_id="req-dcp1",
        local_block_ids=list(d_tables[0]),
        num_tokens=num_tokens,
        src_controller_address="10.0.0.1:27000",
        src_job_name="prefill",
        src_engine_id="ergo-p",
        src_data_replica_idx=0,
        src_parallelism=16,
        group_block_ids=[list(t) for t in d_tables],
        skip_tokens=0,
    )
    _, dst_blocks, dst_counts, _, _, _ = d_worker._stage3_load_wire_args(
        load_meta, list(d_tables[0]), num_tokens
    )
    nblk = (num_tokens + 511) // 512  # 184
    # SWA-512: 2 live pages; Full-NoPE: all 184; DSpark-32K: 65 live pages.
    assert dst_counts == [2] * 6 + [nblk] * 2 + [65]
    assert dst_blocks[:2] == d_tables[0][182:184]

def test_toy_proxy_sticky_session_routing():
    import importlib.util
    from pathlib import Path

    proxy_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "disagg"
        / "toy_proxy_server.py"
    )
    spec = importlib.util.spec_from_file_location("toy_proxy_server_test", proxy_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    router = mod._DecodeRouter(num_decodes=3, policy="sticky_session", log_interval_s=0)
    k1 = mod._extract_decode_session_key({"x-dynamo-session-id": "sess-A"}, {})
    k2 = mod._extract_decode_session_key({"x-session-id": "sess-B"}, {})
    # Prompt-token prefix fallback: turn 2 extends turn 1 (>1024 shared tokens).
    base_toks = list(range(1200))
    k3_t1 = mod._extract_decode_session_key({}, {"prompt": base_toks})
    k3_t2 = mod._extract_decode_session_key({}, {"prompt": base_toks + [9999, 8888]})
    assert k3_t1 == k3_t2 and k3_t1 is not None

    d1 = router.acquire(k1)
    d2 = router.acquire(k2)
    d3 = router.acquire(k3_t1)
    assert {d1, d2, d3} == {0, 1, 2}  # balanced across all 3 replicas
    router.release(d1)
    router.release(d2)
    router.release(d3)

    # Multi-turn follow-ups must stick to their original decode replicas.
    assert router.acquire(k1) == d1
    assert router.acquire(k2) == d2
    assert router.acquire(k3_t2) == d3
    assert router._session_hits == 3 and router._session_misses == 3


def _load_toy_proxy(name: str):
    import importlib.util
    from pathlib import Path

    proxy_path = (
        Path(__file__).resolve().parents[2] / "examples" / "disagg" / "toy_proxy_server.py"
    )
    spec = importlib.util.spec_from_file_location(name, proxy_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_toy_proxy_direct_decode_conditional_disagg():
    mod = _load_toy_proxy("toy_proxy_server_direct_test")
    router = mod._DecodeRouter(num_decodes=3, policy="sticky_session", log_interval_s=0)

    # Default OFF: never routes direct.
    off = mod._DirectDecodeTracker(0, 0)
    assert not off.enabled
    sys_msg = {"role": "system", "content": "You are a coding agent." * 50}
    user1 = {"role": "user", "content": "Fix the bug in foo.py"}
    t1 = {"model": "ergo", "tools": [{"name": "bash"}], "messages": [sys_msg, user1]}
    key = mod._extract_decode_session_key({"x-session-id": "s1"}, t1)
    off.record(key, t1, 0)
    assert off.match(key, t1, 0) is None

    tr = mod._DirectDecodeTracker(max_delta_chars=4096, max_delta_tokens=1024)
    # Turn 1 (cold): no entry -> P->D; then pinned to d and recorded.
    assert tr.match(key, t1, router.peek(key)) is None
    d = router.acquire(key)
    tr.record(key, t1, d)

    # Turn 2: previous messages + the assistant reply D generated + a short
    # tool result -> straight to d (assistant reply not counted).
    asst = {"role": "assistant", "content": "x" * 20000}
    tool_small = {"role": "tool", "content": "ok: 3 tests passed"}
    t2 = dict(t1, messages=[sys_msg, user1, asst, tool_small])
    assert tr.match(key, t2, router.peek(key)) == d
    tr.record(key, t2, router.acquire(key))

    # Turn 3: huge tool output -> over threshold -> P->D (P computes the delta,
    # D's prefix-aware load merges it on top of its local cache).
    tool_big = {"role": "tool", "content": "y" * 10000}
    t3 = dict(t2, messages=t2["messages"] + [asst, tool_big])
    assert tr.match(key, t3, router.peek(key)) is None
    assert tr.over_threshold == 1
    tr.record(key, t3, router.acquire(key))

    # Edited history (context compaction) -> prefix mismatch -> P->D.
    compacted = dict(t3, messages=[sys_msg, {"role": "user", "content": "summary"}, tool_small])
    assert tr.match(key, compacted, router.peek(key)) is None
    # Changed tool schema -> prefix mismatch even with identical messages.
    t4 = dict(t3, messages=t3["messages"] + [asst, tool_small])
    assert tr.match(key, dict(t4, tools=[{"name": "python"}]), router.peek(key)) is None
    assert tr.prefix_misses == 2
    # Identical retry (no extension) is not a continuation.
    assert tr.match(key, t3, router.peek(key)) is None
    # Session re-pinned to another replica -> never direct.
    assert tr.match(key, t4, (d + 1) % 3) is None
    # Proper continuation still goes direct.
    assert tr.match(key, t4, router.peek(key)) == d
    # Unknown session / no sticky pin -> P->D.
    assert tr.match("hdr:other", t4, router.peek("hdr:other")) is None
    assert tr.match(None, t4, None) is None

    # Token-id prompts use the token threshold.
    p1 = {"model": "ergo", "prompt": list(range(5000))}
    tr.record("tok:s", p1, 1)
    assert tr.match("tok:s", dict(p1, prompt=list(range(5800))), 1) == 1
    assert tr.match("tok:s", dict(p1, prompt=list(range(6100))), 1) is None
    bad = dict(p1, prompt=[7] + list(range(1, 5800)))
    assert tr.match("tok:s", bad, 1) is None


def test_toy_proxy_direct_decode_alignment_gate():
    """#1839 silicon: after a P->D turn of prompt_tokens pt, D's 1024-aligned
    prefix hit exists only when (pt - 1) % 1024 <= 510 (SWA-512 window page
    transferred). Measured: pt 93,613 / 94,262 -> 99.4% / 99.8% cached;
    93,944 / 94,126 -> 0 cached."""
    mod = _load_toy_proxy("toy_proxy_server_align_test")
    tr = mod._DirectDecodeTracker(16384, 0, 0.8, align_tokens=1024, swa_tokens=512)
    assert tr.pd_turn_aligned(93613) and tr.pd_turn_aligned(94262)
    assert not tr.pd_turn_aligned(93944) and not tr.pd_turn_aligned(94126)
    assert tr.pd_turn_aligned(1024 * 91 + 511)  # e % 1024 == 510
    assert not tr.pd_turn_aligned(1024 * 91 + 512)  # e % 1024 == 511
    assert mod._DirectDecodeTracker(1, 0, align_tokens=0).pd_turn_aligned(93944)

    sys_msg = {"role": "system", "content": "agent"}
    t1 = {"model": "ergo", "messages": [sys_msg, {"role": "user", "content": "q"}]}
    asst = {"role": "assistant", "content": "a"}
    t2 = dict(t1, messages=t1["messages"] + [asst, {"role": "tool", "content": "s"}])
    t3 = dict(t2, messages=t2["messages"] + [asst, {"role": "tool", "content": "s"}])

    for pt, want in ((93613, 0), (93944, None)):
        key = f"hdr:{pt}"
        tr.record(key, t1, 0)
        # Before any usage feedback, the alignment is unknown -> P->D.
        assert tr.match(key, t2, 0) is None
        tr.observe_usage(key, False, pt, pt - 1000)  # the P->D turn's usage
        assert tr.match(key, t2, 0) == want
    assert tr.misaligned == 3

    # A good direct turn chains: D computed its own tail.
    key = "hdr:93613"
    tr.record(key, t2, 0)
    tr.observe_usage(key, True, 93700, 93184)
    assert tr.match(key, t3, 0) == 0
    # A low-hit direct turn turns it off until an aligned P->D turn.
    tr.observe_usage(key, True, 93800, 0)
    assert tr.match(key, t3, 0) is None and tr.low_hit == 1
    tr.observe_usage(key, False, 94262, 94208)
    assert tr.match(key, t3, 0) == 0


def test_toy_proxy_direct_decode_kv_residency_gate():
    """#1871: D (4.67M KV) LRU-evicted idle sessions once >25 concurrent
    100-150K sessions were live; direct turns to evicted sessions re-prefilled
    100K+ on D. The proxy's LRU model of D's KV keeps those on P->D."""
    mod = _load_toy_proxy("toy_proxy_server_resident_test")
    tr = mod._DirectDecodeTracker(
        8192, 0, 0.8, align_tokens=512, swa_tokens=512, d_kv_budget_tokens=300_000
    )
    sys_msg = {"role": "system", "content": "agent"}
    asst = {"role": "assistant", "content": "a"}

    def turns(tag):
        t1 = {"model": "ergo", "messages": [sys_msg, {"role": "user", "content": tag}]}
        t2 = dict(t1, messages=t1["messages"] + [asst, {"role": "tool", "content": "s"}])
        return t1, t2

    s = {k: turns(k) for k in ("A", "B", "C")}
    for k in ("A", "B", "C"):  # each P->D turn ~100K on D0, aligned
        tr.record(f"hdr:{k}", s[k][0], 0)
        tr.observe_usage(f"hdr:{k}", False, 100_001, 99_000, decode_idx=0, completion_tokens=999)
    # LRU (newest last): A, B, C at 101K each = 303K > 300K budget -> A evicted.
    assert tr.match("hdr:C", s["C"][1], 0) == 0
    assert tr.match("hdr:B", s["B"][1], 0) == 0
    assert tr.match("hdr:A", s["A"][1], 0) is None and tr.evicted == 1
    # Unknown on that replica (no usage seen) -> not resident.
    assert not tr.resident("hdr:A", 1)
    # A P->D turn for A refreshes it (D received A's KV again): now B is oldest.
    tr.record("hdr:A", s["A"][0], 0)
    tr.observe_usage("hdr:A", False, 100_001, 99_000, decode_idx=0, completion_tokens=999)
    assert tr.match("hdr:A", s["A"][1], 0) == 0
    assert tr.match("hdr:B", s["B"][1], 0) is None
    # Budget 0 disables the check.
    assert mod._DirectDecodeTracker(1, 0).resident("x", 0)


def test_toy_proxy_max_inflight_per_decode_gates_before_prefill():
    """--max-inflight-per-decode 1: a 2nd request for the same decode replica
    waits for the 1st stream to end before its prefill hop (no Stage-3 KV
    pinned while queued); slots and inflight counts are released."""
    import asyncio
    import itertools

    mod = _load_toy_proxy("toy_proxy_server_slots_test")
    events: list[str] = []

    async def scenario():
        gate = asyncio.Event()

        class _Resp:
            status_code = 200

            def __init__(self, body=None):
                self._body = body or {}

            def json(self):
                return self._body

            def raise_for_status(self):
                return None

            async def aread(self):
                return b""

            async def aiter_bytes(self):
                yield b"data: {}\n\n"
                await gate.wait()

        class _Stream:
            async def __aenter__(self):
                return _Resp()

            async def __aexit__(self, *exc):
                return False

        class _P:
            async def post(self, endpoint, json=None, headers=None):
                events.append(f"P:{json['messages'][-1]['content']}")
                return _Resp({"kv_transfer_params": {"uuid": 1, "req_id": "p"}})

        class _D:
            def stream(self, method, endpoint, json=None, headers=None):
                events.append(f"D:{json['messages'][-1]['content']}")
                return _Stream()

        state = SimpleNamespace(
            prefill_clients=[{"client": _P(), "host": "p", "port": 1, "id": 0}],
            decode_clients=[{"client": _D(), "host": "d", "port": 2, "id": 0}],
            prefill_iterator=itertools.cycle([0]),
            decode_router=mod._DecodeRouter(1, "sticky_session", 0),
            direct_tracker=mod._DirectDecodeTracker(0, 0),
            decode_slots=[asyncio.Semaphore(1)],
        )
        app = SimpleNamespace(state=state)

        class _Req:
            def __init__(self, sid, content):
                self.app = app
                self.headers = {"x-session-id": sid}
                self._body = {"model": "ergo", "stream": True,
                              "messages": [{"role": "user", "content": content}]}

            async def json(self):
                return dict(self._body)

        async def run(sid, content):
            resp = await mod._handle_completions("/v1/chat/completions", _Req(sid, content))
            async for _ in resp.body_iterator:
                pass

        t1 = asyncio.create_task(run("s1", "one"))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(run("s2", "two"))
        await asyncio.sleep(0.05)
        assert events == ["P:one", "D:one"]  # "two" queued before its prefill
        assert state.decode_router.inflight == [2]
        gate.set()
        await asyncio.gather(t1, t2)
        assert events == ["P:one", "D:one", "P:two", "D:two"]
        assert state.decode_router.inflight == [0]
        assert state.decode_slots[0]._value == 1

    asyncio.run(scenario())


def test_toy_proxy_direct_decode_request_flow():
    """End-to-end through _handle_completions with fake P/D clients: cold turn
    goes P->D with kv_transfer_params, a short continuation goes straight to
    the pinned D without them, a big delta goes back through P."""
    import asyncio
    import copy

    mod = _load_toy_proxy("toy_proxy_server_direct_flow_test")
    calls: list[tuple[str, str, dict]] = []
    cached_next: list[int] = []

    class _Resp:
        def __init__(self, body):
            self._body = body
            self.status_code = 200

        def json(self):
            return self._body

        def raise_for_status(self):
            return None

        async def aread(self):
            return b""

        async def aiter_bytes(self):
            yield b'data: {"ok": true}\n\n'
            cached = cached_next.pop(0) if cached_next else 990
            yield (
                b'data: {"choices":[],"usage":{"prompt_tokens":1000,'
                b'"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":'
                + str(cached).encode()
                + b"}}}\n\ndata: [DONE]\n\n"
            )

    class _Stream:
        def __init__(self, resp):
            self._resp = resp

        async def __aenter__(self):
            return self._resp

        async def __aexit__(self, *exc):
            return False

    class _Client:
        def __init__(self, name):
            self.name = name

        async def post(self, endpoint, json=None, headers=None):
            calls.append((self.name, endpoint, copy.deepcopy(json)))
            return _Resp({"kv_transfer_params": {"uuid": 42, "req_id": "p"}})

        def stream(self, method, endpoint, json=None, headers=None):
            calls.append((self.name, endpoint, copy.deepcopy(json)))
            return _Stream(_Resp({}))

    state = SimpleNamespace(
        prefill_clients=[{"client": _Client("P"), "host": "p", "port": 1, "id": 0}],
        decode_clients=[
            {"client": _Client(f"D{i}"), "host": "d", "port": 2, "id": i}
            for i in range(3)
        ],
        prefill_iterator=__import__("itertools").cycle([0]),
        decode_router=mod._DecodeRouter(3, "sticky_session", 0),
        direct_tracker=mod._DirectDecodeTracker(4096, 0),
    )
    app = SimpleNamespace(state=state)

    class _Req:
        def __init__(self, body):
            self._body = body
            self.app = app
            self.headers = {"x-session-id": "sess"}

        async def json(self):
            return copy.deepcopy(self._body)

    async def run(body):
        resp = await mod._handle_completions("/v1/chat/completions", _Req(body))
        async for _ in resp.body_iterator:
            pass

    sys_msg = {"role": "system", "content": "agent"}
    t1 = {"model": "ergo", "stream": True, "messages": [sys_msg, {"role": "user", "content": "hi"}]}
    asst = {"role": "assistant", "content": "z" * 3000}
    t2 = dict(t1, messages=t1["messages"] + [asst, {"role": "tool", "content": "small"}])
    t3 = dict(t2, messages=t2["messages"] + [asst, {"role": "tool", "content": "B" * 9000}])

    asyncio.run(run(t1))
    asyncio.run(run(t2))
    asyncio.run(run(t3))
    names = [c[0] for c in calls]
    d = names[1]
    assert names == ["P", d, d, "P", d]
    assert calls[0][2]["max_tokens"] == 1
    assert calls[1][2]["kv_transfer_params"]["uuid"] == 42
    assert "kv_transfer_params" not in calls[2][2]  # direct: no KV handle
    assert calls[2][2]["messages"] == t2["messages"]
    assert calls[4][2]["kv_transfer_params"]["uuid"] == 42
    tr = state.direct_tracker
    assert (tr.direct_hits, tr.pd_routes, tr.over_threshold) == (1, 2, 1)
    assert tr.low_hit == 0 and tr.direct_cached_tokens == 990

    # A direct turn that misses D's prefix cache (usage cached 10%) sends the
    # session back through P for its next short continuation.
    t4 = dict(t3, messages=t3["messages"] + [asst, {"role": "tool", "content": "s"}])
    t5 = dict(t4, messages=t4["messages"] + [asst, {"role": "tool", "content": "s"}])
    cached_next.append(100)  # t4's direct turn reports a 10% D-side hit
    asyncio.run(run(t4))
    asyncio.run(run(t5))
    names = [c[0] for c in calls]
    assert names[5:] == [d, "P", d]
    assert tr.low_hit == 1 and tr.direct_hits == 2
    assert state.decode_router.inflight == [0, 0, 0]
    assert "direct_low_hit=1" in tr.stats()


def test_sol_multi_group_trim_window_pages_recycled_register_ahead_and_turn2_edges(
    monkeypatch,
):
    """Regression for live 64K NIAH T1 (num_tokens=93660, REGISTER_AHEAD=1) & Turn-2 warm edges."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        LoadMeta,
        SendMeta,
        TPUConnectorMetadata,
    )

    # 1. Exact reproduction of 64K NIAH T1: 93660 tokens -> 183 blocks, skipped=181.
    # REGISTER_AHEAD append-only block table keeps historical/recycled IDs [1,2,...,355]
    # in ids[:181], while live tail ids[181:] = [354, 353] are distinct non-null blocks.
    raw_swa = [(i % 17) + 1 for i in range(181)] + [354, 353]
    # DSv4 default (require_null_dropped=True) still fails closed.
    with pytest.raises(ValueError, match="dropped pages that are not the null block"):
        tc._stage3_trim_window_pages(
            raw_swa,
            num_tokens=93660,
            page_tokens=512,
            window_tokens=512,
            group_label="g0",
        )
    # SOL multi-group (require_null_dropped=False) keeps exact live tail [354, 353].
    kept = tc._stage3_trim_window_pages(
        raw_swa,
        num_tokens=93660,
        page_tokens=512,
        window_tokens=512,
        group_label="g0",
        require_null_dropped=False,
    )
    assert kept == [354, 353]

    # Null block inside the live window MUST still fail closed even with require_null_dropped=False!
    with pytest.raises(ValueError, match="contains a null block inside the live window"):
        tc._stage3_trim_window_pages(
            raw_swa[:-1] + [0],
            num_tokens=93660,
            page_tokens=512,
            window_tokens=512,
            group_label="g0",
            require_null_dropped=False,
        )

    # 2. Boundary checks for window=512 and window=32768 around exact multiples of 512.
    # Block 182 covers tokens 93184..93695:
    # - 93694 -> (93694-512+1)//512 = 181 (2 live blocks: 181, 182)
    # - 93695 -> (93695-512+1)//512 = 182 (1 live block: 182)
    # - 93696 -> (93696-512+1)//512 = 182 (1 live block: 182)
    # - 93697 -> (93697-512+1)//512 = 182 (2 live blocks: 182, 183)
    for ntok, win, exp_skip, exp_kept in [
        (93660, 512, 181, 2),
        (93694, 512, 181, 2),
        (93695, 512, 182, 1),
        (93696, 512, 182, 1),
        (93697, 512, 182, 2),
        (93660, 32768, 118, 65),
        (93695, 32768, 119, 64),
        (93696, 32768, 119, 64),
        (93697, 32768, 119, 65),
    ]:
        nblk = (ntok + 511) // 512
        ids = [7] * exp_skip + list(range(1000, 1000 + (nblk - exp_skip)))
        assert tc._stage3_skipped_window_pages(
            num_tokens=ntok, page_tokens=512, window_tokens=win
        ) == exp_skip
        out = tc._stage3_trim_window_pages(
            ids,
            num_tokens=ntok,
            page_tokens=512,
            window_tokens=win,
            group_label="g_edge",
            require_null_dropped=False,
        )
        assert len(out) == exp_kept and out == ids[exp_skip:]

    # 3. End-to-end P (REGISTER_AHEAD recycled prefix) -> D (Turn-2 warm cached edge block
    # sitting inside ids[:skipped] prior to eviction): num_tokens=94199, skip_tokens=93184.
    num_tokens = 94199  # 184 blocks of 512; 92 blocks of 1024 (DCP=2)
    skip_tokens = 93184  # 182 * 512 = 91 * 1024
    p_tables = _make_hma_block_tables(num_tokens, dcp_size=1)
    # Simulate REGISTER_AHEAD append-only recycled non-zero prefix IDs on all windowed groups.
    for g_idx in (0, 1, 2, 3, 4, 5, 8):
        win = 512 if g_idx < 6 else 32768
        sk = tc._stage3_skipped_window_pages(
            num_tokens=num_tokens, page_tokens=512, window_tokens=win
        )
        p_tables[g_idx][:sk] = [(i % 13) + 1 for i in range(sk)]

    p_worker, _ = _admit_hma_worker(
        monkeypatch, is_producer=True, tp_rank=0, tp_size=16, dst_shards=16, dst_dcp_size=2
    )
    p_worker._raiden_work_unit = "unit-0"
    facade = MagicMock()
    monkeypatch.setattr(p_worker, "_require_stage3_controller", lambda: (facade, "addr"))
    send_meta = TPUConnectorMetadata()
    send_meta.reqs_to_send["req-t2"] = SendMeta(
        uuid=77,
        local_block_ids=list(p_tables[0]),
        num_tokens=num_tokens,
        expiration_time=9999999999.0,
        group_block_ids=[list(t) for t in p_tables],
    )
    p_worker._register_stage3_request_blocks(send_meta)
    p_regs = {r.tag: r for r in facade.register_request_blocks.call_args.kwargs["pool_spans"]}
    # SWA skipped=182 -> 2 live blocks; DSpark skipped=119 -> 65 live blocks; Full -> 184 blocks.
    assert len(p_regs["fa.g0"].block_ids) == 2
    assert len(p_regs["fa.g8"].block_ids) == 65
    assert len(p_regs["fa.g6"].block_ids) == 184

    # On D (DCP=2), simulate Turn-2 warm hit where Turn-1 cached edge blocks (idx 181 for SWA,
    # idx 118 for DSpark) are STILL non-zero inside ids[:skipped].
    d_tables = _make_hma_block_tables(num_tokens, dcp_size=2)
    for g_idx in range(6):
        d_tables[g_idx][181] = 8800 + g_idx  # non-null cached edge block in dropped prefix
    d_tables[8][118] = 8899  # non-null cached edge block in dropped prefix

    d_worker, _ = _admit_hma_worker(
        monkeypatch, is_producer=False, tp_rank=0, tp_size=16, dcp_size=2, dst_shards=16, dst_dcp_size=2
    )
    geo = sol.sol_fa_geometry_from_manifest(d_worker._raiden_manifest)
    load_meta = LoadMeta(
        uuid=77,
        source_req_id="req-t2",
        local_block_ids=list(d_tables[0]),
        num_tokens=num_tokens,
        src_controller_address="10.0.0.1:27000",
        src_job_name="prefill",
        src_engine_id="ergo-p",
        src_data_replica_idx=0,
        src_parallelism=16,
        group_block_ids=[list(t) for t in d_tables],
        skip_tokens=skip_tokens,
    )
    _, dst_blocks, dst_counts, clip_kwargs, _, _ = d_worker._stage3_load_wire_args(
        load_meta, list(d_tables[0]), num_tokens
    )
    # SWA: dropped=182, prefix=182 -> 2 blocks [182,183], skip=0
    # Full (DCP=2): dropped=0, prefix=91 -> 1 block [91], skip=91*512
    # DSpark: dropped=119, prefix=182 -> skip_live=63 -> 2 blocks [182,183], skip=63*512
    assert dst_counts == [2, 2, 2, 2, 2, 2, 1, 1, 2]
    assert dst_blocks[-2:] == d_tables[8][182:]
    assert clip_kwargs["dst_skip_bytes"] == [0] * 6 + [
        sol.sol_fa_skip_bytes(91 * 512, geometry=geo, dst_shards=1),
        sol.sol_fa_skip_bytes(91 * 512, geometry=geo, dst_shards=1),
        sol.sol_fa_skip_bytes(63 * 512, geometry=geo, dst_shards=1),
    ]


def test_sol_multi_group_register_ahead_adopts_uuid_despite_evicted_swa_prefix(
    monkeypatch,
):
    """Regression for #1812: REGISTER_AHEAD=1 append-only SWA tables retain non-zero
    evicted prefix block IDs whereas request_finished receives zeroed null IDs there.
    Multi-group dedup must compare live (window-trimmed) pages across all groups so
    request_finished adopts the register-ahead UUID instead of double-registering."""
    from vllm.v1.request import RequestStatus

    _setup_sol_env(monkeypatch, dst_shards=16)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_SOL_MULTI_GROUP", True, raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_JOB_NAME", "prefill", raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_ENGINE_ID", "ergo-p", raising=False)
    monkeypatch.setattr(tpu_envs, "TPU_RAIDEN_TRANSFER_PARALLELISM", 16, raising=False)
    monkeypatch.setattr(
        tpu_envs, "TPU_RAIDEN_CONTROLLER_ADDRESS", "10.0.0.1:27000", raising=False
    )

    _, runner = _ergo_kvg8_hma_runner(dcp_size=1)
    groups = tc._stage3_transfer_groups(
        runner.kv_cache_config.kv_cache_groups,
        multi_group=True,
        allow_multi_group=True,
    )
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=True,
            kv_connector_extra_config={"dst_dcp_size": 2},
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=16,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            data_parallel_rank=0,
            cp_kv_cache_interleave_size=1,
        ),
        cache_config=SimpleNamespace(block_size=512),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="ergo")),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        additional_config={},
    )
    sched = tc.TPURaidenConnectorScheduler(cfg)
    sched._stage3_transfer_groups = groups
    sched._stage3_fa_group_index = groups[0].cache_group_index

    # Exact #1812 shape: num_tokens=271102 -> 530 blocks (SWA skipped=528, 2 live pages).
    num_tokens = 271102
    req = SimpleNamespace(
        request_id="req-271k",
        num_prompt_tokens=num_tokens + 1,
        num_computed_tokens=num_tokens + 1,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={},
    )
    # 1. REGISTER_AHEAD=1: append-only tables have non-zero historical IDs in [:skipped].
    ahead_tables = _make_hma_block_tables(num_tokens, dcp_size=1)
    for g_idx in (0, 1, 2, 3, 4, 5, 8):
        win = 512 if g_idx < 6 else 32768
        sk = tc._stage3_skipped_window_pages(
            num_tokens=num_tokens, page_tokens=512, window_tokens=win
        )
        ahead_tables[g_idx][:sk] = [(i % 19) + 1 for i in range(sk)]

    delay1, params1 = sched._stage3_publish_send(
        req,
        ahead_tables[0],
        None,
        num_tokens,
        computed_tokens=num_tokens + 1,
        group_block_ids=[list(t) for t in ahead_tables],
        ahead=True,
    )
    assert delay1 is True
    uuid1 = params1["uuid"]
    sched._stage3_early_sends[req.request_id] = uuid1
    sched.reqs_to_send.clear()

    # 2. request_finished(): kv_cache_manager zeroed dead SWA/DSpark prefix IDs to 0,
    # while ALL live window blocks across all 9 groups are identical.
    finish_tables = [list(t) for t in ahead_tables]
    for g_idx in (0, 1, 2, 3, 4, 5, 8):
        win = 512 if g_idx < 6 else 32768
        sk = tc._stage3_skipped_window_pages(
            num_tokens=num_tokens, page_tokens=512, window_tokens=win
        )
        finish_tables[g_idx][:sk] = [0] * sk

    delay2, params2 = sched.request_finished(
        req, finish_tables[0], None, group_block_ids=finish_tables
    )
    assert delay2 is True
    assert params2["uuid"] == uuid1  # Adopted! Zero duplicate registration!
    assert req.request_id not in sched.reqs_to_send
    assert req.request_id not in sched.reqs_to_release

    # 3. Safety check: if a live Full-NoPE page actually changed, MUST mint a fresh UUID
    # and release the stale register-ahead UUID!
    req2 = SimpleNamespace(
        request_id="req-271k-changed",
        num_prompt_tokens=num_tokens + 1,
        num_computed_tokens=num_tokens + 1,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={},
    )
    _, p_early = sched._stage3_publish_send(
        req2,
        ahead_tables[0],
        None,
        num_tokens,
        computed_tokens=num_tokens + 1,
        group_block_ids=[list(t) for t in ahead_tables],
        ahead=True,
    )
    sched._stage3_early_sends[req2.request_id] = p_early["uuid"]
    sched.reqs_to_send.clear()
    mutated_tables = [list(t) for t in finish_tables]
    mutated_tables[6][-1] = 999999  # live Full-NoPE page changed
    _, p_fin = sched.request_finished(
        req2, mutated_tables[0], None, group_block_ids=mutated_tables
    )
    assert p_fin["uuid"] != p_early["uuid"]
    assert sched.reqs_to_release[req2.request_id] == p_early["uuid"]
