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
"""Tests and TPU microbenchmark for Stage A P-GMM-RS (``ergo_gmm_fused_rs``)
and ``ERGO_SP_HIERRS_FP8``.

Covers:
1. CPU pure-JAX multi-rank routing & math parity (EP=8 & EP=16, identity &
   Gray-code ``order``, heavy expert skew, empty ranks, NaN-poisoned padded
   slots, BF16 exactness, FP8 wire error metrics).
2. CPU ``fused_moe_func_sorted`` parity vs ``fused_moe_func`` + strict
   non-Union return signature check for ``pallas.jax_op``.
3. CPU ``TPU7x`` Mosaic lowering for BF16 & FP8 direct-write kernels (EP=8 &
   EP=16, T=4096, H=8192) and ``hierrs_tc`` FP8 stream kernels.
4. Real TPU multi-core parity + 63-layer T=4096 timing benchmark (run via
   ``pytest -m tpu_test`` or ``python tests/models/test_ergo_gmm_fused_rs.py --bench``).
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import sys
import time
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    Mesh,
    NamedSharding,
    PartitionSpec as P,
    use_abstract_mesh,
)

# Allow pure-JAX CPU tests to run in environments without PyTorch/vLLM installed
# (e.g. cloudtop CPU JAX venv) by loading the pure-JAX kernel module directly.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _ensure_lightweight_pkg_stubs() -> None:
    """Install minimal namespace stubs only when torch/vllm are unavailable."""
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass
    for pkg_name, pkg_path in [
        ("vllm_torchtpu", _SRC_ROOT / "vllm_torchtpu"),
        ("vllm_torchtpu.kernels", _SRC_ROOT / "vllm_torchtpu" / "kernels"),
        ("vllm_torchtpu.kernels.megablox", _SRC_ROOT / "vllm_torchtpu" / "kernels" / "megablox"),
        ("vllm_torchtpu.kernels.collectives", _SRC_ROOT / "vllm_torchtpu" / "kernels" / "collectives"),
        (
            "vllm_torchtpu.kernels.collectives.hierrs_tc",
            _SRC_ROOT / "vllm_torchtpu" / "kernels" / "collectives" / "hierrs_tc",
        ),
        ("vllm_torchtpu.layers", _SRC_ROOT / "vllm_torchtpu" / "layers"),
        ("vllm_torchtpu.layers.core", _SRC_ROOT / "vllm_torchtpu" / "layers" / "core"),
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod
    if "vllm_torchtpu.logger" not in sys.modules:
        import logging

        logger_mod = types.ModuleType("vllm_torchtpu.logger")
        logger_mod.init_logger = lambda name: logging.getLogger(name)
        sys.modules["vllm_torchtpu.logger"] = logger_mod


_ensure_lightweight_pkg_stubs()

from vllm_torchtpu.kernels.megablox.ergo_gmm_fused_rs import (  # noqa: E402
    compute_direct_write_metadata,
    direct_write_combine_bf16_local,
    direct_write_combine_fp8_local,
    ergo_ep_direct_write_combine_local,
    ergo_ep_direct_write_combine_ref,
    invert_rank_order,
    supports_direct_write_combine,
)

# Typical DCP=2 Gray-code rank order observed on 16c 2x2x2 TPU v7x slices.
_GRAY_ORDER_16 = (0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8)
_PERM_ORDER_8 = (0, 2, 1, 3, 7, 5, 6, 4)


def _error_metrics(ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    r = ref.astype(np.float64).reshape(-1)
    g = got.astype(np.float64).reshape(-1)
    denom = np.linalg.norm(r) * np.linalg.norm(g)
    cos = float(np.dot(r, g) / denom) if denom > 0 else 1.0
    rel_l2 = float(np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-12))
    max_abs = float(np.max(np.abs(g - r)))
    return cos, rel_l2, max_abs


def _make_synthetic_ep_routed_data(
    *,
    num_tokens: int,
    top_k: int,
    hidden: int,
    ep_size: int,
    order: tuple[int, ...],
    num_experts: int = 256,
    pad_tail_tokens: int = 13,
    skew_hot_fraction: float = 0.35,
    empty_rank: int | None = None,
    seed: int = 42,
):
    """Build realistic skewed + padded Ergo expert outputs distributed across EP ranks."""
    rng = np.random.default_rng(seed)
    chunk_size = num_tokens // ep_size
    m_pad = num_tokens * top_k
    experts_per_rank = num_experts // ep_size

    # Skewed routing: hot experts on logical rank 0, optional empty rank.
    probs = np.ones(num_experts, dtype=np.float64)
    probs[:experts_per_rank] *= 1.0 + skew_hot_fraction * ep_size
    if empty_rank is not None:
        lo = empty_rank * experts_per_rank
        probs[lo : lo + experts_per_rank] = 0.0
    probs /= probs.sum()

    topk_ids = np.zeros((num_tokens, top_k), dtype=np.int32)
    for t in range(num_tokens):
        topk_ids[t] = rng.choice(num_experts, size=top_k, replace=False, p=probs)

    # Sigmoid-normalized top-k weights, zeroed on padded tail tokens.
    raw_w = rng.uniform(0.05, 1.0, size=(num_tokens, top_k)).astype(np.float32)
    topk_weights = raw_w / raw_w.sum(axis=-1, keepdims=True)
    if pad_tail_tokens > 0:
        topk_weights[num_tokens - pad_tail_tokens :] = 0.0

    # Post-RMSNorm expert row outputs (realistic BF16 with mild heavy tails).
    row_vals = (
        rng.standard_normal((num_tokens, top_k, hidden)).astype(np.float32) * 0.9
    )
    # Add occasional larger activation spikes to stress FP8 dynamic range.
    spike_mask = rng.random((num_tokens, top_k, 1)) < 0.05
    row_vals = np.where(spike_mask, row_vals * 6.0, row_vals)
    row_vals_bf16 = jnp.asarray(row_vals, dtype=jnp.bfloat16)

    # Exact FP32-sum reference in logical token order [T, H] bf16 (same JAX sum).
    topk_w_j = jnp.asarray(topk_weights, dtype=jnp.float32)
    valid_global = (topk_w_j != 0)[:, :, None]
    ref_full_f32 = jnp.sum(
        jnp.where(valid_global, row_vals_bf16.astype(jnp.float32), jnp.float32(0.0))
        * topk_w_j[:, :, None],
        axis=1,
    )
    ref_full_bf16 = ref_full_f32.astype(jnp.bfloat16)

    # Simulated legacy path: local BF16 ragged_gather_reduce per rank + BF16 sum across ranks.
    legacy_partials = np.zeros((ep_size, num_tokens, hidden), dtype=np.float32)

    # Build per-mesh-rank sorted inputs (sorted by local expert id, matching gmm_v2).
    sorted_rows_all = np.zeros((ep_size, m_pad, hidden), dtype=np.float32)
    route_ids_all = np.zeros((ep_size, m_pad), dtype=np.int32)
    local_counts_all = np.zeros((ep_size,), dtype=np.int32)
    weights_sp_all = np.zeros((ep_size, chunk_size, top_k), dtype=np.float32)
    ref_sp_all = np.zeros((ep_size, chunk_size, hidden), dtype=np.float32)

    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    row_vals_np = np.asarray(row_vals_bf16, dtype=np.float32).reshape(m_pad, hidden)

    for mesh_pos, logical_rank in enumerate(order):
        e_start = logical_rank * experts_per_rank
        e_end = e_start + experts_per_rank
        owned = (flat_ids >= e_start) & (flat_ids < e_end) & (flat_w != 0)
        valid_flat = np.nonzero(owned)[0].astype(np.int32)
        # Stable sort by local expert id (mirrors _counting_sort_positions).
        local_e = flat_ids[valid_flat] - e_start
        perm = np.argsort(local_e, kind="stable")
        valid_sorted = valid_flat[perm]
        cnt = len(valid_sorted)
        local_counts_all[mesh_pos] = cnt
        if cnt > 0:
            route_ids_all[mesh_pos, :cnt] = valid_sorted
            sorted_rows_all[mesh_pos, :cnt] = row_vals_np[valid_sorted]
            # Legacy local combine (f32 -> bf16) before RS.
            tok_idx = valid_sorted // top_k
            w_sel = flat_w[valid_sorted][:, None]
            np.add.at(
                legacy_partials[mesh_pos],
                tok_idx,
                row_vals_np[valid_sorted] * w_sel,
            )
            legacy_partials[mesh_pos] = np.asarray(
                jnp.asarray(legacy_partials[mesh_pos], dtype=jnp.bfloat16),
                dtype=np.float32,
            )

        t_lo = logical_rank * chunk_size
        t_hi = t_lo + chunk_size
        weights_sp_all[mesh_pos] = topk_weights[t_lo:t_hi]
        ref_sp_all[mesh_pos] = np.asarray(ref_full_bf16[t_lo:t_hi], dtype=np.float32)

    # Legacy BF16 reduce-scatter (sequential rank sum rounded in bf16).
    legacy_sum = jnp.zeros((num_tokens, hidden), dtype=jnp.bfloat16)
    for m in range(ep_size):
        legacy_sum = (legacy_sum + jnp.asarray(legacy_partials[m], dtype=jnp.bfloat16)).astype(
            jnp.bfloat16
        )
    legacy_sp_all = np.stack(
        [
            np.asarray(
                legacy_sum[r * chunk_size : (r + 1) * chunk_size], dtype=np.float32
            )
            for r in order
        ],
        axis=0,
    )

    return (
        jnp.asarray(sorted_rows_all, dtype=jnp.bfloat16),
        jnp.asarray(route_ids_all, dtype=jnp.int32),
        jnp.asarray(local_counts_all, dtype=jnp.int32),
        jnp.asarray(weights_sp_all, dtype=jnp.float32),
        ref_sp_all,
        legacy_sp_all,
    )


@pytest.mark.parametrize(
    "ep_size,order,empty_rank",
    [
        (8, tuple(range(8)), None),
        (8, _PERM_ORDER_8, 3),
        (16, tuple(range(16)), None),
        (16, _GRAY_ORDER_16, 11),
    ],
)
def test_cpu_direct_write_ref_bf16_and_fp8_parity(
    ep_size: int, order: tuple[int, ...], empty_rank: int | None
) -> None:
    """Pure-JAX multi-rank parity for BF16 (exact) and FP8 (lossy) wire modes."""
    num_tokens = ep_size * 16
    top_k = 8
    hidden = 256
    (
        sorted_rows_all,
        route_ids_all,
        local_counts_all,
        weights_sp_all,
        ref_sp_all,
        legacy_sp_all,
    ) = _make_synthetic_ep_routed_data(
        num_tokens=num_tokens,
        top_k=top_k,
        hidden=hidden,
        ep_size=ep_size,
        order=order,
        pad_tail_tokens=7,
        empty_rank=empty_rank,
    )

    out_bf16, recv_counts = ergo_ep_direct_write_combine_ref(
        sorted_rows_all,
        route_ids_all,
        local_counts_all,
        weights_sp_all,
        order=order,
        fp8_wire=False,
        poison_unwritten_nan=True,
    )
    out_bf16_np = np.asarray(out_bf16, dtype=np.float32)
    assert np.all(np.isfinite(out_bf16_np)), "NaN leaked from unwritten padded slots!"

    # Bit-exact vs FP32 top-8 weighted sum reference.
    cos_exact, rel_exact, max_exact = _error_metrics(ref_sp_all, out_bf16_np)
    assert max_exact == 0.0, f"Expected bit-exact FP32-sum match, got max_abs={max_exact}"
    assert cos_exact >= 0.9999999

    # Also verify close match vs legacy BF16 ragged_gather_reduce + BF16 RS.
    cos_leg, rel_leg, max_leg = _error_metrics(legacy_sp_all, out_bf16_np)
    assert cos_leg >= 0.99999, f"Unexpected drift vs legacy BF16 RS: cos={cos_leg}"

    # Verify sum(recv_counts) + sum(local_self_counts) == sum(local_counts_all).
    inv_order = invert_rank_order(order)
    chunk_size = num_tokens // ep_size
    self_total = 0
    for m in range(ep_size):
        cnt = int(local_counts_all[m])
        rids = np.asarray(route_ids_all[m, :cnt])
        dst_mesh = np.asarray([inv_order[int(r // top_k) // chunk_size] for r in rids])
        self_total += int(np.sum(dst_mesh == m))
    assert int(jnp.sum(recv_counts)) + self_total == int(jnp.sum(local_counts_all))

    # FP8 wire mode: verify no NaN leakage and strong accuracy (log metrics).
    out_fp8, recv_fp8 = ergo_ep_direct_write_combine_ref(
        sorted_rows_all,
        route_ids_all,
        local_counts_all,
        weights_sp_all,
        order=order,
        fp8_wire=True,
        poison_unwritten_nan=True,
    )
    assert np.array_equal(np.asarray(recv_fp8), np.asarray(recv_counts))
    out_fp8_np = np.asarray(out_fp8, dtype=np.float32)
    assert np.all(np.isfinite(out_fp8_np)), "FP8 mode leaked NaN from padded slots!"
    cos_fp8, rel_fp8, max_fp8 = _error_metrics(ref_sp_all, out_fp8_np)
    assert cos_fp8 >= 0.995, f"FP8 cos_sim too low: {cos_fp8}"
    assert rel_fp8 <= 0.08, f"FP8 rel_l2 too high: {rel_fp8}"
    print(
        f"[CPU EP={ep_size} order={'id' if order == tuple(range(ep_size)) else 'perm'}] "
        f"BF16 vs legacy: cos={cos_leg:.6f} rel_l2={rel_leg:.5f} max_abs={max_leg:.4f} | "
        f"FP8 vs ref: cos={cos_fp8:.6f} rel_l2={rel_fp8:.5f} max_abs={max_fp8:.4f}"
    )


def test_cpu_compute_metadata_matches_reference() -> None:
    """Verify ``compute_direct_write_metadata`` packed_meta & total_recv math."""
    ep_size = 8
    order = _PERM_ORDER_8
    inv_order = invert_rank_order(order)
    num_tokens = 64
    chunk_size = num_tokens // ep_size
    top_k = 8
    hidden = 128

    (
        sorted_rows_all,
        route_ids_all,
        local_counts_all,
        weights_sp_all,
        _,
        _,
    ) = _make_synthetic_ep_routed_data(
        num_tokens=num_tokens,
        top_k=top_k,
        hidden=hidden,
        ep_size=ep_size,
        order=order,
        pad_tail_tokens=5,
        empty_rank=2,
    )
    _, expected_recv = ergo_ep_direct_write_combine_ref(
        sorted_rows_all,
        route_ids_all,
        local_counts_all,
        weights_sp_all,
        order=order,
    )

    # Simulate compute_direct_write_metadata across ranks via vmap + lax.psum.
    def _per_rank(rids, lcnt):
        return compute_direct_write_metadata(
            rids,
            lcnt[None],
            inv_order=inv_order,
            chunk_size=chunk_size,
            top_k=top_k,
            axis_name="d",
        )

    packed_all, lcnt_all, recv_all = jax.vmap(_per_rank, axis_name="d")(
        route_ids_all, local_counts_all
    )
    assert np.array_equal(np.asarray(lcnt_all[:, 0]), np.asarray(local_counts_all))
    assert np.array_equal(np.asarray(recv_all[:, 0]), np.asarray(expected_recv))
    for m in range(ep_size):
        cnt = int(local_counts_all[m])
        for i in range(cnt):
            rid = int(route_ids_all[m, i])
            tok = rid // top_k
            k = rid % top_k
            meta = int(packed_all[m, i])
            assert (meta >> 20) == inv_order[tok // chunk_size]
            assert (meta & 0xFFFFF) == (tok % chunk_size) * top_k + k


@pytest.mark.parametrize(
    "ep_size,order,fp8_wire",
    [
        (8, tuple(range(8)), False),
        (8, _PERM_ORDER_8, True),
        (16, tuple(range(16)), False),
        (16, _GRAY_ORDER_16, False),
        (16, _GRAY_ORDER_16, True),
    ],
)
def test_tpu7x_mosaic_lowering_direct_write_4k(
    ep_size: int, order: tuple[int, ...], fp8_wire: bool
) -> None:
    """Prove TPU7x Mosaic lowering for T=4096, H=8192, K=8 at EP=8 & EP=16."""
    num_tokens = 4096
    top_k = 8
    hidden = 8192
    chunk_size = num_tokens // ep_size
    m_pad = num_tokens * top_k

    assert supports_direct_write_combine(m_pad, chunk_size, top_k, hidden, ep_size)

    mesh = AbstractMesh(
        (ep_size,), ("d",), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )

    def _local(sorted_rows, route_ids, local_count, weights_sp):
        return ergo_ep_direct_write_combine_local(
            sorted_rows,
            route_ids,
            local_count,
            weights_sp,
            axis_name="d",
            order=order,
            fp8_wire=fp8_wire,
        )

    smap = jax.shard_map(
        _local,
        mesh=mesh,
        in_specs=(P("d", None), P("d"), P("d"), P("d", None)),
        out_specs=P("d", None),
        check_vma=False,
    )
    a_rows = jax.ShapeDtypeStruct(
        (ep_size * m_pad, hidden), jnp.bfloat16, sharding=NamedSharding(mesh, P("d", None))
    )
    a_rids = jax.ShapeDtypeStruct(
        (ep_size * m_pad,), jnp.int32, sharding=NamedSharding(mesh, P("d"))
    )
    a_cnt = jax.ShapeDtypeStruct(
        (ep_size,), jnp.int32, sharding=NamedSharding(mesh, P("d"))
    )
    a_w = jax.ShapeDtypeStruct(
        (ep_size * chunk_size, top_k),
        jnp.float32,
        sharding=NamedSharding(mesh, P("d", None)),
    )
    with use_abstract_mesh(mesh):
        lowered = jax.jit(smap).lower(a_rows, a_rids, a_cnt, a_w)
    hlo_text = lowered.as_text()
    expected_tag = "ergo_ep_direct_write_fp8" if fp8_wire else "ergo_ep_direct_write_bf16"
    assert expected_tag in hlo_text, f"Missing {expected_tag} custom call in HLO"


def test_tpu7x_mosaic_lowering_hierrs_fp8() -> None:
    """Prove TPU7x Mosaic lowering for 8c and 16c ``hierrs_tc`` FP8 wire mode."""
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
        reduce_scatter_stream_local,
    )
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
        reduce_scatter_stream_16_local,
        supports_stream_16,
    )

    assert supports_stream_16(4096, 8192, 2, fp8_comm=True)

    # 16c 3D FP8 stream RS
    mesh16 = AbstractMesh(
        (16,), ("d",), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )
    smap16 = jax.shard_map(
        lambda x: reduce_scatter_stream_16_local(
            x,
            axis_name="d",
            fp8_comm=True,
            fp8_static_scale=16.0,
            order=_GRAY_ORDER_16,
        ),
        mesh=mesh16,
        in_specs=P("d", None),
        out_specs=P("d", None),
        check_vma=False,
    )
    a16 = jax.ShapeDtypeStruct(
        (16 * 4096, 8192), jnp.bfloat16, sharding=NamedSharding(mesh16, P("d", None))
    )
    with use_abstract_mesh(mesh16):
        hlo16 = jax.jit(smap16).lower(a16).as_text()
    assert "fp8" in hlo16.lower()

    # 8c split-H FP8 stream RS
    mesh8 = AbstractMesh(
        (8,), ("d",), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
    )
    smap8 = jax.shard_map(
        lambda x: reduce_scatter_stream_local(
            x[:, :4096],
            axis_name="d",
            fp8_comm=True,
            fp8_static_scale=16.0,
            order=tuple(range(8)),
        ),
        mesh=mesh8,
        in_specs=P("d", None),
        out_specs=P("d", None),
        check_vma=False,
    )
    a8 = jax.ShapeDtypeStruct(
        (8 * 4096, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P("d", None))
    )
    with use_abstract_mesh(mesh8):
        hlo8 = jax.jit(smap8).lower(a8).as_text()
    assert "fp8" in hlo8.lower()


def test_pallas_jax_op_signatures_have_no_union_returns() -> None:
    """Guard against #2507: no ``pallas.jax_op`` target may have a Union return."""
    # 1. Check fused_moe_gmm.py top-level targets via AST (works without torch).
    gmm_path = _SRC_ROOT / "vllm_torchtpu" / "layers" / "core" / "fused_moe_gmm.py"
    tree = ast.parse(gmm_path.read_text())
    fn_nodes = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name
        in ("fused_moe_func", "fused_moe_func_overlap", "fused_moe_func_sorted")
    }
    assert set(fn_nodes) == {
        "fused_moe_func",
        "fused_moe_func_overlap",
        "fused_moe_func_sorted",
    }
    for name, node in fn_nodes.items():
        assert node.returns is not None, f"{name} missing return annotation"
        ret_src = ast.unparse(node.returns)
        assert "|" not in ret_src and "Union" not in ret_src, (
            f"{name} has Union return annotation: {ret_src}"
        )

    # 2. Check ErgoEPDirectWriteCombine and ErgoSPHierReduceScatter in layers.py.
    layers_path = _SRC_ROOT / "vllm_torchtpu" / "models" / "ergo" / "layers.py"
    layers_tree = ast.parse(layers_path.read_text())
    checked_closures = 0
    for cls in ast.walk(layers_tree):
        if isinstance(cls, ast.ClassDef) and cls.name in (
            "ErgoSPHierReduceScatter",
            "ErgoEPDirectWriteCombine",
        ):
            for fn in ast.walk(cls):
                if isinstance(fn, ast.FunctionDef) and fn.name == "_fn":
                    checked_closures += 1
                    assert fn.returns is not None
                    ret_src = ast.unparse(fn.returns)
                    assert "|" not in ret_src and "Union" not in ret_src
                    for arg in fn.args.args:
                        assert arg.annotation is not None, (
                            f"{cls.name}._fn arg {arg.arg} missing annotation"
                        )
    assert checked_closures >= 2

    # 3. Also verify direct kernel helper annotations via inspect.
    for fn in (
        direct_write_combine_bf16_local,
        direct_write_combine_fp8_local,
        ergo_ep_direct_write_combine_local,
    ):
        sig = inspect.signature(fn)
        assert sig.return_annotation is not inspect.Signature.empty
        assert "|" not in str(sig.return_annotation)


def test_cpu_fused_moe_func_sorted_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``fused_moe_func_sorted`` matches ``fused_moe_func`` end-to-end on CPU."""
    from vllm_torchtpu.layers.core import fused_moe_gmm

    def _cpu_gmm_wrapper(
        lhs,
        rhs,
        rhs_scale,
        rhs_bias,
        group_sizes,
        group_offset,
        *,
        fuse_act=None,
        preferred_element_type=None,
        **kwargs,
    ):
        num_rows = lhs.shape[0]
        num_e, _, out_n = rhs.shape
        group_ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
        valid_count = group_ends[-1]
        row_idx = jnp.arange(num_rows, dtype=jnp.int32)
        e_ids = jnp.clip(jnp.searchsorted(group_ends, row_idx, side="right"), 0, num_e - 1)
        valid = row_idx < valid_count
        # Pure-JAX per-row expert matmul: [M, K] x [M, K, N] -> [M, N]
        out = jnp.einsum(
            "mk,mkn->mn",
            lhs.astype(jnp.float32),
            rhs[e_ids].astype(jnp.float32),
        )
        if fuse_act == "relu2_no_mul":
            out = jnp.square(jax.nn.relu(out))
        out = jnp.where(valid[:, None], out, jnp.float32(0.0))
        out_dtype = preferred_element_type if preferred_element_type is not None else lhs.dtype
        return out.astype(out_dtype)

    monkeypatch.setattr(fused_moe_gmm, "gmm_wrapper", _cpu_gmm_wrapper)
    fused_moe_gmm.fused_moe_func.clear_cache()
    fused_moe_gmm.fused_moe_func_sorted.clear_cache()

    rng = np.random.default_rng(7)
    num_tokens, hidden, inter = 32, 128, 64
    num_experts, top_k, ep_size = 16, 4, 4
    local_e = num_experts // ep_size

    x = jnp.asarray(rng.standard_normal((num_tokens, hidden)) * 0.5, dtype=jnp.bfloat16)
    w1_all = jnp.asarray(
        rng.standard_normal((num_experts, hidden, inter)) * 0.1, dtype=jnp.bfloat16
    )
    w2_all = jnp.asarray(
        rng.standard_normal((num_experts, inter, hidden)) * 0.1, dtype=jnp.bfloat16
    )
    norm_scale_all = jnp.asarray(
        rng.uniform(0.5, 1.5, size=(num_experts, hidden)), dtype=jnp.float32
    )
    topk_ids = np.stack(
        [rng.choice(num_experts, size=top_k, replace=False) for _ in range(num_tokens)]
    ).astype(np.int32)
    raw_w = rng.uniform(0.1, 1.0, size=(num_tokens, top_k)).astype(np.float32)
    topk_w = raw_w / raw_w.sum(axis=-1, keepdims=True)
    topk_w[-5:] = 0.0  # padded tail tokens

    topk_ids_j = jnp.asarray(topk_ids)
    topk_w_j = jnp.asarray(topk_w)

    sorted_rows_list = []
    route_ids_list = []
    local_cnt_list = []
    ref_partials = []
    for r in range(ep_size):
        e0 = r * local_e
        e1 = e0 + local_e
        w1 = w1_all[e0:e1]
        w2 = w2_all[e0:e1]
        ns = norm_scale_all[e0:e1]
        es = jnp.int32(e0)

        ref_r = fused_moe_gmm.fused_moe_func(
            x,
            w1,
            w2,
            None,
            None,
            None,
            None,
            topk_w_j,
            topk_ids_j,
            experts_start=es,
            expert_output_norm_scale=ns,
            topk=top_k,
            activation="relu2_no_mul",
            use_ep=True,
            use_sparse_core=False,
            skip_padded_tokens=True,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-12,
        )
        sr, rids, lcnt = fused_moe_gmm.fused_moe_func_sorted(
            x,
            w1,
            w2,
            None,
            None,
            None,
            None,
            topk_w_j,
            topk_ids_j,
            experts_start=es,
            expert_output_norm_scale=ns,
            topk=top_k,
            activation="relu2_no_mul",
            use_ep=True,
            use_sparse_core=False,
            skip_padded_tokens=True,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-12,
        )
        assert sr.shape == (num_tokens * top_k, hidden)
        assert rids.shape == (num_tokens * top_k,)
        assert lcnt.shape == (1,)
        ref_partials.append(ref_r)
        sorted_rows_list.append(sr)
        route_ids_list.append(rids)
        local_cnt_list.append(lcnt[0])

    fused_moe_gmm.fused_moe_func.clear_cache()
    fused_moe_gmm.fused_moe_func_sorted.clear_cache()

    order = (0, 2, 1, 3)
    chunk_size = num_tokens // ep_size
    weights_sp_all = jnp.stack(
        [topk_w_j[r * chunk_size : (r + 1) * chunk_size] for r in order], axis=0
    )
    sorted_all = jnp.stack([sorted_rows_list[r] for r in order], axis=0)
    rids_all = jnp.stack([route_ids_list[r] for r in order], axis=0)
    lcnt_all = jnp.stack([local_cnt_list[r] for r in order], axis=0)

    out_sp, _ = ergo_ep_direct_write_combine_ref(
        sorted_all,
        rids_all,
        lcnt_all,
        weights_sp_all,
        order=order,
        fp8_wire=False,
        poison_unwritten_nan=True,
    )
    ref_sum = sum(p.astype(jnp.float32) for p in ref_partials).astype(jnp.bfloat16)
    ref_sp = jnp.stack(
        [ref_sum[r * chunk_size : (r + 1) * chunk_size] for r in order], axis=0
    )
    cos, rel_l2, max_abs = _error_metrics(
        np.asarray(ref_sp, dtype=np.float32), np.asarray(out_sp, dtype=np.float32)
    )
    assert cos >= 0.99999, f"cos={cos}, rel_l2={rel_l2}, max_abs={max_abs}"
    assert rel_l2 <= 0.005


def test_tpu7x_mosaic_lowering_fused_moe_func_sorted() -> None:
    """Prove ``fused_moe_func_sorted`` lowers cleanly to TPU7x (skipping SC combine)."""
    from vllm_torchtpu.layers.core.fused_moe_gmm import fused_moe_func_sorted

    mesh = AbstractMesh((), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    sh = NamedSharding(mesh, P())
    num_tokens, hidden, inter, local_e, top_k = 4096, 8192, 4096, 16, 8
    a_x = jax.ShapeDtypeStruct((num_tokens, hidden), jnp.bfloat16, sharding=sh)
    a_w1 = jax.ShapeDtypeStruct((local_e, hidden, inter), jnp.bfloat16, sharding=sh)
    a_w2 = jax.ShapeDtypeStruct((local_e, inter, hidden), jnp.bfloat16, sharding=sh)
    a_w = jax.ShapeDtypeStruct((num_tokens, top_k), jnp.float32, sharding=sh)
    a_ids = jax.ShapeDtypeStruct((num_tokens, top_k), jnp.int32, sharding=sh)
    a_es = jax.ShapeDtypeStruct((), jnp.int32, sharding=sh)
    a_ns = jax.ShapeDtypeStruct((local_e, hidden), jnp.float32, sharding=sh)
    with use_abstract_mesh(mesh):
        exported = jax.export.export(
            jax.jit(
                lambda x, w1, w2, w, ids, es, ns: fused_moe_func_sorted(
                    x,
                    w1,
                    w2,
                    None,
                    None,
                    None,
                    None,
                    w,
                    ids,
                    experts_start=es,
                    expert_output_norm_scale=ns,
                    topk=top_k,
                    activation="relu2_no_mul",
                    use_ep=True,
                    use_sparse_core=True,
                    skip_padded_tokens=True,
                    topk_weights_float32=True,
                    expert_output_norm_eps=1e-12,
                    ep_num_replicas=1,
                    ep_size=16,
                )
            ),
            platforms=("tpu",),
        )(a_x, a_w1, a_w2, a_w, a_ids, a_es, a_ns)
    hlo = exported.mlir_module()
    assert "ragged_gather_reduce" not in hlo, "fused_moe_func_sorted must skip ragged_gather_reduce!"
    assert "ergo_expert_major_rms_norm" in hlo


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8_wire", [False, True])
def test_tpu_direct_write_combine_parity(fp8_wire: bool) -> None:
    """Real multi-core TPU v7x parity test for BF16 and FP8 direct-write combine."""
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU hardware")
    devices = jax.devices()
    n_dev = len(devices)
    if n_dev not in (8, 16):
        pytest.skip(f"Requires 8 or 16 TPU cores, found {n_dev}")

    order = _GRAY_ORDER_16 if n_dev == 16 else _PERM_ORDER_8
    num_tokens = 1024 if n_dev == 8 else 4096
    top_k = 8
    hidden = 8192
    chunk_size = num_tokens // n_dev
    m_pad = num_tokens * top_k

    (
        sorted_rows_all,
        route_ids_all,
        local_counts_all,
        weights_sp_all,
        ref_sp_all,
        legacy_sp_all,
    ) = _make_synthetic_ep_routed_data(
        num_tokens=num_tokens,
        top_k=top_k,
        hidden=hidden,
        ep_size=n_dev,
        order=order,
        pad_tail_tokens=37,
        empty_rank=3,
    )

    mesh = Mesh(np.array(devices), ("d",))

    def _local(sorted_rows, route_ids, local_count, weights_sp):
        return ergo_ep_direct_write_combine_local(
            sorted_rows,
            route_ids,
            local_count,
            weights_sp,
            axis_name="d",
            order=order,
            fp8_wire=fp8_wire,
        )

    fn = jax.jit(
        jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=(P("d", None), P("d"), P("d"), P("d", None)),
            out_specs=P("d", None),
            check_vma=False,
        )
    )
    rows_sh = jax.device_put(
        sorted_rows_all.reshape(n_dev * m_pad, hidden),
        NamedSharding(mesh, P("d", None)),
    )
    rids_sh = jax.device_put(
        route_ids_all.reshape(n_dev * m_pad), NamedSharding(mesh, P("d"))
    )
    cnt_sh = jax.device_put(local_counts_all, NamedSharding(mesh, P("d")))
    w_sh = jax.device_put(
        weights_sp_all.reshape(n_dev * chunk_size, top_k),
        NamedSharding(mesh, P("d", None)),
    )

    out_sh = fn(rows_sh, rids_sh, cnt_sh, w_sh)
    out_np = np.asarray(jax.device_get(out_sh), dtype=np.float32).reshape(
        n_dev, chunk_size, hidden
    )
    assert np.all(np.isfinite(out_np))
    cos_ref, rel_ref, max_ref = _error_metrics(ref_sp_all, out_np)
    cos_leg, rel_leg, max_leg = _error_metrics(legacy_sp_all, out_np)
    print(
        f"[TPU {n_dev}c T={num_tokens} fp8={fp8_wire}] "
        f"vs f32-ref: cos={cos_ref:.6f} rel_l2={rel_ref:.5f} max_abs={max_ref:.4f} | "
        f"vs legacy-bf16-rs: cos={cos_leg:.6f} rel_l2={rel_leg:.5f} max_abs={max_leg:.4f}"
    )
    if not fp8_wire:
        assert max_ref == 0.0, f"BF16 direct-write should be bit-exact vs f32-sum ref, got {max_ref}"
        assert cos_leg >= 0.99999
    else:
        assert cos_ref >= 0.995
        assert rel_ref <= 0.08


def run_tpu_63l_benchmark(num_tokens: int = 4096, iters: int = 10) -> None:
    """Standalone 63-layer T=4096 p7 microbenchmark for 8c/16c TPU v7x pods."""
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream import (
        reduce_scatter_stream_local,
    )
    from vllm_torchtpu.kernels.collectives.hierrs_tc.kernel_stream_16 import (
        reduce_scatter_stream_16_local,
    )

    devices = jax.devices()
    n_dev = len(devices)
    assert n_dev in (8, 16), f"Expected 8 or 16 TPU cores, got {n_dev}"
    order = tuple(range(n_dev))
    top_k = 8
    hidden = 8192
    chunk_size = num_tokens // n_dev
    m_pad = num_tokens * top_k
    mesh = Mesh(np.array(devices), ("d",))

    (
        sorted_rows_all,
        route_ids_all,
        local_counts_all,
        weights_sp_all,
        ref_sp_all,
        _,
    ) = _make_synthetic_ep_routed_data(
        num_tokens=num_tokens,
        top_k=top_k,
        hidden=hidden,
        ep_size=n_dev,
        order=order,
        pad_tail_tokens=0,
    )
    rows_sh = jax.device_put(
        sorted_rows_all.reshape(n_dev * m_pad, hidden),
        NamedSharding(mesh, P("d", None)),
    )
    rids_sh = jax.device_put(
        route_ids_all.reshape(n_dev * m_pad), NamedSharding(mesh, P("d"))
    )
    cnt_sh = jax.device_put(local_counts_all, NamedSharding(mesh, P("d")))
    w_sh = jax.device_put(
        weights_sp_all.reshape(n_dev * chunk_size, top_k),
        NamedSharding(mesh, P("d", None)),
    )
    rs_in = jax.device_put(
        jnp.ones((n_dev * num_tokens, hidden), dtype=jnp.bfloat16) * 0.25,
        NamedSharding(mesh, P("d", None)),
    )

    def _make_rs(fp8_comm: bool):
        def _loc(x):
            if n_dev == 16:
                return reduce_scatter_stream_16_local(
                    x, axis_name="d", fp8_comm=fp8_comm, fp8_static_scale=16.0, order=order
                )
            half = hidden // 2
            return jnp.concatenate(
                [
                    reduce_scatter_stream_local(
                        x[:, :half], axis_name="d", fp8_comm=fp8_comm, order=order
                    ),
                    reduce_scatter_stream_local(
                        x[:, half:], axis_name="d", fp8_comm=fp8_comm, order=order
                    ),
                ],
                axis=-1,
            )

        return jax.jit(
            jax.shard_map(
                _loc, mesh=mesh, in_specs=P("d", None), out_specs=P("d", None), check_vma=False
            )
        )

    def _make_dw(fp8_wire: bool):
        return jax.jit(
            jax.shard_map(
                lambda r, ids, cnt, w: ergo_ep_direct_write_combine_local(
                    r, ids, cnt, w, axis_name="d", order=order, fp8_wire=fp8_wire
                ),
                mesh=mesh,
                in_specs=(P("d", None), P("d"), P("d"), P("d", None)),
                out_specs=P("d", None),
                check_vma=False,
            )
        )

    def _time_ms(label: str, fn, *args):
        for _ in range(3):
            out = fn(*args)
            jax.block_until_ready(out)
        times_us = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn(*args)
            jax.block_until_ready(out)
            times_us.append((time.perf_counter() - t0) * 1e6)
        med_us = float(np.median(times_us))
        print(f"{label:28s}: {med_us:7.1f} us/L  |  63L = {med_us * 63 / 1000:6.2f} ms")
        return med_us, out

    print(f"=== Ergo Stage A P-GMM-RS Benchmark ({n_dev}c TPU v7x, T={num_tokens}, H={hidden}) ===")
    rs_bf16_us, _ = _time_ms("hier_rs BF16 (baseline RS)", _make_rs(False), rs_in)
    rs_fp8_us, _ = _time_ms("hier_rs FP8 (scale=16)", _make_rs(True), rs_in)
    dw_bf16_us, dw_bf16_out = _time_ms(
        "Stage A direct-write BF16", _make_dw(False), rows_sh, rids_sh, cnt_sh, w_sh
    )
    dw_fp8_us, dw_fp8_out = _time_ms(
        "Stage A direct-write FP8", _make_dw(True), rows_sh, rids_sh, cnt_sh, w_sh
    )
    print(
        f"Delta vs hier_rs BF16 (excl. -12.2 ms SC ragged_gather_reduce saved!): "
        f"DW-BF16 = {(dw_bf16_us - rs_bf16_us) * 63 / 1000:+.2f} ms/63L | "
        f"DW-FP8 = {(dw_fp8_us - rs_bf16_us) * 63 / 1000:+.2f} ms/63L | "
        f"HIERRS-FP8 = {(rs_fp8_us - rs_bf16_us) * 63 / 1000:+.2f} ms/63L"
    )
    for tag, out_sh in [("DW-BF16", dw_bf16_out), ("DW-FP8", dw_fp8_out)]:
        out_np = np.asarray(jax.device_get(out_sh), dtype=np.float32).reshape(
            n_dev, chunk_size, hidden
        )
        cos, rel_l2, max_abs = _error_metrics(ref_sp_all, out_np)
        print(f"  {tag} accuracy vs f32-ref: cos={cos:.6f} rel_l2={rel_l2:.5f} max_abs={max_abs:.4f}")


if __name__ == "__main__":
    if "--bench" in sys.argv:
        run_tpu_63l_benchmark()
    else:
        raise SystemExit(pytest.main([__file__, "-v", "-s"]))
