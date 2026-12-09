# SPDX-License-Identifier: Apache-2.0
"""W16-Q1b unit tests: opt-in 3D FP32 W4A8 scales (zero-copy vmem_moe + gmm_v2)."""

from __future__ import annotations

import sys
import types
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info
from jax.experimental.pallas import tpu as pltpu


def _import_core_modules():
    """Import pure-JAX fused_moe_gmm & gmm_v2 (works without torch installed)."""
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            import pathlib

            src_root = pathlib.Path(__file__).resolve().parents[2] / "src"
            for mod_name, rel in (
                ("vllm_torchtpu.layers", "vllm_torchtpu/layers"),
                ("vllm_torchtpu.layers.core", "vllm_torchtpu/layers/core"),
            ):
                if mod_name not in sys.modules:
                    m = types.ModuleType(mod_name)
                    m.__path__ = [str(src_root / rel)]
                    sys.modules[mod_name] = m
    from vllm_torchtpu.kernels.megablox import gmm_v2
    from vllm_torchtpu.layers.core import fused_moe_gmm as fm

    return fm, gmm_v2


def test_requant_mxfp4_compact_3d_bitwise_parity():
    fm, gmm_v2 = _import_core_modules()
    rng = np.random.default_rng(123)
    e, n, k = 4, 256, 1024
    wp = jnp.asarray(rng.integers(0, 256, size=(e, n, k // 2), dtype=np.uint8))
    su8 = jnp.asarray(rng.integers(120, 134, size=(e, n, k // 32), dtype=np.uint8))

    w4d, s4d = fm.requant_mxfp4_unpack_kmajor(wp, su8, block=128, compact_3d=False)
    w3d, s3d = fm.requant_mxfp4_unpack_kmajor(wp, su8, block=128, compact_3d=True)

    assert s4d.shape == (e, k // 128, 1, n)
    assert s3d.shape == (e, k // 128, n)
    assert np.array_equal(
        np.asarray(w4d.astype(jnp.float32)), np.asarray(w3d.astype(jnp.float32))
    )
    assert np.array_equal(np.asarray(s4d.squeeze(2)), np.asarray(s3d))

    wref_2d = gmm_v2.WeightsRef(weight=None, scale=s3d[0], bias=None)
    for b_id in (0, 3, 7):
        sb2 = wref_2d.get_scale_block(b_id, 128, 128, 32)
        sb3 = jnp.broadcast_to(s4d[0, b_id, :, 128:256], (32, 128))
        assert np.array_equal(np.asarray(sb2), np.asarray(sb3))


def test_vmem_moe_and_gmm_v2_3d_fp32_scale_zero_copy():
    fm, gmm_v2 = _import_core_modules()
    tpu7x = mosaic_tpu_info.get_tpu_info_for_chip(
        mosaic_tpu_info.ChipVersion.TPU_7X, 1
    )
    rng = np.random.default_rng(456)
    e, h_s, i_s = 4, 1024, 1024

    with (
        patch.object(pltpu, "get_tpu_info", return_value=tpu7x),
        patch.object(mosaic_tpu_info, "get_tpu_info", return_value=tpu7x),
    ):
        wp1 = jnp.asarray(rng.integers(0, 256, size=(e, i_s, h_s // 2), dtype=np.uint8))
        su1 = jnp.asarray(
            rng.integers(120, 134, size=(e, i_s, h_s // 32), dtype=np.uint8)
        )
        wp2 = jnp.asarray(rng.integers(0, 256, size=(e, h_s, i_s // 2), dtype=np.uint8))
        su2 = jnp.asarray(
            rng.integers(120, 134, size=(e, h_s, i_s // 32), dtype=np.uint8)
        )
        w1_q, s1_4 = fm.requant_mxfp4_unpack_kmajor(wp1, su1, block=128, compact_3d=False)
        _, s1_3 = fm.requant_mxfp4_unpack_kmajor(wp1, su1, block=128, compact_3d=True)
        w2_q, s2_4 = fm.requant_mxfp4_unpack_kmajor(wp2, su2, block=128, compact_3d=False)
        _, s2_3 = fm.requant_mxfp4_unpack_kmajor(wp2, su2, block=128, compact_3d=True)
        x_in = jnp.asarray(
            rng.standard_normal((16, h_s)).astype(np.float32), dtype=jnp.bfloat16
        )
        tw = jnp.ones((16, 2), dtype=jnp.float32) * 0.5
        ti = jnp.asarray([[0, 1], [2, 3]] * 8, dtype=jnp.int32)
        ns = jnp.ones((e, h_s), dtype=jnp.float32)

        v4 = fm.ergo_small_batch_vmem_moe(
            x_in, w1_q, w2_q, s1_4, s2_4, tw, ti, ns, 1e-6, interpret=True
        )
        v3 = fm.ergo_small_batch_vmem_moe(
            x_in, w1_q, w2_q, s1_3, s2_3, tw, ti, ns, 1e-6, interpret=True
        )
        assert float(jnp.max(jnp.abs(v4.astype(jnp.float32) - v3.astype(jnp.float32)))) == 0.0

        # Full Ergo L_R2 gmm_v2 trace: zero pre-kernel reshape/broadcast on 3D FP32 scale.
        for e_f, m_f, k_f, n_f in ((32, 4096, 8192, 4096), (32, 4096, 4096, 8192)):
            jaxpr = jax.make_jaxpr(
                lambda l, r, g, s: gmm_v2.gmm_v2(
                    l,
                    r,
                    g,
                    rhs_scale=s,
                    maybe_quantize_lhs=True,
                    vmem_limit_bytes=64 * 1024 * 1024,
                )
            )(
                jax.ShapeDtypeStruct((m_f, k_f), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_f, k_f, n_f), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_f,), jnp.int32),
                jax.ShapeDtypeStruct((e_f, k_f // 128, n_f), jnp.float32),
            )
            inner = jaxpr.eqns[0].params["jaxpr"].jaxpr
            assert [eq.primitive.name for eq in inner.eqns] == ["pallas_call"]

        # Full Ergo L_R2 T=108 vmem_moe trace: s1/s2 pass directly to pallas_call.
        vjaxpr = jax.make_jaxpr(
            lambda x, w1, w2, s1, s2, tw_, ti_, ns_: fm.ergo_small_batch_vmem_moe(
                x, w1, w2, s1, s2, tw_, ti_, ns_, 1e-6
            )
        )(
            jax.ShapeDtypeStruct((108, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((32, 8192, 4096), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 64, 4096), jnp.float32),
            jax.ShapeDtypeStruct((32, 32, 8192), jnp.float32),
            jax.ShapeDtypeStruct((108, 8), jnp.float32),
            jax.ShapeDtypeStruct((108, 8), jnp.int32),
            jax.ShapeDtypeStruct((32, 8192), jnp.float32),
        )
        pcall = next(eq for eq in vjaxpr.eqns if eq.primitive.name == "pallas_call")
        assert vjaxpr.jaxpr.invars[3] in pcall.invars
        assert vjaxpr.jaxpr.invars[4] in pcall.invars
