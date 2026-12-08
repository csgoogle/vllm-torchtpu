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
"""CPU unit tests for the opt-in small all-reduce bridge and form selector."""

from unittest.mock import Mock

import pytest
import torch

from vllm_torchtpu.distributed import small_all_reduce_op as op
from vllm_torchtpu.distributed.small_collectives import all_reduce as ar

pytestmark = pytest.mark.cpu_test

CORES = 8
MESH = tuple(range(CORES))
HIDDEN = 8192  # Ergo hidden size


@pytest.fixture
def armed(monkeypatch):
    ar_mock = Mock(name="all_reduce_op")
    monkeypatch.setattr(op, "_AR_OP", ar_mock)
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    monkeypatch.setattr(op, "_CORES", CORES)
    monkeypatch.setattr(op, "_MESH_RANKS", MESH)
    monkeypatch.setattr(op, "MAX_ROWS", 128)
    monkeypatch.setattr(op, "MIN_ROWS", 0)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(op.shape_variants, "aot_cache_tag", lambda: "trace0")
    return ar_mock


def _block(rows, hidden=HIDDEN, dtype=torch.bfloat16):
    return torch.randn(rows, hidden).to(dtype)


def _fallback(x):
    return x * 2


def test_default_off_prebuild_is_noop(monkeypatch):
    monkeypatch.delenv("TPU_SMALL_ALL_REDUCE", raising=False)
    build = Mock()
    monkeypatch.setattr(op, "build_ep_mesh", build)
    monkeypatch.setattr(op, "_AR_OP", None)
    assert op.is_enabled() is False
    assert op.prebuild() is False
    build.assert_not_called()
    assert op._AR_OP is None


@pytest.mark.parametrize("rows", [1, 8, 9, 18, 36, 72, 128])
def test_ergo_small_blocks_take_kernel(armed, rows):
    x = _block(rows)
    assert op.all_reduce_or(x, MESH, _fallback) is armed.return_value
    (block, rank), _ = armed.call_args
    assert block is x and rank is op._RANK


def test_min_rows_keeps_small_blocks_on_xla(armed, monkeypatch):
    monkeypatch.setattr(op, "MIN_ROWS", 10)
    x9 = _block(9)
    out = op.all_reduce_or(x9, MESH, _fallback)
    torch.testing.assert_close(out, _fallback(x9), rtol=0, atol=0)
    armed.assert_not_called()
    monkeypatch.setattr(op, "_RANK", torch.tensor([float("nan")]))
    assert torch.isnan(op.all_reduce_or(_block(9), MESH, _fallback)).all()
    monkeypatch.setattr(op, "_RANK", torch.tensor([3], dtype=torch.int32))
    x18 = _block(18)
    assert op.all_reduce_or(x18, MESH, _fallback) is armed.return_value


def test_large_block_falls_back_and_retains_rank(armed, monkeypatch):
    x = _block(op.MAX_ROWS + 1)
    out = op.all_reduce_or(x, MESH, _fallback)
    torch.testing.assert_close(out, _fallback(x), rtol=0, atol=0)
    armed.assert_not_called()

    monkeypatch.setattr(op, "_RANK", torch.tensor([float("nan")]))
    poisoned = op.all_reduce_or(_block(op.MAX_ROWS + 1), MESH, _fallback)
    assert torch.isnan(poisoned).all()


@pytest.mark.parametrize(
    "x,ranks",
    [
        (_block(9, dtype=torch.float32), MESH),
        (_block(9, hidden=HIDDEN + 128), MESH),
        (_block(9).reshape(3, 3, HIDDEN), MESH),
        (_block(9), (0, 1, 2, 3)),
    ],
    ids=["fp32", "width", "3d", "group"],
)
def test_ineligible_all_reduce_falls_back(armed, x, ranks):
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, ranks, fallback) is fallback.return_value
    fallback.assert_called_once_with(x)
    armed.assert_not_called()


@pytest.mark.parametrize("outside", ["not_compiling", "no_warmup"])
def test_outside_warmup_falls_back(armed, monkeypatch, outside):
    if outside == "not_compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    else:
        monkeypatch.setattr(op.shape_variants, "aot_cache_tag", lambda: None)
    x = _block(9)
    fallback = Mock(return_value=object())
    assert op.all_reduce_or(x, MESH, fallback) is fallback.return_value
    armed.assert_not_called()


def test_dispatch_form_for_ergo_hidden():
    assert ar.dispatch_form_for(1, HIDDEN, 2, 8) == "oneshot_xor"
    assert ar.dispatch_form_for(2, HIDDEN, 2, 8) == "oneshot_xor"
    assert ar.dispatch_form_for(8, HIDDEN, 2, 8) == "hier_halves"
    assert ar.dispatch_form_for(9, HIDDEN, 2, 8) == "twoshot"
    assert ar.dispatch_form_for(18, HIDDEN, 2, 8) == "twoshot"
    assert ar.dispatch_form_for(36, HIDDEN, 2, 8) == "hier_2stage"
    assert ar.dispatch_form_for(72, HIDDEN, 2, 8) == "hier_2stage"
    assert ar.dispatch_form_for(128, HIDDEN, 2, 8) == "hier_2stage"
    # 16-core TPU v7x 2x2x2: hier_2stage (2x8) wins T=9..144
    assert ar.dispatch_form_for(1, HIDDEN, 2, 16) == "oneshot"
    assert ar.dispatch_form_for(9, HIDDEN, 2, 16) == "hier_2stage"
    assert ar.dispatch_form_for(18, HIDDEN, 2, 16) == "hier_2stage"
    assert ar.dispatch_form_for(72, HIDDEN, 2, 16) == "hier_2stage"
    assert ar.dispatch_form_for(144, HIDDEN, 2, 16) == "hier_2stage"


def test_dispatch_form_for_32_cores(monkeypatch):
    # 32-core tpu7x 2x2x4: FORM_32 at every row count (no one-shot: it lost to
    # XLA at rows 1-2 on silicon).
    for rows in (1, 2, 9, 18, 36, 72, 144):
        assert ar.dispatch_form_for(rows, HIDDEN, 2, 32) == "hier_2stage"
    monkeypatch.setattr(ar, "FORM_32", "hier_3stage")
    assert ar.dispatch_form_for(9, HIDDEN, 2, 32) == "hier_3stage"
    assert ar.dispatch_form_for(18, HIDDEN, 2, 32) == "hier_3stage"
    monkeypatch.setattr(ar, "FORM_32", "auto")
    assert ar.dispatch_form_for(1, HIDDEN, 2, 32) == "hier_2stage"
    assert ar.dispatch_form_for(32, HIDDEN, 2, 32) == "hier_2stage"
    assert ar.dispatch_form_for(47, HIDDEN, 2, 32) == "hier_2stage"
    assert ar.dispatch_form_for(48, HIDDEN, 2, 32) == "hier_3stage"
    assert ar.dispatch_form_for(64, HIDDEN, 2, 32) == "hier_3stage"
    # Widths that do not split into 32 x 128 lanes keep the generic forms.
    assert ar.dispatch_form_for(9, 2048, 2, 32) == "twoshot"
    assert ar.dispatch_form_for(1, 2048, 2, 32) == "oneshot"
    # 8/16-core selections are untouched by FORM_32.
    assert ar.dispatch_form_for(9, HIDDEN, 2, 16) == "hier_2stage"
    assert ar.dispatch_form_for(1, HIDDEN, 2, 16) == "oneshot"
    assert ar.dispatch_form_for(9, HIDDEN, 2, 8) == "twoshot"


def _arm_prebuild(monkeypatch, cores):
    mesh = Mock()
    mesh.shape = {op.EP_AXIS_NAME: cores}
    mesh.devices.flat = [Mock(coords=(k // 2 % 2, k // 4 % 2, k // 8)) for k in range(cores)]
    ranks = list(range(cores))
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE", "1")
    monkeypatch.setattr(op, "_AR_OP", None)
    monkeypatch.setattr(op, "build_ep_mesh", lambda: mesh)
    monkeypatch.setattr(op, "get_ep_group", lambda: Mock(ranks=ranks))
    monkeypatch.setattr(op, "ep_mesh_index", lambda: 3)
    built = Mock(name="built_op")
    monkeypatch.setattr(op, "_build_all_reduce", lambda m: built)
    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ps, "get_tp_group", lambda: Mock(ranks=ranks))
    real_tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda *a, device=None, **k: real_tensor(*a, **k)
    )
    monkeypatch.setattr(ar, "FORM_32", "hier_2stage")
    return built


def test_prebuild_32_cores_is_opt_in(monkeypatch):
    monkeypatch.delenv("TPU_SMALL_ALL_REDUCE_ALLOW_32", raising=False)
    monkeypatch.delenv("TPU_SMALL_ALL_REDUCE_FORM_32", raising=False)
    _arm_prebuild(monkeypatch, 32)
    assert op.prebuild() is False
    assert op._AR_OP is None


@pytest.mark.parametrize("form", ["", "hier_2stage", "hier_3stage", "auto"])
def test_prebuild_32_cores_arms_with_allow(monkeypatch, form):
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_ALLOW_32", "1")
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_FORM_32", form)
    built = _arm_prebuild(monkeypatch, 32)
    try:
        assert op.prebuild() is True
        assert op._AR_OP is built and op._CORES == 32
        assert ar.FORM_32 == (form or "hier_2stage")
    finally:
        op.reset()


def test_prebuild_32_cores_rejects_unknown_form(monkeypatch):
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_ALLOW_32", "1")
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_FORM_32", "ring")
    _arm_prebuild(monkeypatch, 32)
    with pytest.raises(ValueError, match="TPU_SMALL_ALL_REDUCE_FORM_32"):
        op.prebuild()
    op.reset()


def test_prebuild_allow_32_does_not_change_other_core_counts(monkeypatch):
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_ALLOW_32", "1")
    monkeypatch.setenv("TPU_SMALL_ALL_REDUCE_FORM_32", "hier_3stage")
    _arm_prebuild(monkeypatch, 64)
    assert op.prebuild() is False
    _arm_prebuild(monkeypatch, 16)
    try:
        assert op.prebuild() is True
        assert ar.FORM_32 == "hier_2stage"  # untouched off 32 cores
    finally:
        op.reset()


def test_hier_3stage_rejects_bad_geometry():
    import jax.numpy as jnp

    x = jnp.zeros((9, HIDDEN), jnp.bfloat16)
    with pytest.raises(ValueError):
        ar._hier_3stage_rs_ag(x, 24, "d", None, 5)  # 12 chips: P=3
    with pytest.raises(ValueError):
        ar._hier_3stage_rs_ag(x, 8, "d", None, 5)  # 4 chips: P=1


@pytest.mark.parametrize(
    "cores,forms,rows",
    [
        (32, "hier_2stage,hier_3stage", "1,9,18"),
        (32, "oneshot", "1"),
        (16, "hier_2stage", "9"),
    ],
)
def test_small_all_reduce_forms_interpret(cores, forms, rows):
    """Runs the real Pallas kernels in TPU interpret mode over host CPU
    devices (fresh process: the device count is fixed at JAX start)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).with_name("small_ar_interpret_check.py")
    env = dict(os.environ, JAX_PLATFORMS="cpu", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    env.pop("XLA_FLAGS", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--cores",
            str(cores),
            "--forms",
            forms,
            "--rows",
            rows,
            "--rank-operand",
            "1",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (proc.stdout[-3000:], proc.stderr[-3000:])
    import json

    lines = [json.loads(s) for s in proc.stdout.splitlines() if s.startswith("{")]
    assert len(lines) == len(forms.split(",")) * len(rows.split(","))
    assert all(r["ok"] and r["det"] and r["same_all_cores"] for r in lines)


def test_no_bounds_checks_flag_default_off(monkeypatch):
    from vllm_torchtpu.distributed.small_collectives import common

    monkeypatch.delenv("TPU_SMALL_COLLECTIVES_NO_BOUNDS_CHECK", raising=False)
    assert common._no_bounds_checks() is False
    monkeypatch.setenv("TPU_SMALL_COLLECTIVES_NO_BOUNDS_CHECK", "1")
    assert common._no_bounds_checks() is True
    monkeypatch.setenv("TPU_SMALL_COLLECTIVES_NO_BOUNDS_CHECK", "0")
    assert common._no_bounds_checks() is False
