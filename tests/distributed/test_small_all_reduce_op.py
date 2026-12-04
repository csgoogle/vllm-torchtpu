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
