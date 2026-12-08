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
"""P-ULYSSES-wo (``ERGO_PREFILL_ULYSSES_WO``): head->token all-to-all + replicated wo.

The CPU test runs the real ``shard_map`` body on 8 / 16 host devices (in a
subprocess, so the device count does not leak) and checks, for identity and
Gray-code mesh orders, that all-to-all + full ``wo`` equals RowParallel partial
``wo`` + the ``ErgoSPHierReduceScatter`` reduce-scatter ownership (mesh position
``p`` gets token chunk ``order[p]``), and that the head blocks are exact
permutations (bitwise, before the matmul).
"""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "src")

_CHILD = textwrap.dedent(
    r"""
    import json, sys
    import numpy as np
    import jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from vllm_torchtpu.kernels.collectives.ulysses_a2a import make_ulysses_heads_to_tokens

    n, order = int(sys.argv[1]), tuple(json.loads(sys.argv[2]))
    T, H, D = 16 * n, 256, 32 * n          # D = all heads; D // n per rank
    d = D // n
    devs = np.array(jax.devices()[:n])
    mesh = Mesh(devs, ("x",))
    rng = np.random.default_rng(n)
    attn = rng.standard_normal((T, D)).astype(np.float32)   # full attention output
    wo = (rng.standard_normal((D, H)) * 0.1).astype(np.float32)

    # Mesh position p holds TP rank order[p]'s heads: columns [r*d, (r+1)*d).
    per_pos = np.stack([attn[:, order[p] * d:(order[p] + 1) * d] for p in range(n)])
    x_glob = jnp.asarray(per_pos.reshape(n * T, d))
    local = make_ulysses_heads_to_tokens(order, "x")
    heads = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=P("x", None),
                                  out_specs=P("x", None), check_vma=False))(x_glob)
    heads = np.asarray(heads).reshape(n, T // n, D)
    ts = T // n
    perm_ok = all(
        np.array_equal(heads[p], attn[order[p] * ts:(order[p] + 1) * ts]) for p in range(n)
    )

    # Reference: RowParallel partial wo on each position's heads, then the
    # hier_rs ownership (position p receives the sum of token chunk order[p]).
    def rs_local(part):
        rows = part.shape[0]
        sharded = jnp.concatenate(
            [part.reshape(n, rows // n, part.shape[1])[r] for r in order], axis=0)
        return jax.lax.psum_scatter(sharded, "x", scatter_dimension=0, tiled=True)
    wo_rows = np.stack([wo[order[p] * d:(order[p] + 1) * d] for p in range(n)])
    def ref_local(a, w):
        return rs_local(jnp.dot(a, w[0], precision="highest"))
    ref = jax.jit(jax.shard_map(ref_local, mesh=mesh, in_specs=(P("x", None), P("x", None, None)),
                                out_specs=P("x", None), check_vma=False))(
        x_glob, jnp.asarray(wo_rows))
    uly = np.einsum("ptd,dh->pth", heads, wo).reshape(n * ts, H)
    err = float(np.max(np.abs(np.asarray(ref) - uly)))
    print(json.dumps({"perm_ok": bool(perm_ok), "max_abs": err}))
    """
)


def _gray(n):
    return [i ^ (i >> 1) for i in range(n)]


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("kind", ["identity", "gray", "reversed"])
def test_ulysses_heads_to_tokens_matches_rowparallel_rs(n, kind):
    order = {"identity": list(range(n)), "gray": _gray(n), "reversed": list(range(n))[::-1]}[kind]
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={n}"
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SRC_DIR}{os.pathsep}{prev_pp}" if prev_pp else _SRC_DIR
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(n), json.dumps(order)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["perm_ok"]
    assert res["max_abs"] < 1e-3


def test_ulysses_wo_flag_default_off(monkeypatch):
    pytest.importorskip("torch")
    from vllm_torchtpu.models.ergo.layers import sp_ulysses_wo_enabled

    monkeypatch.delenv("ERGO_PREFILL_ULYSSES_WO", raising=False)
    assert sp_ulysses_wo_enabled() is False
    monkeypatch.setenv("ERGO_PREFILL_ULYSSES_WO", "1")
    assert sp_ulysses_wo_enabled() is True
    monkeypatch.setenv("ERGO_PREFILL_ULYSSES_WO", "0")
    assert sp_ulysses_wo_enabled() is False
