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
"""DeepSpeed-Ulysses head->token all-to-all for Ergo SP prefill (P-ULYSSES-wo).

Inside ``shard_map`` over the TP/EP axis, mesh position ``p`` holds this
rank's attention heads for every row (``[T, D]``, ``D = num_heads * head_dim /
N``) and TP rank ``order[p]``. The all-to-all returns its own token shard with
every head (``[T / N, N * D]``) so a replicated ``wo`` can run on own rows
without a reduce-scatter.

Ownership matches ``ErgoSPHierReduceScatter``: mesh position ``p`` ends up with
token chunk ``order[p]``. Head column blocks come back in TP-rank order, which
is the row order of the full ``wo`` weight.
"""

import jax
import jax.numpy as jnp


def invert_order(order: tuple[int, ...]) -> tuple[int, ...]:
    """``inv[order[p]] == p``."""
    inv = [0] * len(order)
    for pos, rank in enumerate(order):
        inv[int(rank)] = int(pos)
    return tuple(inv)


def make_ulysses_heads_to_tokens(order: tuple[int, ...], axis_name: str):
    """Build the ``shard_map`` body ``[T, D] -> [T / N, N * D]``."""
    order_t = tuple(int(r) for r in order)
    n = len(order_t)
    inv = invert_order(order_t)
    identity = order_t == tuple(range(n))

    def _local(x: jax.Array) -> jax.Array:
        rows, width = x.shape
        ts = rows // n
        if not identity:
            # Block j of the send buffer goes to mesh position j, which owns
            # token chunk order[j].
            x = jnp.concatenate([x[o * ts : (o + 1) * ts] for o in order_t], axis=0)
        # Column block i of y came from mesh position i (TP rank order[i]).
        y = jax.lax.all_to_all(x, axis_name, 0, 1, tiled=True)
        if not identity:
            y = jnp.concatenate(
                [y[:, inv[q] * width : (inv[q] + 1) * width] for q in range(n)], axis=1
            )
        return y

    return _local
