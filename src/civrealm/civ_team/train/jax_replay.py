"""Optional JAX/NumPy replay batches for fast offline trace experiments.

Freeciv itself is a stateful client/server environment, so a full JAX port is
not a quick win. The cheap win is to keep live env interaction unchanged and
move trace replay, advantage math, and offline distillation batches into a
JAX-compatible array boundary when JAX is installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from civrealm.civ_team.train.trace_dataset import TraceExample


@dataclass
class ReplayBatch:
    state_features: object
    proposal_features: object
    role_index: object
    source_index: object
    backend: str


def to_replay_batch(examples: Iterable[TraceExample],
                    prefer_jax: bool = True) -> ReplayBatch:
    examples = list(examples)
    xp, backend = _array_module(prefer_jax)
    state = xp.asarray([ex.state_features for ex in examples], dtype=xp.float32)
    proposal = xp.asarray([ex.proposal_features for ex in examples], dtype=xp.float32)
    role = xp.asarray([ex.role_index for ex in examples], dtype=xp.int32)
    source = xp.asarray([ex.source_index for ex in examples], dtype=xp.int32)
    return ReplayBatch(
        state_features=state,
        proposal_features=proposal,
        role_index=role,
        source_index=source,
        backend=backend,
    )


def generalized_advantage_estimate(rewards: Sequence[float],
                                   values: Sequence[float],
                                   dones: Sequence[bool],
                                   gamma: float = 0.99,
                                   lam: float = 0.95,
                                   prefer_jax: bool = True) -> Tuple[object, object, str]:
    """Compute GAE with JAX arrays when available, NumPy otherwise."""
    xp, backend = _array_module(prefer_jax)
    rewards_arr = xp.asarray(rewards, dtype=xp.float32)
    values_arr = xp.asarray(values, dtype=xp.float32)
    dones_arr = xp.asarray(dones, dtype=xp.float32)
    adv = _gae_scan_numpy(
        np.asarray(rewards_arr),
        np.asarray(values_arr),
        np.asarray(dones_arr),
        gamma,
        lam,
    )
    adv_arr = xp.asarray(adv, dtype=xp.float32)
    returns = adv_arr + values_arr
    return adv_arr, returns, backend


def _array_module(prefer_jax: bool):
    if prefer_jax:
        try:
            import jax.numpy as jnp

            return jnp, "jax"
        except Exception:
            pass
    return np, "numpy"


def _gae_scan_numpy(rewards: np.ndarray,
                    values: np.ndarray,
                    dones: np.ndarray,
                    gamma: float,
                    lam: float) -> np.ndarray:
    adv = np.zeros_like(rewards, dtype=np.float32)
    carry = 0.0
    next_value = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        nonterminal = 1.0 - float(dones[idx])
        delta = rewards[idx] + gamma * next_value * nonterminal - values[idx]
        carry = delta + gamma * lam * nonterminal * carry
        adv[idx] = carry
        next_value = values[idx]
    return adv
