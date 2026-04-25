"""Outcome labeling for arbiter replay.

LearnedArbiter logs each step's full candidate set with `outcome=None`.
After the episode, we fill in `outcome` using the discounted follow-up
reward over a window, minus an episode-level baseline. The result feeds
`train_arbiter_pairwise`:

  outcome > 0  -> chosen was good; pairwise loss pushes chosen above alts.
  outcome < 0  -> chosen was bad;  pairwise loss pushes alts above chosen.
  outcome == 0 -> dropped.

The baseline matters: without it, every step in a high-reward episode
looks "good" and every step in a low-reward episode looks "bad", which
trains the arbiter on episode quality rather than per-step decision quality.
We subtract the per-episode mean discounted-window reward so the labeler
captures the *relative* impact of each choice within the episode.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def discounted_window(rewards: List[float], start: int,
                       k: int, gamma: float) -> float:
    """Sum_{t=0..k-1} gamma^t * rewards[start+t], clamped at end."""
    out = 0.0
    coef = 1.0
    end = min(len(rewards), start + k)
    for t in range(start, end):
        out += coef * float(rewards[t])
        coef *= gamma
    return out


def label_outcomes(log: List[Dict[str, Any]],
                    rewards: List[float],
                    *,
                    k: int = 10,
                    gamma: float = 0.95,
                    use_baseline: bool = True,
                    dead_zone: float = 1e-3) -> List[Dict[str, Any]]:
    """Return a new list of replay rows with `outcome` filled in.

    Args:
      log: list of dicts as produced by `LearnedArbiter.log_step`. Length
        must match `len(rewards)` (one entry per step the arbiter fired).
      rewards: per-step environment reward.
      k: lookahead window in steps.
      gamma: per-step discount inside the window.
      use_baseline: subtract per-episode mean discounted reward so labels
        encode *relative* decision quality, not episode quality.
      dead_zone: outcomes with abs(value) below this become 0 and are
        dropped by the trainer (avoid noisy near-zero gradients).
    """
    if not log:
        return []
    n = min(len(log), len(rewards))
    raw = [discounted_window(rewards, t, k, gamma) for t in range(n)]
    if use_baseline:
        baseline = sum(raw) / max(len(raw), 1)
    else:
        baseline = 0.0

    labeled: List[Dict[str, Any]] = []
    for i in range(n):
        outcome = raw[i] - baseline
        if abs(outcome) < dead_zone:
            outcome = 0.0
        row = {
            "candidates": log[i].get("candidates") or [],
            "chosen_idx": int(log[i].get("chosen_idx", 0)),
            "outcome": float(outcome),
            "blackboard_goals": log[i].get("blackboard_goals", {}),
        }
        labeled.append(row)
    return labeled


def drain_arbiter(arbiter, rewards: List[float], **kwargs
                   ) -> List[Dict[str, Any]]:
    """Pull the arbiter's last-step buffer, label it, clear it.

    `arbiter` must be a LearnedArbiter (has `last_step_log` attribute).
    Returns the labeled rows ready for the replay buffer.
    """
    log = list(getattr(arbiter, "last_step_log", []) or [])
    arbiter.last_step_log = []
    return label_outcomes(log, rewards, **kwargs)
