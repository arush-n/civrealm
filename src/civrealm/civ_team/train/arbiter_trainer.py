"""Offline pairwise trainer for LearnedArbiter.

Loads labeled replay shards from a directory, trains the arbiter via
pairwise margin ranking, saves the arbiter state_dict.

Usage:
    python -m civrealm.civ_team.train.arbiter_trainer \
        --replay-dir replay/arbiter \
        --out ckpts/civ_team/arbiter.pt \
        --epochs 10 --lr 5e-4 --margin 0.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import torch

from civrealm.civ_team.coord.learned_arbiter import (
    LearnedArbiter, train_arbiter_pairwise,
)
from civrealm.civ_team.coord.replay_buffer import load_shards


def train(replay_dir: str,
          out_path: str,
          *,
          arbiter: Optional[LearnedArbiter] = None,
          scenario: Optional[str] = None,
          min_episode_reward: Optional[float] = None,
          epochs: int = 10,
          lr: float = 1e-3,
          batch_size: int = 64,
          margin: float = 0.5) -> dict:
    rows = load_shards(replay_dir, scenario=scenario,
                        min_episode_reward=min_episode_reward)
    if not rows:
        return {"shards": 0, "rows": 0, "losses": [], "out": None}

    arbiter = arbiter or LearnedArbiter()
    losses = train_arbiter_pairwise(
        arbiter, rows,
        epochs=epochs, lr=lr, batch_size=batch_size, margin=margin,
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(arbiter.state_dict(), out)

    n_pos = sum(1 for r in rows if r.get("outcome", 0) > 0)
    n_neg = sum(1 for r in rows if r.get("outcome", 0) < 0)
    n_zero = len(rows) - n_pos - n_neg
    return {
        "shards": len(list(Path(replay_dir).glob("shard_*.pt"))),
        "rows": len(rows),
        "rows_positive": n_pos,
        "rows_negative": n_neg,
        "rows_zero": n_zero,
        "losses": losses,
        "out": str(out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", required=True)
    ap.add_argument("--out", default="ckpts/civ_team/arbiter.pt")
    ap.add_argument("--scenario", default=None,
                    help="filter shards by scenario id (sidecar JSON)")
    ap.add_argument("--min-episode-reward", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--margin", type=float, default=0.5)
    args = ap.parse_args()

    report = train(
        args.replay_dir, args.out,
        scenario=args.scenario,
        min_episode_reward=args.min_episode_reward,
        epochs=args.epochs, lr=args.lr,
        batch_size=args.batch_size, margin=args.margin,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
