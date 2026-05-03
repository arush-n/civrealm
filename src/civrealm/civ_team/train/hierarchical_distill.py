"""Offline distillation for the CivTeam brain-to-hands hierarchy.

This trainer learns a cheap command-conditioned executor prior from traces. It
does not replace PPO; it gives tensor policies an imitation warm start from
LLM/advisor commands before live Freeciv training.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

from civrealm.civ_team.train.hierarchy import (
    EXECUTOR_FEATURE_NAMES,
    load_hierarchy_records,
    records_to_commanded_examples,
)

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

if torch is not None:
    from civrealm.civ_team.nn.command_policy import CommandConditionedExecutorPolicy


@dataclass
class HierarchicalDistillConfig:
    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-3
    hidden_dim: int = 96
    checkpoint_path: Optional[str] = None


def train_executor_prior(trace_paths: Iterable[str | Path],
                         cfg: Optional[HierarchicalDistillConfig] = None
                         ) -> dict:
    cfg = cfg or HierarchicalDistillConfig()
    records = load_hierarchy_records(trace_paths)
    examples = records_to_commanded_examples(records)
    if not examples:
        return {"examples": 0.0, "epochs": 0.0}
    if torch is None:
        raise RuntimeError("PyTorch is required for hierarchical distillation")

    x = torch.tensor([ex.executor_features for ex in examples], dtype=torch.float32)
    # Alignment is a soft target: the observed action should be more likely when
    # it agrees with the active command, but low-alignment traces still teach
    # legal execution shape.
    y = torch.tensor([[max(0.05, ex.alignment_score)] for ex in examples],
                     dtype=torch.float32)
    model = CommandConditionedExecutorPolicy(
        input_dim=x.shape[1],
        hidden_dim=cfg.hidden_dim,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    batch_size = max(1, int(cfg.batch_size))
    losses = []
    for _epoch in range(max(1, int(cfg.epochs))):
        perm = torch.randperm(x.shape[0])
        for start in range(0, x.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            pred = model.score_features(x[idx]).unsqueeze(-1)
            loss = nn.functional.mse_loss(torch.sigmoid(pred), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().item()))

    if cfg.checkpoint_path:
        path = Path(cfg.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "config": asdict(cfg),
            "executor_feature_names": list(EXECUTOR_FEATURE_NAMES),
        }, path)

    with torch.no_grad():
        pred = torch.sigmoid(model.score_features(x).unsqueeze(-1))
        mae = torch.mean(torch.abs(pred - y)).item()
    return {
        "examples": float(len(examples)),
        "epochs": float(max(1, int(cfg.epochs))),
        "loss": sum(losses) / max(len(losses), 1),
        "alignment_mae": float(mae),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", default=[])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=96)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = train_executor_prior(
        args.trace,
        HierarchicalDistillConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            checkpoint_path=args.out,
        ),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
