"""Low-compute distillation from CivTeam traces.

This is not a replacement for PPO. It is a fast warm-start path: learn cheap
role/source priors from smoke traces, then use those priors to initialize or
evaluate learned arbiters before spending environment compute.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from civrealm.civ_team.train.trace_dataset import (
    ROLE_ORDER,
    SOURCE_ORDER,
    STATE_FEATURE_NAMES,
    TracePolicyDataset,
)

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - exercised on machines without torch.
    torch = None
    nn = None


@dataclass
class DistillConfig:
    epochs: int = 5
    batch_size: int = 32
    lr: float = 1e-3
    hidden_dim: int = 64
    checkpoint_path: Optional[str] = None


if torch is not None:
    class SourceRolePriorNet(nn.Module):
        """Tiny router prior: p(role, source | state, ctrl_type, goals, fronts)."""

        def __init__(self,
                     input_dim: int = len(STATE_FEATURE_NAMES),
                     hidden_dim: int = 64,
                     n_roles: int = len(ROLE_ORDER),
                     n_sources: int = len(SOURCE_ORDER)):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            )
            self.role_head = nn.Linear(hidden_dim, n_roles)
            self.source_head = nn.Linear(hidden_dim, n_sources)

        def forward(self, x):
            z = self.trunk(x)
            return {
                "role_logits": self.role_head(z),
                "source_logits": self.source_head(z),
            }
else:
    class SourceRolePriorNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for SourceRolePriorNet")


def train_trace_router(trace_paths: Iterable[str | Path],
                       cfg: Optional[DistillConfig] = None) -> Dict[str, float]:
    """Train a tiny source/role prior from one or more trace JSONL files."""
    cfg = cfg or DistillConfig()
    dataset = TracePolicyDataset(paths=trace_paths, tensor=False)
    if len(dataset) == 0:
        return {"examples": 0.0, "epochs": 0.0}
    if torch is None:
        raise RuntimeError("PyTorch is required for offline distillation")

    x = torch.tensor(
        [ex.state_features for ex in dataset.examples],
        dtype=torch.float32,
    )
    role_y = torch.tensor([ex.role_index for ex in dataset.examples], dtype=torch.long)
    source_y = torch.tensor([ex.source_index for ex in dataset.examples], dtype=torch.long)
    model = SourceRolePriorNet(input_dim=x.shape[1], hidden_dim=cfg.hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    losses: List[float] = []
    role_accs: List[float] = []
    source_accs: List[float] = []
    batch_size = max(1, int(cfg.batch_size))
    for _epoch in range(max(1, int(cfg.epochs))):
        perm = torch.randperm(x.shape[0])
        for start in range(0, x.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            out = model(x[idx])
            loss = (
                nn.functional.cross_entropy(out["role_logits"], role_y[idx])
                + nn.functional.cross_entropy(out["source_logits"], source_y[idx])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().item()))
        with torch.no_grad():
            out = model(x)
            role_pred = out["role_logits"].argmax(dim=-1)
            source_pred = out["source_logits"].argmax(dim=-1)
            role_accs.append(float((role_pred == role_y).float().mean().item()))
            source_accs.append(float((source_pred == source_y).float().mean().item()))

    if cfg.checkpoint_path:
        path = Path(cfg.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "config": asdict(cfg),
            "state_feature_names": list(STATE_FEATURE_NAMES),
            "role_order": list(ROLE_ORDER),
            "source_order": list(SOURCE_ORDER),
        }, path)

    return {
        "examples": float(len(dataset)),
        "epochs": float(max(1, int(cfg.epochs))),
        "loss": sum(losses) / max(len(losses), 1),
        "role_acc": role_accs[-1] if role_accs else 0.0,
        "source_acc": source_accs[-1] if source_accs else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", default=[],
                    help="Trace JSONL path. May be passed more than once.")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--out", default=None,
                    help="Optional .pt checkpoint path for the tiny prior.")
    args = ap.parse_args()
    report = train_trace_router(
        args.trace,
        DistillConfig(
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
