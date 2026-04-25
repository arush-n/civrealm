"""Replay-shard storage for labeled arbiter rows.

A "shard" is one episode's labeled rows persisted to disk. The offline
trainer consumes a directory of shards.

We use torch.save so feature tensors round-trip cheaply. JSON sidecar
stores summary metadata (episode reward, length, scenario id) so users
can filter shards without loading tensors.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch


def save_shard(rows: List[Dict[str, Any]],
                out_dir: str,
                *,
                scenario: Optional[str] = None,
                episode_reward: Optional[float] = None,
                extra_meta: Optional[Dict[str, Any]] = None) -> Path:
    """Persist `rows` to `<out_dir>/<timestamp>_<uuid>.pt` with sidecar JSON."""
    if not rows:
        return Path()
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    stamp = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    pt_path = p / f"shard_{stamp}.pt"
    meta_path = p / f"shard_{stamp}.json"

    # Detach feature tensors before save (no grad needed at training time).
    payload = []
    for row in rows:
        payload.append({
            "candidates": [t.detach().clone() for t in row.get("candidates", [])],
            "chosen_idx": int(row.get("chosen_idx", 0)),
            "outcome":    float(row.get("outcome", 0.0)),
            "blackboard_goals": row.get("blackboard_goals", {}),
        })
    torch.save(payload, pt_path)

    meta = {
        "shard": pt_path.name,
        "rows": len(payload),
        "scenario": scenario,
        "episode_reward": episode_reward,
        "saved_at": stamp,
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return pt_path


def load_shards(in_dir: str,
                 *,
                 scenario: Optional[str] = None,
                 min_episode_reward: Optional[float] = None
                 ) -> List[Dict[str, Any]]:
    """Concatenate rows from every shard in `in_dir`, filtered by sidecar."""
    p = Path(in_dir)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for meta_path in sorted(p.glob("shard_*.json")):
        meta = json.loads(meta_path.read_text())
        if scenario is not None and meta.get("scenario") != scenario:
            continue
        if (min_episode_reward is not None
                and (meta.get("episode_reward") or 0.0) < min_episode_reward):
            continue
        pt_path = p / meta["shard"]
        if not pt_path.exists():
            continue
        rows.extend(torch.load(pt_path))
    return rows


def iter_shards(in_dir: str) -> Iterable[Path]:
    p = Path(in_dir)
    if not p.exists():
        return []
    return sorted(p.glob("shard_*.pt"))
