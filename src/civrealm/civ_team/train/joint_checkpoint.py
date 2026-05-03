"""Load gated CTDE probe checkpoints for runtime policy comparison."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import torch

from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy


DEFAULT_CTDE_PROBE_DIR = "ckpts/civ_team/ctde_probe"


def ctde_probe_enabled() -> bool:
    """Return whether runtime scenario builders should opt into CTDE probes."""
    raw = os.getenv("CIVTEAM_USE_CTDE_PROBE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"} or bool(
        os.getenv("CIVTEAM_CTDE_PROBE_CKPT_DIR", "").strip()
    )


def load_ctde_probe_policies(
    ckpt_dir: Optional[str | Path] = None,
    *,
    roles: Iterable[str] = ("engineer", "governor"),
) -> Tuple[Dict[str, GoalConditionedPolicy], Dict[str, Any]]:
    """Load role policies only when their manifest passed collection/update gates."""
    base = Path(
        ckpt_dir
        or os.getenv("CIVTEAM_CTDE_PROBE_CKPT_DIR")
        or DEFAULT_CTDE_PROBE_DIR
    )
    manifest_path = base / "manifest.json"
    status: Dict[str, Any] = {"dir": base.as_posix(), "manifest": "missing"}
    if not manifest_path.exists():
        return {}, status

    manifest = _load_manifest(manifest_path)
    status["manifest"] = "loaded"
    if not _gate_ok(manifest.get("pre_gate")) or not _gate_ok(manifest.get("post_gate")):
        status["gate"] = "failed"
        return {}, status
    status["gate"] = "passed"

    cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
    d_model = int(cfg.get("d_model", 32))
    n_heads = int(cfg.get("n_heads", 2))
    n_layers = int(cfg.get("n_layers", 1))
    comm_dim = int(cfg.get("comm_dim", 0))
    loaded: Dict[str, GoalConditionedPolicy] = {}
    for role in roles:
        path = base / f"{role}_ctde_probe.pt"
        if not path.exists():
            status[f"{role}.checkpoint"] = "missing"
            continue
        try:
            policy = GoalConditionedPolicy(
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                role_name=role,
                comm_dim=comm_dim,
            )
            policy.load_state_dict(_torch_load(path))
            policy.eval()
            loaded[str(role)] = policy
            status[f"{role}.checkpoint"] = "loaded"
        except Exception as exc:
            status[f"{role}.checkpoint"] = f"failed:{exc.__class__.__name__}"
    status["loaded_roles"] = sorted(loaded)
    return loaded, status


def _load_manifest(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _gate_ok(value: Any) -> bool:
    return isinstance(value, Mapping) and bool(value.get("ok"))


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
