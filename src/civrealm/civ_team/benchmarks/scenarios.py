"""Predefined benchmark scenarios.

Each scenario is a dict of CivTeam kwargs. The suite instantiates teams from
these and runs N episodes per scenario.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Dict, Optional


@dataclass
class Scenario:
    name: str
    description: str
    make_team: Callable[[], Any]  # returns a CivTeam
    max_steps: int = 4096


def _heuristic_team():
    from civrealm.civ_team import CivTeam
    return CivTeam()


def _llm_every_step_enabled() -> bool:
    return os.getenv("CIVTEAM_LLM_EVERY_STEP", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _sync_strategist_enabled() -> bool:
    return os.getenv("CIVTEAM_SYNC_STRATEGIST", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _llm_budget_config():
    from civrealm.civ_team.llm import LLMBudgetConfig, every_step_budget_config

    return every_step_budget_config() if _llm_every_step_enabled() else LLMBudgetConfig()


def _strategist_llm(inner):
    fixed_goal = _fixed_goal_from_env()
    if fixed_goal is not None:
        return fixed_goal
    if _llm_every_step_enabled() or _sync_strategist_enabled():
        return inner
    from civrealm.civ_team.llm import AsyncStrategist

    return AsyncStrategist(inner)


def _fixed_goal_from_env():
    raw = os.getenv("CIVTEAM_FIXED_GOAL_JSON", "").strip()
    if not raw:
        return None
    from civrealm.civ_team.envs.hierarchical_training_env import FixedCommandBrain

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {"notes": raw}
    return FixedCommandBrain(data if isinstance(data, dict) else {"notes": raw})


def _strategist_replan_every(default: int = 5) -> int:
    override = os.getenv("CIVTEAM_STRATEGIST_REPLAN_EVERY")
    if override not in {None, ""}:
        try:
            return max(0, int(override))
        except ValueError:
            return default
    return 0 if _llm_every_step_enabled() else default


def _ollama_strategist_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import OllamaStrategist

    cfg = _llm_budget_config()
    return CivTeam(
        strategist_llm=_strategist_llm(OllamaStrategist(budget_config=cfg)),
        strategist_replan_every=_strategist_replan_every(),
    )


def _ollama_full_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import (
        OllamaStrategist, OllamaDiplomat, OllamaScienceAdvisor,
        OllamaCritic,
    )
    from civrealm.civ_team.coord import LearnedArbiter
    cfg = _llm_budget_config()
    return CivTeam(
        strategist_llm=_strategist_llm(OllamaStrategist(budget_config=cfg)),
        diplomat_llm=OllamaDiplomat(budget_config=cfg),
        science_llm=OllamaScienceAdvisor(budget_config=cfg),
        arbiter=LearnedArbiter(),
        critic=OllamaCritic(budget_config=cfg),
        strategist_replan_every=_strategist_replan_every(),
    )


def _nn_governor_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.nn import SharedEncoder, GovernorPolicy
    enc = SharedEncoder()
    gov = GovernorPolicy(enc)
    return CivTeam(governor_policy=gov)


def _hybrid_team():
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import (
        OllamaStrategist, OllamaDiplomat,
    )
    from civrealm.civ_team.nn import SharedEncoder, EngineerPolicy, GovernorPolicy, MilitaryPolicy
    enc = SharedEncoder()
    cfg = _llm_budget_config()
    return CivTeam(
        strategist_llm=_strategist_llm(OllamaStrategist(budget_config=cfg)),
        diplomat_llm=OllamaDiplomat(budget_config=cfg),
        governor_policy=GovernorPolicy(enc),
        engineer_policy=EngineerPolicy(enc),
        military_policy=MilitaryPolicy(enc),
        source_policy="prefer_model",
        strategist_replan_every=_strategist_replan_every(),
    )


def _trained_team(ckpt_dir: Optional[str] = None):
    """Load GoalConditionedPolicy checkpoints; fall back to untrained if missing."""
    from pathlib import Path
    import torch
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import OllamaStrategist
    from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy
    from civrealm.freeciv.utils.freeciv_logging import fc_logger

    def _load(name: str):
        pol = GoalConditionedPolicy()
        if ckpt_dir:
            path = Path(ckpt_dir) / f"{name}.pt"
            if path.exists():
                try:
                    pol.load_state_dict(torch.load(path, map_location="cpu"))
                except Exception:
                    fc_logger.warning(
                        f"failed loading {name} checkpoint {path}; using untrained policy"
                    )
            else:
                fc_logger.warning(
                    f"missing {name} checkpoint {path}; using untrained policy"
                )
        return pol

    cfg = _llm_budget_config()
    return CivTeam(
        strategist_llm=_strategist_llm(OllamaStrategist(budget_config=cfg)),
        military_policy=_load("military"),
        engineer_policy=_load("engineer"),
        governor_policy=_load("governor"),
        source_policy="prefer_model",
        strategist_replan_every=_strategist_replan_every(),
    )


def _bc_executor_team(ckpt_path: str = "ckpts/civ_team/executor_bc_agent_state.pt",
                      *,
                      include_diplomat: bool = False,
                      include_science: bool = False,
                      learned_arbiter: bool = False):
    """Load command-conditioned behavior-cloned executor when a checkpoint exists."""
    import os
    from pathlib import Path
    import torch
    from civrealm.civ_team import CivTeam
    from civrealm.civ_team.llm import (
        OllamaStrategist, OllamaDiplomat, OllamaScienceAdvisor,
    )
    from civrealm.civ_team.nn import (
        CommandConditionedExecutorPolicy,
        RoleCommandPolicyAdapter,
    )
    from civrealm.freeciv.utils.freeciv_logging import fc_logger

    policy = None
    path = Path(os.environ.get("CIVTEAM_BC_EXECUTOR_CKPT", ckpt_path))
    load_status = "missing"
    if path.exists():
        try:
            try:
                data = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                data = torch.load(path, map_location="cpu")
            feature_names = data.get("executor_feature_names") if isinstance(data, dict) else None
            feature_variant = "v1"
            if isinstance(data, dict):
                feature_variant = str(
                    data.get("executor_feature_variant")
                    or (data.get("config") or {}).get("feature_variant")
                    or "v1"
                )
            policy = CommandConditionedExecutorPolicy(
                input_dim=(len(feature_names) if feature_names is not None else None),
                feature_variant=feature_variant,
            )
            if isinstance(data, dict):
                policy.allow_city_tile_micro = bool(
                    data.get("allow_city_tile_micro")
                    or (data.get("config") or {}).get("allow_city_tile_micro")
                )
            expected = list(getattr(policy, "state_dict")().keys())
            state = data.get("model", data) if isinstance(data, dict) else data
            missing = [key for key in expected if key not in state]
            if missing:
                raise ValueError(f"missing state keys: {missing[:3]}")
            policy.load_state_dict(state)
            load_status = "loaded"
        except Exception as exc:
            load_status = f"failed:{exc.__class__.__name__}"
            fc_logger.warning(
                f"failed loading behavior-cloned executor {path}: {exc!r}; using heuristic fallback"
            )
    else:
        fc_logger.warning(
            f"missing behavior-cloned executor checkpoint {path}; using heuristic fallback"
        )
    policy_ready = load_status == "loaded"
    adapter = (
        lambda role: RoleCommandPolicyAdapter(policy, role)
        if policy_ready and policy is not None else None
    )
    arbiter = None
    if learned_arbiter:
        from civrealm.civ_team.coord import LearnedArbiter

        arbiter = LearnedArbiter()
    cfg = _llm_budget_config()
    team = CivTeam(
        strategist_llm=_strategist_llm(OllamaStrategist(budget_config=cfg)),
        diplomat_llm=OllamaDiplomat(budget_config=cfg) if include_diplomat else None,
        science_llm=OllamaScienceAdvisor(budget_config=cfg) if include_science else None,
        military_policy=adapter("military"),
        engineer_policy=adapter("engineer"),
        governor_policy=adapter("governor"),
        arbiter=arbiter,
        source_policy="prefer_model" if policy_ready else "bootstrap",
        strategist_replan_every=_strategist_replan_every(),
    )
    team.blackboard.metrics[f"checkpoint.bc_executor.{load_status}"] = 1.0
    return team


def _government_hybrid_team():
    """LLM council + learned delegation hook + BC tensor executor when loaded."""

    team = _government_hybrid_base_team()
    return _apply_ctde_probe_if_enabled(team)


def _government_hybrid_base_team():
    """Build the standard government hybrid before optional policy overlays."""
    return _bc_executor_team(
        include_diplomat=True,
        include_science=True,
        learned_arbiter=True,
    )


def _government_hybrid_ctde_probe_team():
    """Government hybrid with gated CTDE probe policies overriding matching roles."""
    return _apply_ctde_probe_if_enabled(_government_hybrid_base_team(), force=True)


def _government_hybrid_untrained_tensor_team():
    """Government hybrid with untrained goal-conditioned tensor policies."""
    from civrealm.civ_team.nn.goal_conditioning import GoalConditionedPolicy

    team = _government_hybrid_base_team()
    policies = {
        role: GoalConditionedPolicy(d_model=32, n_heads=2, n_layers=1, role_name=role)
        for role in ("engineer", "governor")
    }
    _install_role_policies(team, policies)
    team.source_governance.mode = "prefer_model"
    team.blackboard.metrics["checkpoint.untrained_tensor.loaded_roles"] = float(len(policies))
    return team


def _apply_ctde_probe_if_enabled(team, *, force: bool = False):
    from civrealm.civ_team.train.joint_checkpoint import (
        ctde_probe_enabled,
        load_ctde_probe_policies,
    )

    if not force and not ctde_probe_enabled():
        return team
    policies, status = load_ctde_probe_policies()
    loaded = _install_role_policies(team, policies) if policies else []
    team.blackboard.metrics["checkpoint.ctde_probe.loaded_roles"] = float(len(loaded))
    for key, value in status.items():
        if isinstance(value, (int, float)):
            team.blackboard.metrics[f"checkpoint.ctde_probe.{key}"] = float(value)
        elif isinstance(value, list):
            team.blackboard.metrics[f"checkpoint.ctde_probe.{key}.count"] = float(len(value))
        else:
            label = str(value).replace("\\", "_").replace("/", "_").replace(":", "_")
            team.blackboard.metrics[f"checkpoint.ctde_probe.{key}.{label}"] = 1.0
    if loaded:
        team.source_governance.mode = "prefer_model"
    return team


def _install_role_policies(team, policies):
    installed = []
    for role in getattr(team, "roles", []):
        name = str(getattr(role, "name", ""))
        policy = policies.get(name)
        if policy is None or not hasattr(role, "policy"):
            continue
        if hasattr(policy, "role_name"):
            policy.role_name = name
        role.policy = policy
        installed.append(name)
    return installed


SCENARIOS: Dict[str, Scenario] = {
    "heuristic":         Scenario("heuristic",
                                  "All-heuristic baseline (no LLM, no NN).",
                                  _heuristic_team),
    "ollama_strategist": Scenario("ollama_strategist",
                                  "Heuristic team + async Ollama strategist.",
                                  _ollama_strategist_team),
    "ollama_full":       Scenario("ollama_full",
                                  "Async strategist + diplomat + science + learned arbiter + critic.",
                                  _ollama_full_team),
    "nn_governor":       Scenario("nn_governor",
                                  "Heuristic team + NN governor (untrained).",
                                  _nn_governor_team),
    "hybrid":            Scenario("hybrid",
                                  "Async Ollama strategist/diplomat + NN governor + NN military.",
                                  _hybrid_team),
    "trained":           Scenario("trained",
                                  "Goal-conditioned trained policies (loads ckpts/civ_team/*.pt if present).",
                                  lambda: _trained_team("ckpts/civ_team")),
    "bc_executor":       Scenario("bc_executor",
                                  "LLM strategist + behavior-cloned command-conditioned tensor executor.",
                                  _bc_executor_team),
    "government_hybrid": Scenario("government_hybrid",
                                  "LLM council + behavior-cloned tensor executors + prefer-model governance.",
                                  _government_hybrid_team),
    "government_hybrid_ctde_probe": Scenario(
        "government_hybrid_ctde_probe",
        "LLM council + gated CTDE probe tensor executors.",
        _government_hybrid_ctde_probe_team,
    ),
    "government_hybrid_untrained_tensor": Scenario(
        "government_hybrid_untrained_tensor",
        "LLM council + untrained goal-conditioned tensor executors for control comparison.",
        _government_hybrid_untrained_tensor_team,
    ),
}
