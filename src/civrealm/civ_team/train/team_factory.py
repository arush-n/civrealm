"""Shared CivTeam factory builders for training paths.

The training entrypoints (`run_curriculum`, `train_on_minigame`) need to
construct a fresh `CivTeam` for each rollout, with several knobs:

- inject the trainee's tensor policy into the focal role
- optionally use a `LearnedArbiter` (so per-step candidates get logged)
- optionally use a `MinigameProfile` (so the LLM advisor + minigame
  policy head are wired in)

Centralized here so both trainers stay in sync.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from civrealm.civ_team import CivTeam


# Map role name -> CivTeam kwarg for policy injection.
_ROLE_TO_KWARG = {
    "military":  "military_policy",
    "engineer":  "engineer_policy",
    "governor":  "governor_policy",
}


def _post_inject_policy(team: CivTeam, role: str, policy) -> None:
    """For roles without a constructor slot (diplomat/science), set .policy
    directly on the role instance if it has that attribute."""
    for r in team.roles:
        if r.name == role:
            if hasattr(r, "policy"):
                r.policy = policy
            return


def make_team_factory(role: str,
                       policy,
                       *,
                       use_learned_arbiter: bool = False,
                       use_critic: bool = False,
                       profile_id: Optional[str] = None,
                       extra_kwargs: Optional[dict] = None
                       ) -> Callable[[Any], CivTeam]:
    """Return a `factory(env) -> CivTeam` suitable for `PPOTrainer.collect`.

    Args:
      role: focal role name (military|engineer|governor|diplomat|science|...)
      policy: trainee policy (`GoalConditionedPolicy` or `MinigamePolicyHead`)
      use_learned_arbiter: if True, swap the default Arbiter for a
        LearnedArbiter so `last_step_log` is populated each step.
      use_critic: if True, attach an `OllamaCritic` (best-effort; falls back
        to None if Ollama isn't available).
      profile_id: if set, build the team via the minigame profile so the
        LLM advisor + minigame policy head + role wiring all come from
        `build_minigame_team`.
      extra_kwargs: forwarded to CivTeam (e.g. strategist_replan_every).
    """
    extra_kwargs = dict(extra_kwargs or {})

    def _build_arbiter():
        if not use_learned_arbiter:
            return None
        try:
            from civrealm.civ_team.coord import LearnedArbiter
            return LearnedArbiter()
        except Exception:
            return None

    def _build_critic():
        if not use_critic:
            return None
        try:
            from civrealm.civ_team.llm import OllamaCritic
            return OllamaCritic()
        except Exception:
            return None

    if profile_id is not None:
        from civrealm.civ_team.minigames import build_minigame_team

        def factory(_env):
            arbiter = _build_arbiter()
            critic = _build_critic()
            kw = dict(extra_kwargs)
            if arbiter is not None:
                kw["arbiter"] = arbiter
            if critic is not None:
                kw["critic"] = critic
            team = build_minigame_team(profile_id, policy=policy, **kw)
            # build_minigame_team already wires the focal role's .policy via
            # constructor kwargs OR post-inject for diplomat/science. If the
            # focal role disagrees with `role`, also inject there.
            from civrealm.civ_team.minigames import PROFILES
            if PROFILES[profile_id].focal_role != role:
                _post_inject_policy(team, role, policy)
            return team
        return factory

    # Plain CivTeam path.
    def factory(_env):
        kw = dict(extra_kwargs)
        if role in _ROLE_TO_KWARG:
            kw[_ROLE_TO_KWARG[role]] = policy
        arbiter = _build_arbiter()
        critic = _build_critic()
        if arbiter is not None:
            kw["arbiter"] = arbiter
        if critic is not None:
            kw["critic"] = critic
        team = CivTeam(**kw)
        if role not in _ROLE_TO_KWARG:
            _post_inject_policy(team, role, policy)
        return team
    return factory
