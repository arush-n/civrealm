"""Single-game demo of CivTeam.

Examples:
    python -m civrealm.civ_team.run_team --mode heuristic
    python -m civrealm.civ_team.run_team --mode ollama
    python -m civrealm.civ_team.run_team --mode hybrid
    python -m civrealm.civ_team.run_team --mode hybrid --max-turns 20 --trace-out traces/runs/hybrid.jsonl
"""
import argparse
import json
import os
from typing import Any

import civrealm  # noqa: F401
import gymnasium

from civrealm.civ_team.benchmarks.scenarios import SCENARIOS
from civrealm.civ_team.runtime.observability.smoke_validator import (
    expectations_for_mode,
    validate_trace_records,
    write_trace_jsonl,
)
from civrealm.civ_team.validation.thought_log import LLMOnlyLogWriter, PublicThoughtLogWriter


def build_team(mode: str) -> Any:
    if mode in SCENARIOS:
        return SCENARIOS[mode].make_team()
    if mode == "ollama":
        return SCENARIOS["ollama_full"].make_team()
    return SCENARIOS["heuristic"].make_team()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="heuristic",
                    help=f"one of {list(SCENARIOS.keys()) + ['ollama']}")
    ap.add_argument("--print-every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--trace-out", default=None)
    ap.add_argument("--thought-log-out", default=None,
                    help="write natural-language public orchestrator thoughts as JSONL")
    ap.add_argument("--llm-only-log-out", default=None,
                    help="write only sanitized LLM-generated outputs as JSONL")
    ap.add_argument("--print-thoughts", action="store_true",
                    help="print public thought summaries while the run executes")
    ap.add_argument("--fail-on-silent-fallback", action="store_true")
    ap.add_argument("--ollama-model", default=None,
                    help="override CIVTEAM_OLLAMA_MODEL for this run")
    ap.add_argument("--ollama-swarm-model", default=None,
                    help="override CIVTEAM_OLLAMA_SWARM_MODEL for swarm LLM roles")
    ap.add_argument("--low-vram-test-profile", action="store_true",
                    help="use the tiny quantized <=3GB target Ollama smoke profile")
    ap.add_argument("--llm-every-step", action="store_true",
                    help="force eligible LLM roles to reason on every env decision surface")
    ap.add_argument("--sync-strategist", action="store_true",
                    help="make strategist LLM calls blocking instead of async")
    ap.add_argument("--strategist-replan-every", type=int, default=None,
                    help="override strategist replan interval in game turns")
    ap.add_argument("--strategist-turn-cache", action="store_true",
                    help="reuse one strategist LLM plan across repeated decisions in the same turn")
    ap.add_argument("--llm-turn-cache", action="store_true",
                    help="enable same-turn caches for strategist and science LLM calls")
    args, _remaining = ap.parse_known_args()

    from civrealm.configs import fc_args
    from civrealm.envs.freeciv_wrapper import LLMWrapper, PersistentCityProduction
    from civrealm.freeciv.utils.freeciv_logging import fc_logger

    if args.max_turns is not None:
        fc_args["max_turns"] = args.max_turns
    if args.ollama_model:
        os.environ["CIVTEAM_OLLAMA_MODEL"] = args.ollama_model
    if args.ollama_swarm_model:
        os.environ["CIVTEAM_OLLAMA_SWARM_MODEL"] = args.ollama_swarm_model
    if args.low_vram_test_profile:
        from civrealm.civ_team.llm import three_gb_quantized_test_profile

        profile = three_gb_quantized_test_profile()
        os.environ["CIVTEAM_LOW_VRAM_TEST"] = "1"
        os.environ["CIVTEAM_OLLAMA_MODEL"] = profile.model
        os.environ["CIVTEAM_OLLAMA_SWARM_MODEL"] = profile.model
        print(f"Using LLM test profile: {profile.as_dict()}")
    if args.llm_every_step:
        os.environ["CIVTEAM_LLM_EVERY_STEP"] = "1"
    if args.sync_strategist:
        os.environ["CIVTEAM_SYNC_STRATEGIST"] = "1"
    if args.strategist_replan_every is not None:
        os.environ["CIVTEAM_STRATEGIST_REPLAN_EVERY"] = str(args.strategist_replan_every)
    if args.strategist_turn_cache:
        os.environ["CIVTEAM_STRATEGIST_TURN_CACHE"] = "1"
    if args.llm_turn_cache:
        os.environ["CIVTEAM_STRATEGIST_TURN_CACHE"] = "1"
        os.environ["CIVTEAM_SCIENCE_TURN_CACHE"] = "1"
    if args.fail_on_silent_fallback:
        expectations = expectations_for_mode(args.mode)
        if "llm" in expectations.get("expect_goal_sources", []):
            os.environ.setdefault("CIVTEAM_ASYNC_FIRST_PLAN_TIMEOUT", "120")

    env = gymnasium.make("civrealm/FreecivBase-v0")
    env = LLMWrapper(PersistentCityProduction(env))
    team = build_team(args.mode)
    thought_log = PublicThoughtLogWriter(
        args.thought_log_out,
        print_thoughts=args.print_thoughts,
    )
    llm_only_log = LLMOnlyLogWriter(args.llm_only_log_out)

    step = 0
    terminated = False
    truncated = False
    done_reason = "running"
    game_results = {}
    summary = None
    try:
        obs, info = env.reset(client_port=fc_args["client_port"])
        done = False
        while not done:
            if args.max_steps is not None and step >= args.max_steps:
                done_reason = "max_steps"
                break
            action = team.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            if hasattr(team, "observe_reward"):
                team.observe_reward(reward, info)
            thought_log.write_step(
                step=step,
                observation=obs,
                info=info or {},
                action=action,
                reward=reward,
                snapshot=team.snapshot(),
            )
            llm_only_log.write_step(snapshot=team.snapshot())
            if step % args.print_every == 0:
                snap = team.snapshot()
                print(f"T{snap['turn']} reward={reward} "
                      f"goals={snap['goals']}  action={action}")
            step += 1
            done = terminated or truncated
            if done:
                done_reason = "terminated" if terminated else "truncated"
            elif _turn_reached(info, args.max_turns):
                done_reason = "max_turns"
                break
        game_results = _safe_game_results(env)
        summary = _summary_record(
            args.mode, step, done_reason, terminated, truncated,
            team, game_results,
        )
        _write_and_validate_trace(args, team, summary)
    except Exception as exc:
        fc_logger.error(repr(exc))
        if summary is None:
            game_results = _safe_game_results(env)
            summary = _summary_record(
                args.mode, step, f"error: {exc!r}", terminated, truncated,
                team, game_results,
            )
            _write_trace_only(args, team, summary)
        raise
    finally:
        env.close()
    print("Final snapshot:")
    print(json.dumps(team.snapshot(), indent=2, default=str))
    print("Game results:", game_results)


def _turn_reached(info, max_turns) -> bool:
    if max_turns is None:
        return False
    try:
        return int((info or {}).get("turn", 0)) >= int(max_turns)
    except (TypeError, ValueError):
        return False


def _safe_game_results(env):
    try:
        return env.get_game_results()
    except Exception as exc:
        return {"error": repr(exc)}


def _summary_record(mode, steps, done_reason, terminated, truncated,
                    team, game_results):
    return {
        "type": "summary",
        "mode": mode,
        "steps": steps,
        "done_reason": done_reason,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "snapshot": team.snapshot(),
        "game_results": game_results,
    }


def _write_trace_only(args, team, summary) -> None:
    if args.trace_out:
        write_trace_jsonl(
            args.trace_out,
            team.blackboard.interaction_trace,
            summary,
        )


def _write_and_validate_trace(args, team, summary) -> None:
    _write_trace_only(args, team, summary)
    if not args.fail_on_silent_fallback:
        return
    records = list(team.blackboard.interaction_trace) + [summary]
    expectations = expectations_for_mode(args.mode)
    validate_trace_records(records, **expectations)


if __name__ == "__main__":
    main()
