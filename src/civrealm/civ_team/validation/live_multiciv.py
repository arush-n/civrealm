"""Live Docker validation for one CivTeam civilization versus Freeciv AI civs."""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import civrealm  # noqa: F401  (register envs)
import gymnasium

from civrealm.civ_team.run_team import build_team
from civrealm.civ_team.runtime.observability.smoke_validator import write_trace_jsonl
from civrealm.civ_team.runtime.observability.smoke_validator import (
    expectations_for_mode,
    validate_trace_records,
)
from civrealm.civ_team.interaction import DecisionSource
from civrealm.civ_team.validation.fallback_policy import audit_fallback_policy
from civrealm.civ_team.validation.thought_log import LLMOnlyLogWriter, PublicThoughtLogWriter


PLAYER_FIELDS = (
    "player_id", "playerno", "name", "username", "score", "is_alive",
    "team", "nation", "government", "government_name", "researching",
    "research_name", "gold", "love", "turns_alive", "is_ai",
)


def read_controller_snapshot(env: Any) -> Dict[str, Any]:
    """Read player and entity counts from the live Freeciv controller."""
    ctrl = getattr(getattr(env, "unwrapped", env), "civ_controller", None)
    if ctrl is None:
        return {}
    player_ctrl = getattr(ctrl, "player_ctrl", None)
    city_ctrl = getattr(ctrl, "city_ctrl", None)
    unit_ctrl = getattr(ctrl, "unit_ctrl", None)
    players = getattr(player_ctrl, "players", {}) or {}
    my_player_id = getattr(player_ctrl, "my_player_id", None)
    return {
        "my_player_id": my_player_id,
        "players": [
            _player_row(pid, rec, my_player_id)
            for pid, rec in sorted(players.items(), key=lambda item: item[0])
        ],
        "city_counts_by_owner": _owner_counts(getattr(city_ctrl, "cities", {}) or {}),
        "unit_counts_by_owner": _owner_counts(getattr(unit_ctrl, "units", {}) or {}),
    }


def summarize_growth_step(step: int,
                          observation: Any,
                          info: Mapping[str, Any],
                          team_snapshot: Mapping[str, Any],
                          action: Optional[Tuple[str, Any, str]],
                          reward: float,
                          controller: Optional[Mapping[str, Any]] = None
                          ) -> Dict[str, Any]:
    """Build one growth/interactions row from real env state."""
    controller = dict(controller or {})
    my_player_id = controller.get("my_player_id", info.get("my_player_id"))
    players = list(controller.get("players") or _players_from_obs(observation, my_player_id))
    city_counts = dict(controller.get("city_counts_by_owner") or _entity_counts(observation, "city"))
    unit_counts = dict(controller.get("unit_counts_by_owner") or _entity_counts(observation, "unit"))
    own_key = str(my_player_id)
    foreign_relations = team_snapshot.get("foreign_relations") or {}
    metrics = team_snapshot.get("metrics") or {}
    return {
        "step": step,
        "turn": _safe_int(info.get("turn"), default=0),
        "reward": _jsonable(reward),
        "action": list(action) if action is not None else None,
        "my_player_id": _jsonable(my_player_id),
        "player_count": len(players),
        "ai_count": _count_ai_players(players, my_player_id),
        "players": [_jsonable(p) for p in players],
        "own_city_count": int(city_counts.get(own_key, 0)),
        "known_city_count": sum(int(v) for v in city_counts.values()),
        "known_foreign_city_count": _foreign_count(city_counts, own_key),
        "own_unit_count": int(unit_counts.get(own_key, 0)),
        "known_unit_count": sum(int(v) for v in unit_counts.values()),
        "known_foreign_unit_count": _foreign_count(unit_counts, own_key),
        "city_counts_by_owner": _jsonable(city_counts),
        "unit_counts_by_owner": _jsonable(unit_counts),
        "goal": _jsonable(team_snapshot.get("goals") or {}),
        "latest_council": _jsonable(_last(team_snapshot.get("council") or [])),
        "foreign_relation_count": len(foreign_relations),
        "foreign_relations": _jsonable(foreign_relations),
        "source_counts": _metric_prefix(metrics, "source_action."),
        "role_counts": _metric_prefix(metrics, "role_action."),
        "recent_events": _jsonable(team_snapshot.get("events") or []),
    }


def build_growth_report(mode: str,
                        configured_civs: int,
                        records: Iterable[Mapping[str, Any]],
                        team_snapshot: Mapping[str, Any],
                        game_results: Mapping[str, Any],
                        done_reason: str,
                        scorelog: Optional[Mapping[str, Any]] = None,
                        trace_path: Optional[str] = None,
                        seed: Optional[int] = None) -> Dict[str, Any]:
    """Summarize multiciv growth and interaction evidence."""
    rows = [dict(r) for r in records]
    player_max = max((int(r.get("player_count", 0)) for r in rows), default=0)
    ai_max = max((int(r.get("ai_count", 0)) for r in rows), default=0)
    source_totals = dict(rows[-1].get("source_counts") or {}) if rows else {}
    role_totals = dict(rows[-1].get("role_counts") or {}) if rows else {}
    council_agendas = Counter()
    for council in team_snapshot.get("council") or []:
        if council.get("agenda_domain"):
            council_agendas[str(council["agenda_domain"])] += 1
    errors = []
    if player_max < configured_civs:
        errors.append(
            f"observed only {player_max} civilizations; expected at least {configured_civs}"
        )
    if configured_civs > 1 and ai_max < configured_civs - 1:
        errors.append(
            f"observed only {ai_max} AI civilizations; expected at least {configured_civs - 1}"
        )
    if not rows:
        errors.append("no growth records were collected")
    scorelog_summary = _scorelog_summary(scorelog or {})
    action_summary = _action_summary(rows)
    return {
        "type": "docker_multiciv_growth_report",
        "ok": not errors,
        "errors": errors,
        "mode": mode,
        "seed": seed,
        "configured_total_civilizations": configured_civs,
        "steps": len(rows),
        "turn_start": rows[0]["turn"] if rows else None,
        "turn_end": rows[-1]["turn"] if rows else None,
        "done_reason": done_reason,
        "observed_player_count_max": player_max,
        "observed_ai_count_max": ai_max,
        "first": rows[0] if rows else {},
        "last": rows[-1] if rows else {},
        "per_turn": _last_record_per_turn(rows),
        "interaction_summary": {
            "source_totals": source_totals,
            "role_totals": role_totals,
            "council_agendas": dict(council_agendas),
            "final_foreign_relation_count": (
                rows[-1].get("foreign_relation_count", 0) if rows else 0
            ),
        },
        "action_summary": action_summary,
        "team_snapshot": _jsonable(team_snapshot),
        "game_results": _jsonable(game_results),
        "scorelog_summary": scorelog_summary,
        "trace_path": trace_path,
    }


def run_live_multiciv(args: argparse.Namespace) -> Dict[str, Any]:
    """Run one live Docker scenario and write the report/trace artifacts."""
    from civrealm.configs import fc_args
    from civrealm.envs.freeciv_wrapper import LLMWrapper, PersistentCityProduction

    fc_args["username"] = args.username
    fc_args["multiplayer_game"] = True
    fc_args["aifill"] = args.civs
    fc_args["minp"] = 1
    fc_args["maxplayers"] = max(args.civs, args.maxplayers)
    fc_args["max_turns"] = args.max_turns
    fc_args["server_timeout"] = args.server_timeout
    fc_args["begin_turn_timeout"] = args.begin_turn_timeout
    fc_args["wait_for_timeout"] = args.wait_for_timeout
    if args.seed is not None:
        fc_args["debug.randomly_generate_seeds"] = False
        fc_args["debug.mapseed"] = args.seed
        fc_args["debug.gameseed"] = args.seed
        fc_args["debug.agentseed"] = args.seed
    if getattr(args, "fail_on_silent_fallback", False):
        expectations = expectations_for_mode(args.mode)
        if "llm" in expectations.get("expect_goal_sources", []):
            os.environ.setdefault("CIVTEAM_ASYNC_FIRST_PLAN_TIMEOUT", "120")

    started_at = time.monotonic()
    _init_jsonl(getattr(args, "heartbeat_out", None))
    _append_heartbeat(args, "env_make_start", 0, {}, started_at=started_at)
    env = gymnasium.make("civrealm/FreecivBase-v0", username=args.username)
    env = LLMWrapper(PersistentCityProduction(env))
    _append_heartbeat(args, "env_make_done", 0, {}, started_at=started_at)
    if getattr(args, "llm_every_step", False):
        os.environ["CIVTEAM_LLM_EVERY_STEP"] = "1"
    if getattr(args, "sync_strategist", False):
        os.environ["CIVTEAM_SYNC_STRATEGIST"] = "1"
    if getattr(args, "strategist_replan_every", None) is not None:
        os.environ["CIVTEAM_STRATEGIST_REPLAN_EVERY"] = str(args.strategist_replan_every)
    if getattr(args, "strategist_turn_cache", False):
        os.environ["CIVTEAM_STRATEGIST_TURN_CACHE"] = "1"
    if getattr(args, "llm_turn_cache", False):
        os.environ["CIVTEAM_STRATEGIST_TURN_CACHE"] = "1"
        os.environ["CIVTEAM_SCIENCE_TURN_CACHE"] = "1"
    team = build_team(args.mode)
    allowed_sources = _allowed_action_sources(args)
    if allowed_sources is not None:
        team.allowed_action_sources = allowed_sources
    if args.model_action_only:
        team.source_governance.mode = "model_only"
    else:
        team.source_governance.mode = args.source_policy
    thought_log = PublicThoughtLogWriter(
        args.thought_log_out,
        print_thoughts=args.print_thoughts,
    )
    llm_only_log = LLMOnlyLogWriter(args.llm_only_log_out)
    records: List[Dict[str, Any]] = []
    step = 0
    done_reason = "running"
    terminated = truncated = False
    game_results: Dict[str, Any] = {}
    scorelog: Dict[str, Any] = {}
    error: Optional[str] = None
    trace_cursor = 0
    _init_jsonl(args.trace_out)
    _init_jsonl(args.growth_trace_out)
    try:
        _append_heartbeat(args, "reset_start", step, {}, started_at=started_at)
        obs, info = env.reset(seed=args.seed, client_port=args.client_port)
        _append_heartbeat(args, "reset_done", step, info, started_at=started_at)
        records.append(_growth_record(step, obs, info, team, None, 0.0, env))
        _append_growth_jsonl(args, records[-1])
        done = False
        while not done:
            if args.max_steps is not None and step >= args.max_steps:
                done_reason = "max_steps"
                break
            _append_heartbeat(args, "act_start", step, info, started_at=started_at)
            action = team.act(obs, info)
            trace_cursor = _append_trace_delta(args, team, trace_cursor)
            _append_heartbeat(
                args, "act_done", step, info, action=action, started_at=started_at)
            _append_heartbeat(
                args, "step_start", step, info, action=action, started_at=started_at)
            obs, reward, terminated, truncated, info = env.step(action)
            _append_heartbeat(
                args, "step_done", step, info, action=action,
                extra={"reward": _jsonable(reward)}, started_at=started_at)
            if hasattr(team, "observe_reward"):
                _append_heartbeat(
                    args, "observe_reward_start", step, info,
                    action=action, started_at=started_at)
                team.observe_reward(reward, info)
                _append_heartbeat(
                    args, "observe_reward_done", step, info,
                    action=action, started_at=started_at)
            trace_cursor = _append_trace_delta(args, team, trace_cursor)
            step += 1
            records.append(_growth_record(step, obs, info, team, action, reward, env))
            _append_growth_jsonl(args, records[-1])
            thought_log.write_step(
                step=step,
                observation=obs,
                info=info or {},
                action=action,
                reward=reward,
                snapshot=team.snapshot(),
                growth_record=records[-1],
            )
            llm_only_log.write_step(snapshot=team.snapshot())
            if step % args.print_every == 0:
                latest = records[-1]
                print(
                    f"T{latest['turn']} step={step} reward={reward} "
                    f"players={latest['player_count']} ai={latest['ai_count']} "
                    f"cities={latest['city_counts_by_owner']} action={action}"
                , flush=True)
            done = bool(terminated or truncated)
            if done:
                done_reason = "terminated" if terminated else "truncated"
            elif _safe_int(info.get("turn"), default=0) >= args.max_turns:
                done_reason = "max_turns"
                break
        _append_heartbeat(args, "scorelog_start", step, info, started_at=started_at)
        scorelog = _safe_scorelog(env)
        _append_heartbeat(args, "scorelog_done", step, info, started_at=started_at)
        _append_heartbeat(args, "game_results_start", step, info, started_at=started_at)
        game_results = _safe_game_results(env)
        _append_heartbeat(args, "game_results_done", step, info, started_at=started_at)
    except Exception as exc:
        error = repr(exc)
        done_reason = f"error: {error}"
        trace_cursor = _append_trace_delta(args, team, trace_cursor)
        _append_heartbeat(
            args, "error", step, locals().get("info", {}),
            extra={"error": error}, started_at=started_at)
        scorelog = _safe_scorelog(env)
        game_results = _safe_game_results(env)
    finally:
        trace_cursor = _append_trace_delta(args, team, trace_cursor)
        close_info = locals().get("info", {})
        if error:
            _close_env_with_timeout(
                env,
                args,
                step,
                close_info,
                started_at=started_at,
            )
        else:
            _close_env_direct(env, args, step, close_info, started_at=started_at)
    summary = {
        "type": "summary",
        "mode": args.mode,
        "steps": step,
        "done_reason": done_reason,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "snapshot": team.snapshot(),
        "game_results": game_results,
    }
    if args.trace_out:
        write_trace_jsonl(args.trace_out, team.blackboard.interaction_trace, summary)
    report = build_growth_report(
        args.mode, args.civs, records, team.snapshot(), game_results,
        done_reason, scorelog=scorelog, trace_path=args.trace_out,
        seed=args.seed,
    )
    if getattr(args, "heartbeat_out", None):
        report["heartbeat_path"] = args.heartbeat_out
    if getattr(args, "fail_on_silent_fallback", False):
        trace_records = list(team.blackboard.interaction_trace) + [summary]
        validation_errors = _strict_fallback_errors(args.mode, trace_records)
        if validation_errors:
            report["ok"] = False
            report.setdefault("errors", []).extend(validation_errors)
    if error:
        report["ok"] = False
        report.setdefault("errors", []).append(error)
    _write_json(args.out, report)
    if getattr(args, "fail_on_silent_fallback", False) and report.get("errors"):
        raise RuntimeError("; ".join(str(item) for item in report["errors"]))
    if error:
        raise RuntimeError(error)
    return report


def _strict_fallback_errors(mode: str,
                            trace_records: Iterable[Mapping[str, Any]]) -> List[str]:
    """Return strict model-ownership errors for live benchmark runs."""
    records = list(trace_records)
    errors: List[str] = []
    try:
        validate_trace_records(records, **expectations_for_mode(mode))
    except AssertionError as exc:
        errors.append(str(exc))
    fallback = audit_fallback_policy(records, mode)
    if not fallback.get("ok"):
        errors.extend(str(error) for error in fallback.get("errors") or [])
    return errors


def _close_env_with_timeout(env: Any,
                            args: argparse.Namespace,
                            step: int,
                            info: Mapping[str, Any],
                            *,
                            started_at: float) -> None:
    """Close Freeciv without letting teardown hide the actual failure."""
    timeout = float(getattr(args, "close_timeout", 30) or 30)
    result: Dict[str, Any] = {}

    def target() -> None:
        try:
            env.close()
        except Exception as exc:  # pragma: no cover - close diagnostics only
            result["error"] = repr(exc)

    _append_heartbeat(args, "close_start", step, info, started_at=started_at)
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=max(0.1, timeout))
    if thread.is_alive():
        _append_heartbeat(
            args,
            "close_timeout",
            step,
            info,
            extra={"timeout_sec": timeout},
            started_at=started_at,
        )
        return
    if result.get("error"):
        _append_heartbeat(
            args,
            "close_error",
            step,
            info,
            extra={"error": result["error"]},
            started_at=started_at,
        )
        return
    _append_heartbeat(args, "close_done", step, info, started_at=started_at)


def _close_env_direct(env: Any,
                      args: argparse.Namespace,
                      step: int,
                      info: Mapping[str, Any],
                      *,
                      started_at: float) -> None:
    """Close on the main thread for successful runs; Freeciv uses event loops."""
    try:
        _append_heartbeat(args, "close_start", step, info, started_at=started_at)
        env.close()
        _append_heartbeat(args, "close_done", step, info, started_at=started_at)
    except Exception as exc:
        _append_heartbeat(
            args,
            "close_error",
            step,
            info,
            extra={"error": repr(exc)},
            started_at=started_at,
        )


def _growth_record(step, obs, info, team, action, reward, env):
    return summarize_growth_step(
        step, obs, info or {}, team.snapshot(), action, reward,
        read_controller_snapshot(env),
    )


def compact_growth_record(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a small growth row suitable for long-running JSONL traces."""
    return {
        "step": row.get("step"),
        "turn": row.get("turn"),
        "reward": row.get("reward"),
        "action": row.get("action"),
        "wonders": row.get("wonders", row.get("wonder_count", 0)),
        "wonder_count": row.get("wonder_count", row.get("wonders", 0)),
        "my_player_id": row.get("my_player_id"),
        "player_count": row.get("player_count"),
        "ai_count": row.get("ai_count"),
        "own_city_count": row.get("own_city_count"),
        "own_unit_count": row.get("own_unit_count"),
        "known_foreign_city_count": row.get("known_foreign_city_count"),
        "known_foreign_unit_count": row.get("known_foreign_unit_count"),
        "city_counts_by_owner": row.get("city_counts_by_owner") or {},
        "unit_counts_by_owner": row.get("unit_counts_by_owner") or {},
        "source_counts": row.get("source_counts") or {},
        "role_counts": row.get("role_counts") or {},
        "goal": {
            key: (row.get("goal") or {}).get(key)
            for key in ("expansion", "military", "tech", "diplomacy")
        },
        "latest_agenda": (
            ((row.get("latest_council") or {}).get("agenda_domain"))
            if isinstance(row.get("latest_council"), Mapping) else None
        ),
    }


def _safe_game_results(env: Any) -> Dict[str, Any]:
    try:
        target = getattr(env, "unwrapped", env)
        return target.get_game_results()
    except Exception as exc:
        return {"error": repr(exc)}


def _allowed_action_sources(args: argparse.Namespace) -> Optional[set[str]]:
    sources = set()
    if getattr(args, "model_action_only", False):
        sources.update({DecisionSource.LLM, DecisionSource.TENSOR_POLICY})
    for item in getattr(args, "allow_action_source", None) or []:
        sources.update(part.strip() for part in str(item).split(",") if part.strip())
    return sources or None


def _safe_scorelog(env: Any) -> Dict[str, Any]:
    try:
        target = getattr(env, "unwrapped", env)
        players, tags, turns, evaluations = target.evaluate_game()
        return {
            "players": players or {},
            "tags": tags or {},
            "turns": turns or {},
            "evaluations": evaluations or {},
        }
    except Exception as exc:
        return {"error": repr(exc)}


def _player_row(pid: Any, rec: Mapping[str, Any], my_player_id: Any) -> Dict[str, Any]:
    row = {
        field: _compact_player_value(field, rec.get(field))
        for field in PLAYER_FIELDS
        if field in rec
    }
    row["player_id"] = rec.get("playerno", rec.get("player_id", pid))
    row["is_me"] = _same_id(row["player_id"], my_player_id)
    row["is_ai"] = _is_ai_player(rec)
    return row


def _compact_player_value(field: str, value: Any) -> Any:
    if field == "love" and hasattr(value, "__len__") and not isinstance(value, str):
        try:
            return {"kind": "vector", "length": len(value)}
        except Exception:
            return "vector"
    return value


def _players_from_obs(obs: Any, my_player_id: Any) -> List[Dict[str, Any]]:
    players: Dict[str, Dict[str, Any]] = {}
    raw = obs if isinstance(obs, Mapping) else {}
    player_section = raw.get("player") or {}
    if _is_entity_mapping(player_section):
        for pid, rec in player_section.items():
            players[str(pid)] = _player_row(pid, rec, my_player_id)
    elif isinstance(player_section, Mapping):
        pid = player_section.get("player_id", my_player_id)
        players[str(pid)] = _player_row(pid, player_section, my_player_id)
    for pid, rec in (raw.get("others_player") or {}).items():
        if isinstance(rec, Mapping):
            players[str(pid)] = _player_row(pid, rec, my_player_id)
    return list(players.values())


def _entity_counts(obs: Any, field: str) -> Dict[str, int]:
    raw = obs if isinstance(obs, Mapping) else {}
    counts: Counter[str] = Counter()
    for section_name in (field, f"others_{field}"):
        for rec in (raw.get(section_name) or {}).values():
            if isinstance(rec, Mapping) and "owner" in rec:
                counts[str(rec["owner"])] += 1
    return dict(counts)


def _owner_counts(records: Mapping[Any, Mapping[str, Any]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for rec in records.values():
        if isinstance(rec, Mapping) and "owner" in rec:
            counts[str(rec["owner"])] += 1
    return dict(counts)


def _count_ai_players(players: Iterable[Mapping[str, Any]], my_player_id: Any) -> int:
    rows = list(players)
    explicit = [p for p in rows if p.get("is_ai") is not None]
    if explicit:
        return sum(1 for p in rows if bool(p.get("is_ai")))
    return sum(1 for p in rows if not _same_id(p.get("player_id"), my_player_id))


def _is_ai_player(rec: Mapping[str, Any]) -> Optional[bool]:
    flags = rec.get("flags")
    if flags is None:
        return rec.get("is_ai") if "is_ai" in rec else None
    try:
        from civrealm.freeciv.players import player_const

        return bool(flags[player_const.PLRF_AI])
    except Exception:
        return None


def _last_record_per_turn(rows: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    latest: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        latest[int(row.get("turn", 0))] = dict(row)
    return [latest[k] for k in sorted(latest)]


def _action_summary(rows: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """Summarize env-action tempo, excluding the reset row at step 0."""
    acted_rows = [
        row for row in rows
        if _safe_int(row.get("step"), default=0) > 0
    ]
    null_steps: List[int] = []
    advance_turn_null_steps: List[int] = []
    idle_null_steps: List[int] = []
    previous_turn: Optional[int] = None
    for row in acted_rows:
        step = _safe_int(row.get("step"), default=0)
        turn = _safe_int(row.get("turn"), default=previous_turn or 0)
        if row.get("action") is None:
            null_steps.append(step)
            if previous_turn is not None and turn > previous_turn:
                advance_turn_null_steps.append(step)
            else:
                idle_null_steps.append(step)
        previous_turn = turn
    total = len(acted_rows)
    selected = total - len(null_steps)
    null_rate = (len(null_steps) / total) if total else 0.0
    idle_rate = (len(idle_null_steps) / total) if total else 0.0
    return {
        "env_steps": total,
        "selected_actions": selected,
        "null_actions": len(null_steps),
        "null_action_rate": round(null_rate, 4),
        "turn_boundary_null_actions": len(advance_turn_null_steps),
        "idle_null_actions": len(idle_null_steps),
        "idle_null_action_rate": round(idle_rate, 4),
        "null_action_steps_sample": null_steps[:12],
        "idle_null_action_steps_sample": idle_null_steps[:12],
    }


def _metric_prefix(metrics: Mapping[str, Any], prefix: str) -> Dict[str, float]:
    return {
        key[len(prefix):]: float(value)
        for key, value in metrics.items()
        if key.startswith(prefix)
    }


def _foreign_count(counts: Mapping[str, int], own_key: str) -> int:
    return sum(int(v) for k, v in counts.items() if str(k) != own_key)


def _scorelog_summary(scorelog: Mapping[str, Any]) -> Dict[str, Any]:
    if not scorelog or scorelog.get("error"):
        return {"available": False, "error": scorelog.get("error") if scorelog else None}
    players = scorelog.get("players") or {}
    evaluations = scorelog.get("evaluations") or {}
    turns = scorelog.get("turns") or {}
    rows = []
    for player_id, player in sorted(players.items(), key=lambda item: int(item[0])):
        rows.append({
            "player_id": int(player_id),
            "name": player.get("name"),
            "start_turn": player.get("start_turn"),
            "score": _series_edge(evaluations, "score", player_id, turns),
            "cities": _series_edge(evaluations, "cities", player_id, turns),
            "population": _series_edge(evaluations, "population", player_id, turns),
            "military_units": _series_edge(evaluations, "military_units", player_id, turns),
            "gold": _series_edge(evaluations, "gold", player_id, turns),
            "wonders": _series_edge(evaluations, "wonders", player_id, turns),
        })
    return {
        "available": True,
        "player_count": len(rows),
        "players": rows,
        "turns_recorded": len(scorelog.get("turns") or {}),
    }


def _series_edge(evaluations: Mapping[str, Any],
                 tag: str,
                 player_id: Any,
                 turns: Mapping[str, Any] | Mapping[int, Any] | None = None) -> Dict[str, Any]:
    series_by_player = evaluations.get(tag) or {}
    series = series_by_player.get(player_id)
    if series is None:
        series = series_by_player.get(str(player_id))
    if not series:
        return {
            "first": None,
            "last": None,
            "delta": None,
            "first_positive_turn": None,
        }
    first_positive_index = _first_positive_index(series)
    return {
        "first": series[0],
        "last": series[-1],
        "delta": series[-1] - series[0],
        "first_positive_turn": _turn_for_series_index(turns or {}, first_positive_index),
    }


def _first_positive_index(series: List[Any]) -> Optional[int]:
    for idx, value in enumerate(series):
        try:
            if float(value) > 0:
                return idx
        except (TypeError, ValueError):
            continue
    return None


def _turn_for_series_index(turns: Mapping[str, Any] | Mapping[int, Any], index: Optional[int]) -> Optional[int]:
    if index is None:
        return None
    keys = []
    for key in turns:
        try:
            keys.append(int(key))
        except (TypeError, ValueError):
            continue
    keys.sort()
    if index < len(keys):
        return keys[index]
    return index + 1


def _is_entity_mapping(section: Any) -> bool:
    return (
        isinstance(section, Mapping)
        and bool(section)
        and all(isinstance(value, Mapping) for value in section.values())
    )


def _last(rows: List[Any]) -> Any:
    return rows[-1] if rows else {}


def _same_id(left: Any, right: Any) -> bool:
    try:
        return int(left) == int(right)
    except (TypeError, ValueError):
        return str(left) == str(right)


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:
        pass
    try:
        from BitVector import BitVector

        if isinstance(value, BitVector):
            return value.get_bitvector_in_ascii()
    except Exception:
        pass
    return value


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _init_jsonl(path: Optional[str]) -> None:
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")


def _append_jsonl(path: Optional[str], payload: Mapping[str, Any]) -> None:
    if not path:
        return
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str) + "\n")


def _append_growth_jsonl(args: argparse.Namespace, row: Mapping[str, Any]) -> None:
    payload = compact_growth_record(row) if getattr(args, "compact_growth_trace", False) else row
    _append_jsonl(args.growth_trace_out, payload)


def _append_trace_delta(args: argparse.Namespace, team: Any, cursor: int) -> int:
    """Flush new interaction records so timeout-killed runs stay diagnosable."""
    path = getattr(args, "trace_out", None)
    if not path:
        return cursor
    records = list(getattr(team.blackboard, "interaction_trace", []) or [])
    for record in records[cursor:]:
        _append_jsonl(path, record)
    return len(records)


def _append_heartbeat(args: argparse.Namespace,
                      event: str,
                      step: int,
                      info: Mapping[str, Any],
                      *,
                      action: Optional[Tuple[str, Any, str]] = None,
                      extra: Optional[Mapping[str, Any]] = None,
                      started_at: Optional[float] = None) -> None:
    path = getattr(args, "heartbeat_out", None)
    if not path:
        return
    payload = {
        "event": event,
        "step": int(step),
        "turn": _safe_int((info or {}).get("turn"), default=0),
        "elapsed_sec": round(time.monotonic() - (started_at or time.monotonic()), 4),
        "mode": getattr(args, "mode", ""),
        "seed": getattr(args, "seed", None),
        "username": getattr(args, "username", ""),
        "client_port": getattr(args, "client_port", None),
        "checkpoint": os.environ.get("CIVTEAM_BC_EXECUTOR_CKPT", ""),
    }
    if action is not None:
        payload["action"] = list(action)
    if extra:
        payload.update(_jsonable(dict(extra)))
    _append_jsonl(path, payload)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="heuristic")
    ap.add_argument("--civs", type=int, default=4,
                    help="target total civilizations: CivTeam plus Freeciv AI fill")
    ap.add_argument("--maxplayers", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--client-port", type=int, default=None)
    ap.add_argument("--username", default="civteamdock")
    ap.add_argument("--seed", type=int, default=None,
                    help="fixed map/game/agent seed for comparable benchmark runs")
    ap.add_argument("--print-every", type=int, default=25)
    ap.add_argument("--server-timeout", type=int, default=30)
    ap.add_argument("--begin-turn-timeout", type=int, default=45)
    ap.add_argument("--wait-for-timeout", type=int, default=45)
    ap.add_argument("--close-timeout", type=float, default=30)
    ap.add_argument("--model-action-only", action="store_true",
                    help="filter env actions to llm/tensor_policy sources")
    ap.add_argument("--fail-on-silent-fallback", action="store_true",
                    help="fail if model-backed modes silently fall back to heuristic/invalid sources")
    ap.add_argument("--source-policy", default="bootstrap",
                    choices=["bootstrap", "prefer_model", "model_only"],
                    help="orchestrator source governance policy")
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
    ap.add_argument("--allow-action-source", action="append", default=None,
                    help="comma-separated or repeated source labels allowed to act")
    ap.add_argument("--trace-out", default="traces/runs/live_multiciv/docker_multiciv_4civ_actions.jsonl")
    ap.add_argument("--growth-trace-out", default=None)
    ap.add_argument("--compact-growth-trace", action="store_true",
                    help="write compact per-step growth JSONL rows for long benchmarks")
    ap.add_argument("--thought-log-out", default=None,
                    help="write natural-language public orchestrator thoughts as JSONL")
    ap.add_argument("--llm-only-log-out", default=None,
                    help="write only sanitized LLM-generated outputs as JSONL")
    ap.add_argument("--heartbeat-out", default=None,
                    help="write phase breadcrumbs for diagnosing live hangs")
    ap.add_argument("--print-thoughts", action="store_true",
                    help="print public thought summaries while the run executes")
    ap.add_argument("--out", default="traces/runs/live_multiciv/docker_multiciv_4civ_growth.json")
    args = ap.parse_args()
    report = run_live_multiciv(args)
    print(json.dumps({
        "ok": report["ok"],
        "errors": report["errors"],
        "turn_end": report["turn_end"],
        "observed_player_count_max": report["observed_player_count_max"],
        "observed_ai_count_max": report["observed_ai_count_max"],
        "out": args.out,
        "trace_out": args.trace_out,
    }, indent=2))


if __name__ == "__main__":
    main()
