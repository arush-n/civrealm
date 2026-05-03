"""CLI wrapper for role PPO curriculum training and soak diagnostics."""
from __future__ import annotations

import argparse

from civrealm.civ_team.envs import default_curriculum
from civrealm.civ_team.train.curriculum_runner import run_curriculum
from civrealm.civ_team.train.curriculum_soak import (
    bounded_curriculum,
    diagnostic_custom_curriculum,
    jsonl_event_logger,
)
from civrealm.civ_team.train.ppo import PPOConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="governor")
    ap.add_argument("--checkpoint-dir", default="ckpts/civ_team")
    ap.add_argument("--goal-shaping-coef", type=float, default=0.0)
    ap.add_argument("--goal-shaping-max-abs", type=float, default=1.0)
    ap.add_argument("--rollouts-per-update", type=int, default=1)
    ap.add_argument("--source-policy", default="prefer_model")
    ap.add_argument("--max-stages", type=int, default=0,
                    help="Limit stages for soak tests; 0 keeps the full curriculum.")
    ap.add_argument("--episodes", type=int, default=0,
                    help="Override episodes per stage for bounded PPO soak tests.")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="Override max env steps per rollout for bounded PPO soak tests.")
    ap.add_argument("--metrics-out", default="",
                    help="Append per-update metrics as JSONL.")
    ap.add_argument("--custom-minigame", default="",
                    help="Run one custom minigame stage instead of the default curriculum.")
    ap.add_argument("--client-port", type=int, default=0,
                    help="Override Freeciv client port for live RoleMinitaskEnv runs.")
    ap.add_argument("--reset-retries", type=int, default=3,
                    help="RoleMinitaskEnv reset attempts per rollout.")
    ap.add_argument("--reset-backoff-seconds", type=float, default=0.0,
                    help="Sleep between failed RoleMinitaskEnv reset attempts.")
    ap.add_argument("--rollout-cooldown-seconds", type=float, default=0.0,
                    help="Sleep after closing a rollout before starting the next one.")
    ap.add_argument("--server-timeout", type=float, default=0.0,
                    help="Per-env Freeciv server watchdog timeout; 0 keeps config default.")
    ap.add_argument("--begin-turn-timeout", type=float, default=0.0,
                    help="Per-env Freeciv begin-turn watchdog timeout; 0 keeps config default.")
    ap.add_argument("--wait-for-timeout", type=float, default=0.0,
                    help="Per-env Freeciv packet wait timeout; 0 keeps config default.")
    ap.add_argument("--continue-on-rollout-error", action="store_true",
                    help="Keep usable rollouts when one live reset/step fails.")
    args = ap.parse_args()

    event_log = jsonl_event_logger(args.metrics_out) if args.metrics_out else None

    if args.custom_minigame:
        curriculum = diagnostic_custom_curriculum(
            args.role,
            args.custom_minigame,
            episodes=args.episodes or 4,
            max_steps=args.max_steps or 32,
        )
    else:
        curriculum = bounded_curriculum(
            default_curriculum(args.role),
            max_stages=args.max_stages,
            episodes=args.episodes,
            max_steps=args.max_steps,
        )

    reports = run_curriculum(
        args.role,
        curriculum=curriculum,
        ppo_config=PPOConfig(
            goal_shaping_coef=args.goal_shaping_coef,
            goal_shaping_max_abs=args.goal_shaping_max_abs,
        ),
        checkpoint_dir=args.checkpoint_dir,
        rollouts_per_update=args.rollouts_per_update,
        source_policy=args.source_policy,
        client_port=args.client_port or None,
        reset_retries=args.reset_retries,
        reset_backoff_seconds=args.reset_backoff_seconds,
        rollout_cooldown_seconds=args.rollout_cooldown_seconds,
        freeciv_timeouts=_freeciv_timeouts(args),
        continue_on_rollout_error=args.continue_on_rollout_error,
        on_event=_event_printer(event_log),
    )
    for report in reports:
        print(f"stage={report.stage_name} eps={report.episodes} "
              f"R={report.mean_reward:.3f} advanced={report.advanced}")


def _event_printer(event_log):
    def _print_event(m: dict) -> None:
        event = m.get("event")
        if event in {
            "rollout_start",
            "rollout_done",
            "rollout_error",
            "rollout_close_error",
        }:
            surface = m.get("surface") or {}
            print(
                f"[{m.get('stage')}] {event} ep={m.get('episode')} "
                f"rollout={m.get('rollout_index')} "
                f"surface={surface.get('custom_id') or surface.get('minitask_type') or surface.get('type')} "
                f"steps={m.get('steps', '-')} "
                f"error={m.get('error_type', '')}")
            if event_log:
                event_log(m)
            return
        print(
            f"[{m.get('stage')}] ep={m.get('episode')} R={m.get('mean_reward', 0):.2f} "
            f"KL={m.get('kl', 0):.3f} early={int(m.get('early_stop', 0))} "
            f"group={m.get('mean_group_size', 0):.2f} "
            f"steps={m.get('steps', 0)} fires={m.get('recorder_fires', 0):.0f} "
            f"env={m.get('env_steps', 0):.0f} ent={m.get('entropy', 0):.3f} "
            f"skip={m.get('skipped_no_policy_steps', 0):.0f} "
            f"errors={m.get('rollout_errors', 0)}")
        if event_log:
            event_log(m)
    return _print_event


def _freeciv_timeouts(args) -> dict:
    timeouts = {}
    if args.server_timeout > 0:
        timeouts["server_timeout"] = args.server_timeout
    if args.begin_turn_timeout > 0:
        timeouts["begin_turn_timeout"] = args.begin_turn_timeout
    if args.wait_for_timeout > 0:
        timeouts["wait_for_timeout"] = args.wait_for_timeout
    return timeouts


if __name__ == "__main__":
    main()
