"""Single-game demo of CivTeam.

Examples:
    python -m civrealm.civ_team.run_team --mode heuristic
    python -m civrealm.civ_team.run_team --mode ollama
    python -m civrealm.civ_team.run_team --mode hybrid
"""
import argparse
import json

import civrealm  # noqa: F401
import gymnasium

from civrealm.configs import fc_args
from civrealm.envs.freeciv_wrapper import LLMWrapper
from civrealm.freeciv.utils.freeciv_logging import fc_logger

from civrealm.civ_team import CivTeam
from civrealm.civ_team.benchmarks.scenarios import SCENARIOS


def build_team(mode: str) -> CivTeam:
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
    args = ap.parse_args()

    env = gymnasium.make("civrealm/FreecivBase-v0")
    env = LLMWrapper(env)
    team = build_team(args.mode)

    obs, info = env.reset(client_port=fc_args["client_port"])
    done = False
    step = 0
    while not done:
        try:
            action = team.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            if step % args.print_every == 0:
                snap = team.snapshot()
                print(f"T{snap['turn']} reward={reward} "
                      f"goals={snap['goals']}  action={action}")
            step += 1
            done = terminated or truncated
        except Exception as exc:
            fc_logger.error(repr(exc))
            raise
    env.close()
    print("Final snapshot:")
    print(json.dumps(team.snapshot(), indent=2, default=str))
    print("Game results:", env.get_game_results())


if __name__ == "__main__":
    main()
