"""Run one civ controlled by the multiagent team (Strategist + role agents).

Mirrors random_game.py. Uses LLMWrapper so info['llm_info'] is populated for
the strategist/diplomat heuristics.
"""
import json

import civrealm  # noqa: F401  (registers envs)
import gymnasium

from civrealm.configs import fc_args
from civrealm.envs.freeciv_wrapper import LLMWrapper
from civrealm.freeciv.utils.freeciv_logging import fc_logger
from civrealm.multiagent import CivTeam


def main():
    env = gymnasium.make("civrealm/FreecivBase-v0")
    env = LLMWrapper(env)
    team = CivTeam(strategist_replan_every=5)

    observations, info = env.reset(client_port=fc_args["client_port"])
    done = False
    step = 0
    while not done:
        try:
            action = team.act(observations, info)
            observations, reward, terminated, truncated, info = env.step(action)
            if step % 5 == 0:
                snap = team.snapshot()
                print(f"T{snap['turn']} goals={snap['goals']}")
            print(
                f"Step {step} turn {info.get('turn')} reward {reward} "
                f"action {action}"
            )
            step += 1
            done = terminated or truncated
        except Exception as exc:
            fc_logger.error(repr(exc))
            raise

    env.close()
    print("Final team snapshot:")
    print(json.dumps(team.snapshot(), indent=2, default=str))
    print("Game results:", env.get_game_results())


if __name__ == "__main__":
    main()
