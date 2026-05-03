from pathlib import Path

import gymnasium

from civrealm.freeciv.turn_manager import TurnManager


class FakeController:
    action_space = gymnasium.spaces.Discrete(1)


def test_llm_wrapper_reset_forwards_seed_options_and_kwargs_without_static_port():
    repo = Path(__file__).resolve().parents[2]
    text = (
        repo / "src/civrealm/envs/freeciv_wrapper/llm_wrapper.py"
    ).read_text(encoding="utf-8")

    assert "self.env.reset(" in text
    assert "seed=seed" in text
    assert "options=options" in text
    assert "**kwargs" in text
    assert "env.reset()" not in text


def test_turn_manager_action_space_handles_initialized_turn_controllers():
    manager = TurnManager(port=6001)
    manager._turn_ctrls = {
        "player": FakeController(),
        "tech": FakeController(),
    }

    space = manager.action_space

    assert "player" in space.spaces
    assert "tech" in space.spaces
    assert "unit" in space.spaces
