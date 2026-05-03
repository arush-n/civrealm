from civrealm.civ_team.validation.fallback_policy import audit_fallback_policy


def _action(role, source, ctrl_type="city", action_name="produce Settlers"):
    return {
        "type": "action",
        "turn": 1,
        "role": role,
        "source": source,
        "action": {
            "ctrl_type": ctrl_type,
            "actor_id": 1,
            "action_name": action_name,
        },
        "action_tuple": [ctrl_type, 1, action_name],
        "legal_actions": [action_name],
        "goal": {
            "expansion": 0.4,
            "military": 0.2,
            "tech": 0.2,
            "diplomacy": 0.2,
        },
    }


def _summary(metrics):
    return {
        "type": "summary",
        "snapshot": {"metrics": metrics},
        "game_results": {},
    }


def test_hybrid_fallback_policy_accepts_brain_and_tensor_owned_roles():
    records = [
        _action("governor", "tensor_policy"),
        _action("engineer", "tensor_policy", "unit", "build road"),
        _action("military", "tensor_policy", "unit", "sentry"),
        _summary({"goal_source.llm": 1.0}),
    ]

    report = audit_fallback_policy(records, "hybrid")

    assert report["ok"] is True


def test_hybrid_fallback_policy_rejects_engineer_falling_back_to_heuristic():
    records = [
        _action("engineer", "heuristic", "unit", "build road"),
        _summary({"goal_source.llm": 1.0}),
    ]

    report = audit_fallback_policy(records, "hybrid")

    assert report["ok"] is False
    assert any("engineer" in error for error in report["errors"])


def test_hybrid_fallback_policy_rejects_heuristic_goal_fallback():
    records = [
        _action("governor", "tensor_policy"),
        _summary({"goal_source.llm": 1.0, "goal_source.heuristic": 1.0}),
    ]

    report = audit_fallback_policy(records, "hybrid")

    assert report["ok"] is False
    assert "heuristic goal fallback" in report["errors"][0]


def test_hybrid_fallback_policy_rejects_tensor_role_falling_back_to_heuristic():
    records = [
        _action("governor", "heuristic"),
        _summary({"goal_source.llm": 1.0}),
    ]

    report = audit_fallback_policy(records, "hybrid")

    assert report["ok"] is False
    assert any("governor" in error for error in report["errors"])


def test_ollama_full_rejects_llm_actor_falling_back_to_heuristic():
    records = [
        _action("science", "heuristic", "tech", "research tech Pottery 63"),
        _summary({"goal_source.llm": 1.0}),
    ]

    report = audit_fallback_policy(records, "ollama_full")

    assert report["ok"] is False
    assert any("science" in error for error in report["errors"])
