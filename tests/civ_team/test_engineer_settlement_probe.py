from civrealm.civ_team.validation import engineer_settlement_probe as probe


class _FakeScores:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class _FakeModel:
    def score_candidates(self, command, role, ctrl_type, actor_id, legal, actor_context=None):
        preferred = {
            ("build city", "move North", "plant", "fortify"): "build city",
            ("move NorthWest", "move South", "plant", "fortify"): "move NorthWest",
            ("move East", "build road", "plant", "fortify"): "move East",
            ("build road", "irrigation", "move North", "plant"): "build road",
        }[tuple(legal)]
        return _FakeScores([1.0 if action == preferred else 0.0 for action in legal])


def test_engineer_settlement_probe_scores_controlled_surfaces(monkeypatch):
    monkeypatch.setattr(probe, "_load_model", lambda _path: _FakeModel())

    report = probe.probe_engineer_settlement(["fake.pt"])

    assert report["ok"] is True
    assert report["candidate_ok"] is True
    assert all(row["passed"] for row in report["rows"][0]["scenarios"])
