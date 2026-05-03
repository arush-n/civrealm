import json

from civrealm.civ_team.validation.llm_optimization_profile import (
    profile_plan,
    summarize_reports,
    write_markdown,
)


def _write_report(tmp_path, name, metrics, *, city_count=3, act_sec=1.0):
    heartbeat = tmp_path / f"{name}_heartbeat.jsonl"
    heartbeat.write_text(
        json.dumps({"event": "act_start", "step": 1, "elapsed_sec": 2.0}) + "\n"
        + json.dumps({"event": "act_done", "step": 1, "elapsed_sec": 2.0 + act_sec}) + "\n",
        encoding="utf-8",
    )
    report = tmp_path / f"{name}.json"
    report.write_text(json.dumps({
        "ok": True,
        "last": {"own_city_count": city_count},
        "team_snapshot": {"metrics": metrics},
        "heartbeat_path": str(heartbeat),
    }), encoding="utf-8")
    return {"name": name, "group": name.split("_")[0], "report": str(report)}


def test_llm_optimization_profile_summarizes_decision_table(tmp_path):
    plan = [
        _write_report(tmp_path, "cache_baseline_50t", {
            "llm.call.strategist": 10,
            "llm.cache.hit.strategist": 8,
            "llm.cache.miss.strategist": 12,
            "llm.cache.skip.repair.strategist": 1,
        }),
        _write_report(tmp_path, "parallel_off_25t", {}, act_sec=2.0),
        _write_report(tmp_path, "parallel_on_25t", {}, act_sec=1.0),
        _write_report(tmp_path, "structured_off_25t", {
            "llm.retry.strategist.contract": 10,
        }, act_sec=1.0),
        _write_report(tmp_path, "structured_on_25t", {
            "llm.retry.strategist.contract": 1,
        }, act_sec=1.05),
        _write_report(tmp_path, "fewshot_off_25t", {
            "llm.retry.strategist.contract": 3,
        }, city_count=2),
        _write_report(tmp_path, "fewshot_on_25t", {
            "llm.retry.strategist.contract": 1,
        }, city_count=3),
    ]

    rows = summarize_reports(plan)
    out = write_markdown(rows, str(tmp_path / "llm_opts.md"))
    text = (tmp_path / "llm_opts.md").read_text(encoding="utf-8")

    assert out.endswith("llm_opts.md")
    assert len(rows) == 7
    assert "A1 strategist cache" in text
    assert "A2 parallel subagents" in text
    assert "flip default on" in text
    assert "keep bank" in text


def test_llm_optimization_profile_plan_points_at_profiling_artifacts():
    plan = profile_plan("traces/profiling", seed=123)
    names = {row["name"] for row in plan}

    assert "cache_baseline_50t" in names
    assert "parallel_on_25t" in names
    assert "fewshot_off_25t" in names
    assert all("traces" in row["report"] and "profiling" in row["report"] for row in plan)
