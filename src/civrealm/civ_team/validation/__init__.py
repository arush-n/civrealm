"""Validation suites that turn CivTeam traces into falsifiable proof reports.

Exports are lazy on purpose: several validation modules have CLI entrypoints,
and eager imports trigger runpy warnings when they are executed with
``python -m civrealm.civ_team.validation.<module>``.
"""

__all__ = [
    "run_arena_proofs",
    "run_extracted_slice_proof",
    "run_full_proof_suite",
    "run_trace_proof",
    "run_diverse_e2e_report",
    "run_live_trace_matrix",
    "run_mode_trace_audit",
    "ArenaLeagueConfig",
    "run_arena_population_league",
    "PersonaDivergenceConfig",
    "run_persona_divergence",
]


def __getattr__(name):
    if name in {
        "run_arena_proofs",
        "run_extracted_slice_proof",
        "run_full_proof_suite",
        "run_trace_proof",
    }:
        from civrealm.civ_team.validation import proof_suite

        return getattr(proof_suite, name)
    if name in {
        "run_diverse_e2e_report",
        "run_live_trace_matrix",
        "run_mode_trace_audit",
    }:
        from civrealm.civ_team.validation import e2e_matrix

        return getattr(e2e_matrix, name)
    if name in {"ArenaLeagueConfig", "run_arena_population_league"}:
        from civrealm.civ_team.validation import arena_population

        return getattr(arena_population, name)
    if name in {"PersonaDivergenceConfig", "run_persona_divergence"}:
        from civrealm.civ_team.validation import persona_divergence

        return getattr(persona_divergence, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
