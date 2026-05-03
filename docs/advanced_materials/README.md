# Advanced Materials

This directory contains CivRealm reference material and implementation notes.

- Root-level files document upstream CivRealm concepts such as full-game action
  surfaces, minigames, tensor agents, LLM agents, and parallel training.
- `civ_team/` contains the project-specific multiagent government/tensor
  architecture, runtime contracts, strategy notes, training plans, and
  validation reports.
- `game_setting_tables/` contains CSV setting references used by the upstream
  docs.

Do not add new CivTeam long-form docs at this root level. Put them under the
appropriate `civ_team/<boundary>/` folder instead.
