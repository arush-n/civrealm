# Extracted Freeciv Slice Environments

These files are tiny offline environments extracted from live CivTeam Freeciv
traces. They are not toy action names: each slice preserves the real
`(ctrl_type, actor_id, action_name)` surface and legal action list that Freeciv
exposed during a live run.

Use them when we want fast, targeted validation without Docker:

```powershell
python -m civrealm.civ_team.envs.extracted_freeciv `
  --trace traces\long_hybrid_civ_behavior_fixed_12t.jsonl `
  --out proof_of_concepts\extracted_freeciv\core_civ_24.json `
  --category settlement --category infrastructure --category city_growth `
  --category research --category economy_policy --category diplomacy `
  --category defense --per-category 4 --max-slices 24
```

What these prove:

- Roles can consume Freeciv-shaped `obs/info/available_actions` offline.
- Env-facing actions remain exact legal Freeciv tuples.
- Targeted slices can isolate city production, diplomacy, research, or unit
  movement without waiting for a full live game to expose them.

What they do not prove:

- They do not simulate map physics or opponent transitions.
- They are boundary and policy-interface tests, not replacements for live
  Freeciv smoke tests.
