# Controlled Workflow Scenarios

These specs test how the full CivTeam architecture reacts to set-piece
conditions without hardcoding exact action sequences.

The runner loads `workflow_specs.json`, lets the configured agents act, and
checks doctrine-level invariants:

- every civ exercises the expected role graph;
- scenario events move in the expected direction;
- extracted Freeciv slices keep legal env tuple round-trips;
- source counts and legal rates stay visible.

Run:

```powershell
python -m civrealm.civ_team.validation.workflow_scenarios `
  --spec proof_of_concepts/controlled_workflows/workflow_specs.json `
  --out traces/controlled_workflow_report.json
```

This is intentionally not an oracle for exact moves. If a smarter policy finds
a different legal path that satisfies the workflow outcomes, the test should
still pass.
