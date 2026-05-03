# Control Loop

Owns the live decision pipeline:

```text
Freeciv obs/info -> CivTeam.act -> Coordinator -> roles/advisors
                 -> SourceGovernance -> Arbiter -> env action tuple
```

Current implementation files:

- `../civ_team.py`: public `BaseAgent` wrapper and env-facing action boundary.
- `../coordinator.py`: builds `RoleContext`, calls government routing, gathers proposals.
- `../arbiter.py`: scores proposals and selects one legal env action.
- `../fusion.py`: calibrated proposal scoring helpers used by arbitration.

Do not put long-horizon strategy, training code, or validation probes here.
Control-loop modules should stay small enough to audit under failure.
