# Behavior Clone Reports

This folder stores behavior-cloning reports for command-conditioned tensor
executors. Candidate checkpoints live under `ckpts/civ_team/`; reports here
are the evidence for whether a checkpoint can move toward promotion.

Promotion should require:

- A named canonical teacher trace set.
- Offline executor metrics with validation examples.
- At least three live model-backed trace audits by default.
- Growth comparison against the current heuristic/BC baseline.
- Live growth improvement over baseline when growth reports are supplied.

Reports without a corresponding live trace are training diagnostics, not
runtime promotion evidence.
