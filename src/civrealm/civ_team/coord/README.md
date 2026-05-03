# Coordination

This folder holds learned or trainable coordination components that sit between
role proposals and the final arbiter.

- `learned_arbiter.py`: optional learned priority adjustment for proposal
  arbitration.

Core, non-learned contracts live in `civ_team/architecture`. Runtime proposal
collection lives in `coordinator.py` at package root. Keep this folder for
coordination components that have trainable state or learned scoring behavior.
