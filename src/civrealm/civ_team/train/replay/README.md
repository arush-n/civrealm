# Replay Data

Replay modules turn traces into offline datasets.

This is the bridge between full-game evidence and cheap training loops:

```text
Docker or extracted trace -> structured examples -> imitation/RL diagnostics
```

Replay code should not start Freeciv. It should only parse, validate, featurize,
and batch already-collected traces.
