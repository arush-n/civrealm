# Imitation Learning

This folder is for teacher-to-tensor training.

The current path is behavior cloning from legal heuristic traces:

```text
heuristic/teacher trace -> legal candidate ranking examples -> tensor executor
```

This mirrors the CivRealm tensor-agent constraint that action selection should
happen over restricted legal actions rather than an unconstrained text command.
Use this layer to warm-start low-level executor behavior before PPO/self-play.
