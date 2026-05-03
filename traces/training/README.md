# Training Traces

Use this folder for teacher traces, behavior-cloning reports, PPO smoke outputs,
and offline distillation artifacts. These are generated data and are ignored by
git by default.

- `teacher/`: canonical and historical teacher traces.
- `bc/`: behavior-clone reports tied to candidate executor checkpoints.
- `ppo/` or `ppo_*`: bounded PPO smoke and future reinforcement artifacts.

Current default imitation flow:

```text
teacher/100step anti-backtrack traces
  -> train.behavior_clone_executor
  -> ckpts/civ_team/executor_bc_<candidate>.pt
  -> train.promotion with live trace evidence
```
