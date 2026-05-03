# Tensor Policies

Tensor policies are the "hands and wheels" layer. They consume blackboard goals,
entity summaries, and legal action candidates, then return one legal action.

- `command_policy.py`: command-conditioned executor used by behavior cloning.
- `goal_conditioning.py`: goal-conditioned role policy for PPO-style training.
- `encoder.py`, `set_transformer.py`: state/entity encoders.
- `action_embedder.py`: action text features for legal action ranking.
- `policies.py`: role-specific policy wrappers.

Heuristics are teachers and emergency fallbacks, not the long-term executor.
Tensor agents should be warmed up by imitation and then improved with reward
learning in low-compute environments before Docker full-game validation.
