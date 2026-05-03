# Reinforcement Learning

This folder is for reward-driven policy improvement after imitation warm start.

Expected progression:

```text
behavior-cloned checkpoint -> extracted/arena curriculum -> PPO/self-play -> Docker validation
```

Use low-compute extracted environments first. Full Freeciv Docker runs are final
validation, not the cheapest place to debug policy learning.
