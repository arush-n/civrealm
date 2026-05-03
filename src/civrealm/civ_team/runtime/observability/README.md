# Observability

Owns human-readable evidence that the multiagent system is doing what it claims.

Current implementation files:

- `../narration.py`: neutral scribe / natural-language event rendering.
- `../smoke_validator.py`: trace legality and source-attribution validation.
- `validation/thought_log.py`: public LLM thought-log rendering.
- `validation/proof_suite.py`: architecture proof aggregation.
- `validation/system_flaw_audit.py`: structural and behavioral flaw checks.

Generated JSON/JSONL artifacts belong under repo-level `traces/`, not here.
Observability code should be deterministic and should not affect env actions.
