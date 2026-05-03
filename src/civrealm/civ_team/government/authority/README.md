# Authority And Review

Owns political authority, veto semantics, and upward escalation.

Current implementation files:

- `../political_structures.py`: regime styles and authority policy.
- `../review.py`: latent requests and review adjudication.

Authority code can warn, escalate, or veto according to the active regime. It
must stay separate from low-level action selection.
