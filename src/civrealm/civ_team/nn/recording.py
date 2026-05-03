"""Context-local policy rollout recording."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Optional


Recorder = Callable[[dict], Any]
_RECORDER: ContextVar[Optional[Recorder]] = ContextVar("civteam_policy_recorder", default=None)


@contextmanager
def policy_recording(recorder: Optional[Recorder]) -> Iterator[None]:
    token = _RECORDER.set(recorder)
    try:
        yield
    finally:
        _RECORDER.reset(token)


def current_policy_recorder() -> Optional[Recorder]:
    return _RECORDER.get()
