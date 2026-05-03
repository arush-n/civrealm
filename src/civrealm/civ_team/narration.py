"""Compatibility wrapper for neutral scribe utilities.

New imports should use ``civrealm.civ_team.runtime.observability.narration``.
"""
import warnings

warnings.warn(
    "civrealm.civ_team.narration is deprecated; use "
    "civrealm.civ_team.runtime.observability.narration",
    DeprecationWarning,
    stacklevel=2,
)

from civrealm.civ_team.runtime.observability.narration import *  # noqa: F401,F403
