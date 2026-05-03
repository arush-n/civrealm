"""Compatibility wrapper for Freeciv state-summary helpers.

New imports should use ``civrealm.civ_team.runtime.domain_model.state_summary``.
"""
import warnings

warnings.warn(
    "civrealm.civ_team.state_summary is deprecated; use "
    "civrealm.civ_team.runtime.domain_model.state_summary",
    DeprecationWarning,
    stacklevel=2,
)

from civrealm.civ_team.runtime.domain_model.state_summary import *  # noqa: F401,F403
