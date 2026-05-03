"""Compatibility CLI wrapper for CivTeam trace validation.

New imports should use
``civrealm.civ_team.runtime.observability.smoke_validator``.
"""
import warnings

warnings.warn(
    "civrealm.civ_team.smoke_validator is deprecated; use "
    "civrealm.civ_team.runtime.observability.smoke_validator",
    DeprecationWarning,
    stacklevel=2,
)

from civrealm.civ_team.runtime.observability.smoke_validator import *  # noqa: F401,F403
from civrealm.civ_team.runtime.observability.smoke_validator import main


if __name__ == "__main__":
    main()
