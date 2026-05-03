"""Environment-backed Ollama option parsing."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional


def options_from_env() -> Dict[str, Any]:
    """Read optional Ollama request options from environment variables."""
    options: Dict[str, Any] = {}
    raw_json = os.getenv("CIVTEAM_OLLAMA_OPTIONS_JSON", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                options.update(parsed)
        except json.JSONDecodeError:
            pass
    _set_int_option(options, "num_gpu", os.getenv("CIVTEAM_OLLAMA_NUM_GPU"))
    _set_int_option(options, "main_gpu", os.getenv("CIVTEAM_OLLAMA_MAIN_GPU"))
    _set_bool_option(options, "low_vram", os.getenv("CIVTEAM_OLLAMA_LOW_VRAM"))
    return options


def _set_int_option(options: Dict[str, Any], key: str,
                    value: Optional[str]) -> None:
    if value in {None, ""}:
        return
    try:
        options[key] = int(str(value).strip())
    except ValueError:
        return


def _set_bool_option(options: Dict[str, Any], key: str,
                     value: Optional[str]) -> None:
    if value in {None, ""}:
        return
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        options[key] = True
    elif normalized in {"0", "false", "no", "off"}:
        options[key] = False
