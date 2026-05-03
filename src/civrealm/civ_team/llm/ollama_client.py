"""Minimal local Ollama client. No external deps beyond stdlib.

Requires Ollama running on localhost:11434 (default). Pull a model first:
    ollama pull qwen3.5:2b
"""
from __future__ import annotations

import json
import logging
import os
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from civrealm.civ_team.llm.ollama_http import (
    URLLIB3_AVAILABLE,
    post_with_curl,
    post_with_keepalive,
)
from civrealm.civ_team.llm.ollama_options import options_from_env


LOGGER = logging.getLogger(__name__)


@dataclass
class OllamaConfig:
    host: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_HOST", "http://localhost:11434"))
    model: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_MODEL", "qwen3.5:2b"))
    temperature: float = 0.4
    # Default tuned for tiny local models (qwen3.5:2b, etc.). Most adapters
    # override explicitly via runtime.build_adapter_runtime; keep the fallback
    # small so attention stays sharp on the last-half of long prompts.
    num_ctx: int = 2048
    timeout: float = 60.0
    # Enforce JSON-mode output when available (Ollama >= 0.1.14).
    json_format: bool = True
    # Disable reasoning traces by default for small local models. This keeps
    # game-loop calls fast and avoids timing out on strategy prompts.
    think: Optional[bool] = False
    # Optional Ollama model retention hint. Defaults to keeping the model
    # warm in VRAM for game loops; cold-load on a 2B model is 1-3s. Tests
    # and probe profiles set "0s" explicitly to evict tiny models after use.
    keep_alive: Optional[str] = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_KEEP_ALIVE", "30m") or None)
    # Use a pooled keep-alive HTTP connection. Off by default so existing
    # tests that monkeypatch urllib.request.urlopen still observe the request.
    # Production game loops should set CIVTEAM_OLLAMA_KEEPALIVE_HTTP=1 to
    # eliminate per-call TCP handshake (~20-60ms saved per Ollama call).
    keepalive_http: bool = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_KEEPALIVE_HTTP", "0").lower() in {"1", "true", "yes", "on"})
    # Optional JSON schema passed to Ollama as `format` for grammar-constrained
    # structured output (Ollama >= 0.5). Overrides `format=json` when set.
    format_schema: Optional[Dict[str, Any]] = None
    # Use a subprocess-backed HTTP call with a wall-clock timeout. This is
    # slower than urllib, but protects live game loops from stalled local LLMs.
    hard_timeout: bool = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_HARD_TIMEOUT", "").lower() in {"1", "true", "yes", "on"})
    # Extra options passed through to Ollama (e.g. {"top_p": 0.9}).
    options: Dict[str, Any] = field(default_factory=options_from_env)


class OllamaClient:
    """Thin wrapper over /api/chat. Returns parsed JSON when json_format=True."""

    def __init__(self, config: Optional[OllamaConfig] = None):
        self.cfg = config or OllamaConfig()

    def chat(self, messages: List[Dict[str, str]],
             *, json_format: Optional[bool] = None,
             temperature: Optional[float] = None) -> str:
        use_json = self.cfg.json_format if json_format is None else json_format
        opts = dict(self.cfg.options)
        opts["temperature"] = self.cfg.temperature if temperature is None else temperature
        opts["num_ctx"] = self.cfg.num_ctx
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "options": opts,
        }
        if use_json:
            payload["format"] = self.cfg.format_schema or "json"
        if self.cfg.think is not None:
            payload["think"] = self.cfg.think
        if self.cfg.keep_alive is not None:
            payload["keep_alive"] = self.cfg.keep_alive

        data = json.dumps(payload).encode("utf-8")
        url = f"{self.cfg.host}/api/chat"
        timeout = float(self.cfg.timeout)
        if self.cfg.hard_timeout:
            body = post_with_curl(url, data, timeout=timeout, fallback=_post_with_urllib)
        elif self.cfg.keepalive_http and URLLIB3_AVAILABLE:
            try:
                body = post_with_keepalive(url, data, timeout=timeout, fallback=_post_with_urllib)
            except RuntimeError:
                body = _post_with_urllib(url, data, timeout=timeout)
        else:
            body = _post_with_urllib(url, data, timeout=timeout)
        parsed = _loads_first_json(body)
        return parsed.get("message", {}).get("content", "")

    def chat_json(self, messages: List[Dict[str, str]],
                  *, temperature: Optional[float] = None) -> Any:
        raw = self.chat(messages, json_format=True, temperature=temperature)
        try:
            return _loads_first_json(raw)
        except json.JSONDecodeError:
            raise

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.cfg.host}/api/tags")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                resp.read()
            return True
        except Exception as exc:
            LOGGER.debug("Ollama availability probe failed: %s", type(exc).__name__, exc_info=True)
            return False


def _loads_first_json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = str(raw).find("{")
        if start == -1:
            raise
        return json.JSONDecoder().raw_decode(str(raw)[start:])[0]


def _post_with_urllib(url: str, data: bytes, *, timeout: float) -> str:
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8")
    except (TimeoutError, OSError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc
