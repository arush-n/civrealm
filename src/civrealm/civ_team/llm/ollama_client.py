"""Minimal local Ollama client. No external deps beyond stdlib.

Requires Ollama running on localhost:11434 (default). Pull a model first:
    ollama pull llama3.1
"""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class OllamaConfig:
    host: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_HOST", "http://localhost:11434"))
    model: str = field(default_factory=lambda: os.getenv(
        "CIVTEAM_OLLAMA_MODEL", "llama3.1"))
    temperature: float = 0.4
    num_ctx: int = 4096
    timeout: float = 60.0
    # Enforce JSON-mode output when available (Ollama >= 0.1.14).
    json_format: bool = True
    # Extra options passed through to Ollama (e.g. {"top_p": 0.9}).
    options: Dict[str, Any] = field(default_factory=dict)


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
            payload["format"] = "json"

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.cfg.host}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        parsed = json.loads(body)
        return parsed.get("message", {}).get("content", "")

    def chat_json(self, messages: List[Dict[str, str]],
                  *, temperature: Optional[float] = None) -> Any:
        raw = self.chat(messages, json_format=True, temperature=temperature)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Fall back: strip to the first {...} block.
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(raw[start:end + 1])
            raise

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.cfg.host}/api/tags")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                resp.read()
            return True
        except Exception:
            return False
