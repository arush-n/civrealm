"""Low-compute runtime profiles for local LLM testing.

The live game loop should not accidentally test with a large model. These
profiles make the constraint explicit: use the smallest quantized model that is
available, shrink context, disable reasoning traces, and unload after calls.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Optional

from civrealm.civ_team.llm.ollama_client import OllamaConfig


@dataclass(frozen=True)
class LLMRuntimeProfile:
    name: str
    model: str
    num_ctx: int
    timeout: float
    temperature: float
    think: Optional[bool]
    keep_alive: Optional[str]
    target_vram_gb: float
    notes: str

    def ollama_config(self, *, temperature: Optional[float] = None) -> OllamaConfig:
        return OllamaConfig(
            model=self.model,
            temperature=self.temperature if temperature is None else temperature,
            num_ctx=self.num_ctx,
            timeout=self.timeout,
            think=self.think,
            keep_alive=self.keep_alive,
            hard_timeout=True,
        )

    def as_dict(self) -> dict:
        return asdict(self)


def three_gb_quantized_test_profile() -> LLMRuntimeProfile:
    """Return the default profile for targeted tests under a 3 GB VRAM target.

    Ollama does not provide a portable per-request hard VRAM cap, so this is an
    operational profile: tiny quantized model, small context, no reasoning
    traces, and immediate unload. GPU visibility / daemon-level limits remain
    deployment concerns outside the Python client.
    """
    model = os.getenv("CIVTEAM_OLLAMA_TEST_MODEL", "qwen3.5:0.8b")
    think_value = os.getenv("CIVTEAM_OLLAMA_TEST_THINK", "false").lower()
    think: Optional[bool]
    if think_value in {"1", "true", "yes", "on"}:
        think = True
    elif think_value in {"none", "omit", "null"}:
        think = None
    else:
        think = False
    return LLMRuntimeProfile(
        name="3gb_quantized_test",
        model=model,
        num_ctx=int(os.getenv("CIVTEAM_OLLAMA_TEST_NUM_CTX", "1024")),
        timeout=float(os.getenv("CIVTEAM_OLLAMA_TEST_TIMEOUT", "90")),
        temperature=float(os.getenv("CIVTEAM_OLLAMA_TEST_TEMPERATURE", "0.1")),
        think=think,
        keep_alive=os.getenv("CIVTEAM_OLLAMA_TEST_KEEP_ALIVE", "0s"),
        target_vram_gb=float(os.getenv("CIVTEAM_OLLAMA_TEST_VRAM_GB", "3")),
        notes="Smallest quantized smoke profile; use qwen3.5:2b only if 0.8b cannot follow schema.",
    )


def low_vram_testing_enabled() -> bool:
    return os.getenv("CIVTEAM_LOW_VRAM_TEST", "").lower() in {
        "1", "true", "yes", "on",
    }


def test_ollama_config(*, temperature: Optional[float] = None) -> OllamaConfig:
    return three_gb_quantized_test_profile().ollama_config(
        temperature=temperature,
    )
