"""HTTP helpers for the local Ollama client."""
from __future__ import annotations

import shutil
import subprocess
import threading
from typing import Any, Callable


try:  # pragma: no cover - optional dependency probe
    import urllib3 as _urllib3
    URLLIB3_AVAILABLE = True
except Exception:  # pragma: no cover
    _urllib3 = None  # type: ignore[assignment]
    URLLIB3_AVAILABLE = False


_POOL_LOCK = threading.Lock()
_POOL: Any = None


def _get_pool() -> Any:
    global _POOL
    if not URLLIB3_AVAILABLE:
        return None
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = _urllib3.PoolManager(
                num_pools=4,
                maxsize=4,
                retries=False,
                headers={"Connection": "keep-alive"},
            )
        return _POOL


def post_with_keepalive(url: str, data: bytes, *, timeout: float,
                        fallback: Callable[..., str]) -> str:
    pool = _get_pool()
    if pool is None:
        return fallback(url, data, timeout=timeout)
    try:
        resp = pool.request(
            "POST",
            url,
            body=data,
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
            timeout=timeout,
        )
    except Exception as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc
    if resp.status >= 400:
        raise RuntimeError(f"Ollama HTTP {resp.status}: {resp.data[:200]!r}")
    return resp.data.decode("utf-8")


def post_with_curl(url: str, data: bytes, *, timeout: float,
                   fallback: Callable[..., str]) -> str:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        return fallback(url, data, timeout=timeout)
    cmd = [
        curl,
        "-sS",
        "--fail-with-body",
        "--connect-timeout",
        "5",
        "--max-time",
        str(max(1.0, timeout)),
        "-H",
        "Content-Type: application/json",
        "-X",
        "POST",
        "--data-binary",
        "@-",
        url,
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=data,
            capture_output=True,
            timeout=max(2.0, timeout + 2.0),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Ollama request exceeded hard timeout after {timeout:g}s"
        ) from exc
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        detail = stderr or stdout or f"curl exit {proc.returncode}"
        raise RuntimeError(f"Ollama request failed: {detail}")
    return proc.stdout.decode("utf-8")
