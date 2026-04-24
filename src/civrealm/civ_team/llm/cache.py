"""State-hash cache for LLM responses.

Strategist replans slow down the hot loop. Many of them see almost-identical
state (same turn cohort, same nearby rival counts). We hash a compact state
signature and memoize the parsed response.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional


class LRUCache:
    def __init__(self, capacity: int = 256):
        self.capacity = capacity
        self._d: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            if key not in self._d:
                return None
            self._d.move_to_end(key)
            return self._d[key]

    def put(self, key: str, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            if len(self._d) > self.capacity:
                self._d.popitem(last=False)


def state_signature(info: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> str:
    """Compact, order-invariant signature for caching."""
    llm_info = (info or {}).get("llm_info", {}) or {}
    sig = {
        "turn_bucket": int(info.get("turn", 0)) // 3,
        "n_cities": len((llm_info.get("city", {}) or {}).get("city_dict", {}) or {}),
        "n_units": len((llm_info.get("unit", {}) or {}).get("unit_dict", {}) or {}),
        "n_e_units": len(llm_info.get("others_unit", {}) or {}),
        "n_e_cities": len(llm_info.get("others_city", {}) or {}),
        "n_players": len(llm_info.get("others_player", {}) or {}),
    }
    if extra:
        sig.update(extra)
    blob = json.dumps(sig, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()


def memoize(cache: LRUCache,
             sig_fn: Callable[..., str],
             call_fn: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(*args, **kwargs):
        key = sig_fn(*args, **kwargs)
        hit = cache.get(key)
        if hit is not None:
            return hit
        out = call_fn(*args, **kwargs)
        cache.put(key, out)
        return out
    return wrapped
