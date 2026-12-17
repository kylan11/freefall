"""Live mode: one always-on realtime session (voice + screen) that acts
through Freefall line commands. See the Live mode section of the README."""

from __future__ import annotations

import importlib
import time
from typing import Callable

from ..config import split_spec
from .agent import LIVE_PROMPT, TOOLS, LiveAgent
from .base import PRICES, LiveBackend, LiveEvent, Usage
from .resolve import Found, ProviderGrounder, Resolver, match_ax

__all__ = [
    "LIVE_PROMPT",
    "TOOLS",
    "LiveAgent",
    "LiveBackend",
    "LiveEvent",
    "Usage",
    "PRICES",
    "Found",
    "ProviderGrounder",
    "Resolver",
    "match_ax",
    "make_backend",
    "DEFAULT_LIVE",
    "emit_telemetry",
    "set_telemetry_sink",
]

TelemetrySink = Callable[[dict], None]
_TELEMETRY_SINK: TelemetrySink | None = None


def set_telemetry_sink(sink: TelemetrySink | None) -> None:
    global _TELEMETRY_SINK
    _TELEMETRY_SINK = sink


def emit_telemetry(event: str, **fields) -> None:
    """Emit a monotonic-timestamped JSON telemetry record to the active live sink."""
    sink = _TELEMETRY_SINK
    if sink is None:
        return
    payload = {"event": event, "ts_ms": time.monotonic_ns() / 1_000_000.0, **fields}
    sink(payload)


DEFAULT_LIVE = "omni:qwen3-omni-30b-a3b"
LIVE_VENDORS = {
    "omni": "omni",
    "minicpm": "omni",
    "gemini-live": "gemini",
    "gemini": "gemini",
    "openai-realtime": "openai",
    "realtime": "openai",
    "openai": "openai",
    "qwen": "qwen",
    "qwen-omni": "qwen",
    "dashscope": "qwen",
    "fake": "fake",
}


def make_backend(spec: str | None, config, **kw) -> LiveBackend:
    vendor, model = split_spec(spec or DEFAULT_LIVE)
    mod = LIVE_VENDORS.get(vendor)
    if mod is None:
        raise ValueError(f"unknown live provider {vendor!r}; known: {', '.join(sorted(LIVE_VENDORS))}")
    module = importlib.import_module(f"{__name__}.{mod}")
    return module.create(model, config, **kw)
