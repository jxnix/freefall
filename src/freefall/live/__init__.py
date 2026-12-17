"""Live mode: one always-on realtime session (voice + screen) that acts
through Freefall line commands. See the Live mode section of the README."""

from __future__ import annotations

import importlib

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
    "audio_stays_local",
    "DEFAULT_LIVE",
]

DEFAULT_LIVE = "gemini-live:gemini-4-live"
LIVE_VENDORS = {
    "gemini-live": "gemini",
    "gemini": "gemini",
    "openai-realtime": "openai",
    "realtime": "openai",
    "openai": "openai",
    "qwen": "qwen",
    "qwen-omni": "qwen",
    "dashscope": "qwen",
    "cascade": "cascade",
    "fake": "fake",
}


def make_backend(spec: str | None, config, **kw) -> LiveBackend:
    vendor, model = split_spec(spec or DEFAULT_LIVE)
    mod = LIVE_VENDORS.get(vendor)
    if mod is None:
        raise ValueError(f"unknown live provider {vendor!r}; known: {', '.join(sorted(LIVE_VENDORS))}")
    module = importlib.import_module(f"{__name__}.{mod}")
    return module.create(model, config, **kw)


def audio_stays_local(spec: str | None, config) -> bool:
    """True when the Live backend for `spec` keeps the microphone on this
    computer (it transcribes here and sends text), so Live may run while
    "voice stays on this Mac" is on. A backend says so with a module-level
    `audio_stays_local(model, config)`; realtime backends stream the mic and
    have none."""
    vendor, model = split_spec(spec or DEFAULT_LIVE)
    if vendor == "fake":
        return True
    mod = LIVE_VENDORS.get(vendor)
    if mod is None:
        return False
    check = getattr(importlib.import_module(f"{__name__}.{mod}"), "audio_stays_local", None)
    return bool(callable(check) and check(model, config))
