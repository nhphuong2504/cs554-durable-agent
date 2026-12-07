"""Deterministic stand-ins for an LLM, so experiments need no GPU or API key.

Replay correctness does not depend on the LLM being deterministic (the log
stores every LLM answer), but a deterministic mock makes runs reproducible
and lets the checker compare a recovered run against a fault-free reference.
"""

from __future__ import annotations

import hashlib
import json
import time


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class MockLLM:
    """Rule-based responses keyed on the prompt's prefix, plus fixed latency."""

    ASPECTS = ("background", "recent results", "open problems")
    LABELS = ("invoice", "refund", "subscription")

    def __init__(self, latency: float = 0.0):
        self.latency = latency
        self.calls = 0

    def complete(self, prompt: str, **params) -> str:
        self.calls += 1
        if self.latency:
            time.sleep(self.latency)
        if prompt.startswith("PLAN:"):
            topic = prompt[len("PLAN:"):].strip()
            return json.dumps([f"{topic} {a}" for a in self.ASPECTS])
        if prompt.startswith("CLASSIFY:"):
            return self.LABELS[int(_h(prompt), 16) % len(self.LABELS)]
        if prompt.startswith("SUMMARIZE:"):
            return f"Summary {_h(prompt)[:8]}: " + prompt[len("SUMMARIZE:"):].strip()[:200]
        return f"ok-{_h(prompt)[:8]}"


class CachedLLM:
    """Record/replay cache in front of any LLM client exposing ``complete``.
    Useful to run once against a real model and then replay offline."""

    def __init__(self, inner, path: str):
        self.inner, self.path = inner, path
        try:
            with open(path) as f:
                self.cache = json.load(f)
        except FileNotFoundError:
            self.cache = {}

    def complete(self, prompt: str, **params) -> str:
        k = _h(json.dumps([prompt, params], sort_keys=True))
        if k not in self.cache:
            self.cache[k] = self.inner.complete(prompt, **params)
            with open(self.path, "w") as f:
                json.dump(self.cache, f)
        return self.cache[k]
