"""Per-provider usage accounting — requests and tokens in one place.

Every successful provider call goes through the factory, which records
it here. Token counts are whatever the provider's API reported
(Gemini usageMetadata, Groq usage, Ollama eval counts, Bedrock and
Anthropic usage blocks). When an API reports nothing, the event keeps
null token counts — the summary shows how many requests actually
reported tokens instead of dressing up a guess as a measurement. The
one exception is the offline fake provider, whose counts are word-count
estimates and are flagged `estimated`.

In-memory by design: this is the live picture for the running process
(GET /usage), not a billing ledger.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class UsageEvent:
    provider: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    estimated: bool
    at: float  # epoch seconds


class UsageTracker:
    def __init__(self) -> None:
        self._events: list[UsageEvent] = []
        self._lock = threading.Lock()

    def record(self, provider: str, model: str,
               usage: dict | None) -> None:
        usage = usage or {}
        event = UsageEvent(
            provider=provider,
            model=model or "",
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            estimated=bool(usage.get("estimated", False)),
            at=time.time(),
        )
        with self._lock:
            self._events.append(event)

    def summary(self) -> dict:
        """Aggregate per provider. Token totals sum only the requests
        whose API reported counts; `requests_with_tokens` says how many
        that was, so a partial total never reads as a complete one."""
        with self._lock:
            events = list(self._events)
        providers: dict[str, dict] = {}
        for event in events:
            bucket = providers.setdefault(event.provider, {
                "requests": 0, "models": set(), "prompt_tokens": 0,
                "completion_tokens": 0, "requests_with_tokens": 0,
                "estimated_requests": 0,
            })
            bucket["requests"] += 1
            if event.model:
                bucket["models"].add(event.model)
            if event.prompt_tokens is not None or \
                    event.completion_tokens is not None:
                bucket["requests_with_tokens"] += 1
                bucket["prompt_tokens"] += event.prompt_tokens or 0
                bucket["completion_tokens"] += event.completion_tokens or 0
            if event.estimated:
                bucket["estimated_requests"] += 1
        for bucket in providers.values():
            bucket["models"] = sorted(bucket["models"])
            bucket["total_tokens"] = (bucket["prompt_tokens"]
                                      + bucket["completion_tokens"])
        return {"providers": providers, "total_requests": len(events)}

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


# The process-wide tracker the factory records into and /usage reads.
tracker = UsageTracker()
