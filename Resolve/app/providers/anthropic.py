"""Anthropic Claude via the Messages API (plain REST, no SDK).

Same provider contract as gemini/groq/ollama/bedrock, so the factory's
fallback chain treats Claude like every other engine. The key travels
in the `x-api-key` header, never in the URL (error messages quote URLs,
and a key in a URL ends up in logs).

Anthropic's API has no free tier, so this adapter is exercised with
mocked HTTP in tests (tests/test_anthropic.py) and only calls the real
API when a key is actually configured. Get a key at
https://console.anthropic.com — Docs: https://docs.anthropic.com/en/api/messages
"""
from __future__ import annotations

import httpx

from app.providers.base import LLMProvider, ProviderError

_API_URL = "https://api.anthropic.com/v1/messages"
_API_VERSION = "2023-06-01"


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5",
                 timeout: float = 60.0) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, system: str | None = None) -> str:
        self.require_configured()
        payload: dict = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        try:
            resp = httpx.post(
                _API_URL,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": _API_VERSION,
                    "content-type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            raise ProviderError(f"Anthropic request failed: {exc}") from exc
        data = resp.json()
        try:
            blocks = data["content"]
            text = "".join(
                b.get("text", "") for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
        except (KeyError, TypeError) as exc:
            raise ProviderError(
                f"Unexpected Anthropic response shape: {data!r}") from exc
        usage = data.get("usage") or {}
        self.last_usage = {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "estimated": False,
        }
        return text
