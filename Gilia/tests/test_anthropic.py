"""The Anthropic (Claude) provider: same contract as the other adapters,
proven with mocked HTTP — the real API has no free tier, so no test here
ever makes a live call."""
import pytest

import app.providers.anthropic as anthropic_module
from app.config import Settings
from app.providers.anthropic import AnthropicProvider
from app.providers.base import ProviderError, ProviderNotConfigured
from app.providers.factory import generate_with_fallback, get_provider


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_anthropic_configured_requires_key():
    assert AnthropicProvider("sk-test").is_configured() is True
    assert AnthropicProvider("").is_configured() is False


def test_anthropic_unconfigured_raises_clear_error():
    provider = AnthropicProvider(api_key="")
    with pytest.raises(ProviderNotConfigured) as excinfo:
        provider.generate("hello")
    assert "anthropic" in str(excinfo.value).lower()


def test_factory_selects_anthropic_by_name_and_alias():
    settings = Settings(anthropic_api_key="sk-test")
    assert isinstance(get_provider("anthropic", settings), AnthropicProvider)
    assert isinstance(get_provider("claude", settings), AnthropicProvider)


def test_anthropic_generate_parses_messages_response(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, payload=json)
        return _FakeResponse({
            "content": [
                {"type": "text", "text": "Reset it from Settings > Security."},
            ],
            "stop_reason": "end_turn",
        })

    monkeypatch.setattr(anthropic_module.httpx, "post", fake_post)
    provider = AnthropicProvider("sk-test", model="claude-sonnet-4-5")
    out = provider.generate("How do I reset my password?",
                            system="Answer from the docs only.")
    assert out == "Reset it from Settings > Security."
    # The key travels in a header, never in the URL.
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    sent = captured["payload"]
    assert sent["model"] == "claude-sonnet-4-5"
    assert sent["system"] == "Answer from the docs only."
    assert sent["messages"][0]["content"] == "How do I reset my password?"


def test_anthropic_joins_text_blocks_and_skips_others(monkeypatch):
    monkeypatch.setattr(
        anthropic_module.httpx, "post",
        lambda *a, **k: _FakeResponse({"content": [
            {"type": "thinking", "thinking": "..."},
            {"type": "text", "text": "Part one. "},
            {"type": "text", "text": "Part two."},
        ]}))
    out = AnthropicProvider("sk-test").generate("hi")
    assert out == "Part one. Part two."


def test_anthropic_bad_response_shape_raises_provider_error(monkeypatch):
    monkeypatch.setattr(
        anthropic_module.httpx, "post",
        lambda *a, **k: _FakeResponse({"unexpected": True}))
    with pytest.raises(ProviderError):
        AnthropicProvider("sk-test").generate("hi")


def test_fallback_chain_reaches_claude(monkeypatch):
    # Primary unconfigured, Claude as the fallback: the chain must land
    # on Claude and report it as the answering provider.
    monkeypatch.setattr(
        anthropic_module.httpx, "post",
        lambda *a, **k: _FakeResponse(
            {"content": [{"type": "text", "text": "from claude"}]}))
    settings = Settings(llm_provider="gemini", llm_fallbacks="anthropic",
                        gemini_api_key="", anthropic_api_key="sk-test")
    text, used, latency_ms = generate_with_fallback(settings, "hello")
    assert (text, used) == ("from claude", "anthropic")
    assert isinstance(latency_ms, int) and latency_ms >= 0
