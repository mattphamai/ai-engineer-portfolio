"""Usage reporting: providers surface the token counts their APIs
report, the factory records every successful call, and GET /usage
shows it all in one place. Counts an API didn't report stay null —
never dressed up as measurements."""
import pytest

import app.providers.gemini as gemini_module
import app.providers.groq as groq_module
import app.providers.ollama as ollama_module
from app.providers.factory import generate_with_fallback
from app.providers.fake import FakeProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.ollama import OllamaProvider
from app.usage import UsageTracker, tracker


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def _clean_tracker():
    tracker.reset()
    yield
    tracker.reset()


def test_tracker_aggregates_and_keeps_unreported_counts_honest():
    t = UsageTracker()
    t.record("gemini", "m1", {"prompt_tokens": 100,
                              "completion_tokens": 25, "estimated": False})
    t.record("gemini", "m1", None)  # API reported nothing
    t.record("fake", "", {"prompt_tokens": 10, "completion_tokens": 4,
                           "estimated": True})
    summary = t.summary()
    assert summary["total_requests"] == 3
    gemini = summary["providers"]["gemini"]
    assert gemini["requests"] == 2
    assert gemini["requests_with_tokens"] == 1
    assert gemini["total_tokens"] == 125
    assert gemini["models"] == ["m1"]
    fake = summary["providers"]["fake"]
    assert fake["estimated_requests"] == 1
    assert fake["total_tokens"] == 14


def test_gemini_records_usage_metadata(monkeypatch):
    monkeypatch.setattr(gemini_module.httpx, "post", lambda *a, **k: _Resp({
        "candidates": [{"content": {"parts": [{"text": "hi"}]}}],
        "usageMetadata": {"promptTokenCount": 42,
                          "candidatesTokenCount": 7}}))
    provider = GeminiProvider("key")
    assert provider.generate("q") == "hi"
    assert provider.last_usage == {"prompt_tokens": 42,
                                   "completion_tokens": 7,
                                   "estimated": False}


def test_groq_records_usage(monkeypatch):
    monkeypatch.setattr(groq_module.httpx, "post", lambda *a, **k: _Resp({
        "choices": [{"message": {"content": "yo"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3}}))
    provider = GroqProvider("key")
    assert provider.generate("q") == "yo"
    assert provider.last_usage["prompt_tokens"] == 11
    assert provider.last_usage["completion_tokens"] == 3


def test_ollama_records_eval_counts(monkeypatch):
    monkeypatch.setattr(ollama_module.httpx, "post", lambda *a, **k: _Resp({
        "message": {"content": "local answer"},
        "prompt_eval_count": 90, "eval_count": 12}))
    provider = OllamaProvider()
    assert provider.generate("q") == "local answer"
    assert provider.last_usage == {"prompt_tokens": 90,
                                   "completion_tokens": 12,
                                   "estimated": False}


def test_missing_usage_block_records_nulls_not_zeros(monkeypatch):
    monkeypatch.setattr(groq_module.httpx, "post", lambda *a, **k: _Resp({
        "choices": [{"message": {"content": "yo"}}]}))
    provider = GroqProvider("key")
    provider.generate("q")
    assert provider.last_usage == {"prompt_tokens": None,
                                   "completion_tokens": None,
                                   "estimated": False}


def test_fake_provider_usage_is_flagged_estimated():
    provider = FakeProvider(canned="two words")
    provider.generate("one two three four")
    assert provider.last_usage == {"prompt_tokens": 4,
                                   "completion_tokens": 2,
                                   "estimated": True}


def test_factory_records_every_successful_call(settings):
    generate_with_fallback(settings, "[1] Source: a.md — A\n"
                           "The plan renews monthly.\n\n"
                           "Question: how often does the plan renew?")
    summary = tracker.summary()
    assert summary["total_requests"] == 1
    assert summary["providers"]["fake"]["requests"] == 1
    assert summary["providers"]["fake"]["estimated_requests"] == 1


def test_usage_endpoint(client):
    client.post("/ask", json={"question": "How do I change my plan?"})
    resp = client.get("/usage")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_requests"] >= 1
    assert body["providers"]["fake"]["requests"] >= 1
