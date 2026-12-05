"""The routing layer: chain order, circuit breaking, rate-limit
cooldowns, the token budget — and the local-lane proof: Resolve runs
with Ollama up, and falls through to the hosted lanes when it isn't."""
import pytest

import app.providers.ollama as ollama_module
import app.routing as routing
from app.config import Settings
from app.providers.base import LLMProvider, ProviderError, ProviderNotConfigured
from app.providers.factory import generate_with_fallback
from app.providers.fake import FakeProvider
from app.routing import Router, health_registry
from app.usage import tracker as usage_tracker

PROMPT = ("[1] Source: a.md — A\nThe plan renews monthly.\n\n"
          "Question: how often does the plan renew?")


@pytest.fixture(autouse=True)
def _clean_state():
    health_registry.reset()
    usage_tracker.reset()
    yield
    health_registry.reset()
    usage_tracker.reset()


class _StubProvider(LLMProvider):
    """Fails with a scripted error until told to answer."""

    def __init__(self, name: str, error: str | None = None):
        self.name = name
        self.error = error
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    def generate(self, prompt, system=None):
        self.calls += 1
        if self.error:
            raise ProviderError(self.error)
        return f"answer from {self.name}"


def _route_through(monkeypatch, providers, **overrides):
    monkeypatch.setattr(routing, "provider_chain", lambda s: providers)
    settings = Settings(router_cooldown_seconds=30,
                        router_max_cooldown_seconds=300, **overrides)
    return Router(settings)


def test_circuit_breaker_opens_after_two_failures(monkeypatch):
    bad = _StubProvider("bad", error="connection refused")
    good = FakeProvider(canned="fallback answer")
    good.name = "good"
    router = _route_through(monkeypatch, [bad, good])
    assert router.generate("q")[0] == "fallback answer"
    assert router.generate("q")[0] == "fallback answer"
    assert bad.calls == 2  # second failure opens the breaker
    assert health_registry.cooldown_remaining("bad") > 0
    assert router.generate("q")[0] == "fallback answer"
    assert bad.calls == 2  # skipped while in cooldown, not retried


def test_rate_limit_opens_the_breaker_immediately(monkeypatch):
    limited = _StubProvider("limited", error="429 Too Many Requests")
    good = FakeProvider(canned="ok")
    good.name = "good"
    router = _route_through(monkeypatch, [limited, good])
    router.generate("q")
    assert health_registry.cooldown_remaining("limited") >= 30 * 4 - 1
    router.generate("q")
    assert limited.calls == 1


def test_success_resets_the_failure_count(monkeypatch):
    flaky = _StubProvider("flaky", error="boom")
    router = _route_through(monkeypatch, [flaky])
    with pytest.raises(ProviderNotConfigured):
        router.generate("q")
    flaky.error = None
    assert router.generate("q")[0] == "answer from flaky"
    assert health_registry.snapshot()["flaky"]["consecutive_failures"] == 0


def test_cooldown_expiry_lets_the_provider_back_in(monkeypatch):
    bad = _StubProvider("bad", error="429 slow down")
    router = _route_through(monkeypatch, [bad])
    with pytest.raises(ProviderNotConfigured):
        router.generate("q")
    health = health_registry._state["bad"]
    health.cooldown_until = 0.0  # as if the cooldown already elapsed
    bad.error = None
    assert router.generate("q")[0] == "answer from bad"


def test_token_budget_stops_generation(monkeypatch):
    usage_tracker.record("fake", "", {"prompt_tokens": 900,
                                       "completion_tokens": 200,
                                       "estimated": True})
    settings = Settings(llm_provider="fake", llm_fallbacks="",
                        router_token_budget=1000)
    with pytest.raises(ProviderNotConfigured, match="Token budget"):
        generate_with_fallback(settings, "q")


def test_local_lane_down_falls_through_to_hosted(settings):
    """Ollama pointed at a dead port: the chain must land on the next
    lane instead of failing — the no-local-model demo path."""
    settings.llm_provider = "ollama"
    settings.ollama_host = "http://127.0.0.1:9"  # nothing listens there
    settings.llm_fallbacks = "fake"
    text, provider, _ = generate_with_fallback(settings, PROMPT)
    assert provider == "fake"
    assert "monthly" in text


def test_local_lane_up_answers_locally(settings, monkeypatch):
    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "local answer [1]"},
                    "prompt_eval_count": 10, "eval_count": 4}

    monkeypatch.setattr(ollama_module.httpx, "post",
                        lambda *a, **k: _Resp())
    settings.llm_provider = "ollama"
    settings.llm_fallbacks = "fake"
    text, provider, _ = generate_with_fallback(settings, PROMPT)
    assert provider == "ollama"
    assert text == "local answer [1]"
    assert usage_tracker.summary()["providers"]["ollama"]["requests"] == 1


def test_routing_endpoint(client):
    resp = client.get("/routing")
    assert resp.status_code == 200
    body = resp.json()
    assert body["chain"] == ["fake"]
    assert body["token_budget"] == 0
    assert "health" in body
