"""Structured outputs: schema-validated model answers, with the agent's
LLM classification as the demo. The provider chain is stubbed, so no
test here makes a real model call."""
import logging

import pytest

import app.structured as structured
from app.agent.agent import SupportAgent
from app.agent.classify_llm import (
    ClassificationResult,
    TicketClassification,
    classify_ticket_llm,
)
from app.config import Settings
from app.structured import StructuredOutputError, generate_structured

GOOD_JSON = ('{"category": "billing", "priority": "high", '
             '"rationale": "charged twice", "needs_human": true}')


def _stub_chain(monkeypatch, replies):
    """Make generate_with_fallback return the given replies in order."""
    calls = []
    queue = list(replies)

    def fake_generate(settings, prompt, system=None):
        calls.append(prompt)
        return queue.pop(0), "fake", 1

    monkeypatch.setattr(structured, "generate_with_fallback", fake_generate)
    return calls


def test_generate_structured_returns_validated_model(monkeypatch):
    _stub_chain(monkeypatch, [GOOD_JSON])
    result, provider = generate_structured(
        Settings(), "classify this", TicketClassification)
    assert provider == "fake"
    assert result.category == "billing"
    assert result.priority == "high"
    assert result.needs_human is True


def test_generate_structured_tolerates_fences_and_prose(monkeypatch):
    _stub_chain(monkeypatch, [
        f"Here is the classification:\n```json\n{GOOD_JSON}\n```"])
    result, _ = generate_structured(
        Settings(), "classify this", TicketClassification)
    assert result.category == "billing"


def test_invalid_output_is_retried_with_the_error_fed_back(monkeypatch):
    calls = _stub_chain(monkeypatch, [
        '{"category": "nonsense", "priority": "high"}', GOOD_JSON])
    result, _ = generate_structured(
        Settings(), "classify this", TicketClassification)
    assert result.category == "billing"
    assert len(calls) == 2
    assert "was not valid" in calls[1]  # the retry carries the failure back


def test_persistent_invalid_output_raises_and_is_logged(monkeypatch, caplog):
    _stub_chain(monkeypatch, ["not json", "still not json"])
    with caplog.at_level(logging.WARNING, logger="app.structured"):
        with pytest.raises(StructuredOutputError):
            generate_structured(
                Settings(), "classify this", TicketClassification)
    assert "failed validation" in caplog.text


def test_classify_ticket_llm_uses_the_model_answer(monkeypatch):
    _stub_chain(monkeypatch, [GOOD_JSON])
    result = classify_ticket_llm(
        "Charged twice", "My card was charged twice.", Settings())
    assert (result.category, result.priority, result.source) == \
        ("billing", "high", "llm")
    assert result.rationale == "charged twice"


def test_classify_ticket_llm_falls_back_to_rules(monkeypatch):
    _stub_chain(monkeypatch, ["garbage", "more garbage"])
    result = classify_ticket_llm(
        "Charged twice", "My card was charged twice.", Settings())
    assert result.source == "rules-fallback"
    assert (result.category, result.priority) == ("billing", "high")


def test_agent_uses_llm_classifier_when_configured(monkeypatch, searcher):
    import app.agent.agent as agent_module

    monkeypatch.setattr(
        agent_module, "classify_ticket_llm",
        lambda title, body, settings: ClassificationResult(
            "billing", "high", source="llm"))
    settings = Settings(llm_provider="fake", llm_fallbacks="",
                        agent_classifier="llm")
    agent = SupportAgent(searcher=searcher, settings=settings)
    result = agent.process_ticket("Charged twice", "Card charged twice.")
    assert result.category == "billing"
    assert any("classifier=llm" in step for step in result.steps)


def test_classify_endpoint_reports_the_rules_classifier(client):
    resp = client.post("/agent/classify", json={
        "title": "I was charged twice", "body": "Card charged twice."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["classifier"] == "rules"
    assert data["category"] == "billing"
