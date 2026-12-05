"""Summarization: single-call for short input, map-reduce for long input,
threads and KB articles through the same path. The provider chain is
stubbed — no test makes a real model call."""
import app.summarize as summarize
from app.config import Settings
from app.ingestion.pipeline import ingest_texts
from app.retrieval.embeddings import FakeEmbedder
from app.retrieval.store import InMemoryStore


def _stub_chain(monkeypatch, reply="SUMMARY"):
    calls = []

    def fake_generate(settings, prompt, system=None):
        calls.append(prompt)
        return reply, "fake", 5

    monkeypatch.setattr(summarize, "generate_with_fallback", fake_generate)
    return calls


def test_short_text_is_one_call(monkeypatch):
    calls = _stub_chain(monkeypatch)
    result = summarize.summarize_text(Settings(), "A short doc. It is short.")
    assert result.summary == "SUMMARY"
    assert result.sections == 1
    assert len(calls) == 1


def test_long_text_is_map_reduced(monkeypatch):
    calls = _stub_chain(monkeypatch)
    paragraph = "Refunds are issued within five business days. " * 40
    text = "\n\n".join([paragraph] * 12)  # ~23k chars -> several sections
    result = summarize.summarize_text(Settings(), text)
    assert result.sections >= 3
    # One call per section, plus one reduce call over the partials.
    assert len(calls) == result.sections + 1
    assert result.latency_ms == 5 * len(calls)


def test_thread_messages_are_numbered(monkeypatch):
    calls = _stub_chain(monkeypatch)
    result = summarize.summarize_thread(
        Settings(), ["My order never arrived.", "It shows as delivered."])
    assert result.sections == 1
    assert "Message 1:" in calls[0]
    assert "Message 2:" in calls[0]
    assert "ticket thread" in calls[0]


def test_summarize_source_reads_the_store(monkeypatch):
    _stub_chain(monkeypatch)
    store = InMemoryStore()
    ingest_texts(
        [{"source": "refunds.md", "title": "Refunds",
          "text": "Refunds are issued within five business days of approval."}],
        store, FakeEmbedder(), chunk_size=800, chunk_overlap=120)
    result = summarize.summarize_source(Settings(), store, "refunds.md")
    assert result is not None
    assert result.summary == "SUMMARY"
    assert summarize.summarize_source(Settings(), store, "missing.md") is None


def test_summarize_endpoint_text(client, monkeypatch):
    _stub_chain(monkeypatch)
    resp = client.post("/summarize", json={"text": "A short doc."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"] == "SUMMARY"
    assert data["sections"] == 1


def test_summarize_endpoint_requires_exactly_one_input(client):
    resp = client.post("/summarize", json={})
    assert resp.status_code == 422
    resp = client.post("/summarize", json={
        "text": "x", "messages": ["y"]})
    assert resp.status_code == 422


def test_summarize_endpoint_unknown_source_is_404(client, monkeypatch):
    _stub_chain(monkeypatch)
    resp = client.post("/summarize", json={"source": "nope.md"})
    assert resp.status_code == 404
