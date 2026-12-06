"""End-to-end tracing: built-in span trees across RAG, router, and agents,
plus optional Langfuse forwarding that never breaks a request."""
import sys
import types

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.tracing import trace_span, trace_store, tracing_enabled


@pytest.fixture(autouse=True)
def _clean_traces():
    trace_store.reset()
    trace_store.configure(enabled=True, max_entries=200)
    yield
    trace_store.reset()
    trace_store.configure(enabled=True, max_entries=200)


# ---------------------------------------------------------------------------
# Original Langfuse opt-in contract (must never regress)
# ---------------------------------------------------------------------------

def test_tracing_disabled_without_keys():
    settings = Settings()
    assert tracing_enabled(settings) is False
    with trace_span(settings, "ask", {"question": "q"}) as span:
        assert span is None


def test_tracing_noop_with_keys_but_unavailable(monkeypatch):
    # Keys set but the langfuse package unreachable/misconfigured:
    # tracing_enabled must degrade to False, not raise.
    import app.tracing as tracing

    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "_client_tried", False)
    settings = Settings(langfuse_public_key="pk-test",
                        langfuse_secret_key="sk-test")
    with trace_span(settings, "ask") as span:
        # Either a real client was constructed (span present) or the
        # no-op path was taken — both are acceptable, raising is not.
        assert span is None or hasattr(span, "end")


class _FakeSpan:
    def __init__(self, client, name, input_data):
        self._client = client
        self.name = name
        self.input = input_data

    def end(self, output=None, metadata=None):
        self._client.ended.append(
            {"span": self.name, "output": output, "metadata": metadata})


class _FakeTrace:
    def __init__(self, client, name, input_data):
        self._client = client
        self.name = name
        self.input = input_data

    def span(self, name=None, input=None):
        span = _FakeSpan(self._client, name, input)
        self._client.spans.append(span)
        return span


class _FakeLangfuse:
    instances = []

    def __init__(self, public_key=None, secret_key=None, host=None):
        self.traces = []
        self.spans = []
        self.ended = []
        self.flushes = 0
        _FakeLangfuse.instances.append(self)

    def trace(self, name=None, input=None):
        trace = _FakeTrace(self, name, input)
        self.traces.append(trace)
        return trace

    def flush(self):
        self.flushes += 1


def test_tracing_enabled_with_mocked_langfuse(monkeypatch):
    import app.tracing as tracing

    fake_module = types.ModuleType("langfuse")
    fake_module.Langfuse = _FakeLangfuse
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "_client_tried", False)

    settings = Settings(langfuse_public_key="pk-test",
                        langfuse_secret_key="sk-test")
    assert tracing_enabled(settings) is True
    with trace_span(settings, "ask", {"question": "q"}) as span:
        assert span is not None
        span.end(output={"refused": False})

    client = _FakeLangfuse.instances[-1]
    assert [t.name for t in client.traces] == ["ask"]
    assert [s.name for s in client.spans] == ["ask"]
    assert client.ended[0]["output"] == {"refused": False}
    assert client.flushes >= 1


def test_tracing_disabled_with_mocked_langfuse_and_no_keys(monkeypatch):
    import app.tracing as tracing

    fake_module = types.ModuleType("langfuse")
    fake_module.Langfuse = _FakeLangfuse
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "_client_tried", False)
    before = len(_FakeLangfuse.instances)

    settings = Settings()  # no keys
    assert tracing_enabled(settings) is False
    with trace_span(settings, "ask", {"question": "q"}) as span:
        assert span is None
    assert len(_FakeLangfuse.instances) == before


# ---------------------------------------------------------------------------
# Built-in end-to-end tracing across HTTP, RAG, router, and agents
# ---------------------------------------------------------------------------

def test_ask_records_nested_end_to_end_trace(client):
    resp = client.post("/ask", json={"question": "How do refunds work?"})
    assert resp.status_code == 200
    trace_id = resp.headers.get("X-Trace-Id")
    assert trace_id

    detail = client.get(f"/traces/{trace_id}")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["trace_id"] == trace_id
    assert payload["name"] == "ask"
    assert payload["status"] == "ok"

    names = [s["name"] for s in payload["spans"]]
    assert names == [
        "rag.ask",
        "retrieval.search",
        "router.generate",
        "provider.fake",
    ]
    # Parent-child wiring: rag.ask is root; search and router hang off it;
    # provider.fake hangs off router.generate.
    by_name = {s["name"]: s for s in payload["spans"]}
    assert by_name["rag.ask"]["parent_span_id"] is None
    assert (by_name["retrieval.search"]["parent_span_id"]
            == by_name["rag.ask"]["span_id"])
    assert (by_name["router.generate"]["parent_span_id"]
            == by_name["rag.ask"]["span_id"])
    assert (by_name["provider.fake"]["parent_span_id"]
            == by_name["router.generate"]["span_id"])
    assert by_name["rag.ask"]["output"]["refused"] is False
    assert by_name["rag.ask"]["output"]["provider"] == "fake"
    assert by_name["retrieval.search"]["output"]["top_source"] == "refunds.md"
    assert len(payload["tree"]) == 1
    assert payload["tree"][0]["name"] == "rag.ask"


def test_incoming_trace_id_propagated_and_unsafe_id_sanitized(client):
    ok = client.post(
        "/ask",
        json={"question": "How do I reset my password?"},
        headers={"X-Trace-Id": "req-demo-0001"},
    )
    assert ok.headers["X-Trace-Id"] == "req-demo-0001"
    assert client.get("/traces/req-demo-0001").status_code == 200

    bad = client.post(
        "/ask",
        json={"question": "How do refunds work?"},
        headers={"X-Trace-Id": "bad/../../id with spaces"},
    )
    minted = bad.headers["X-Trace-Id"]
    assert minted != "bad/../../id with spaces"
    assert len(minted) == 16


def test_router_fallback_records_failed_and_winning_provider_spans(
    store, embedder
):
    from app.routing import health_registry

    health_registry.reset()
    cfg = Settings(
        llm_provider="ollama",
        ollama_host="http://127.0.0.1:9",  # dead port -> fallback
        llm_fallbacks="fake",
        cache_enabled=False,
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        resp = c.post("/ask", json={"question": "How do refunds work?"})
        assert resp.status_code == 200
        trace = c.get(f"/traces/{resp.headers['X-Trace-Id']}").json()

    assert trace["status"] == "ok"  # fallback rescued the request
    by_name = {s["name"]: s for s in trace["spans"]}
    assert by_name["provider.ollama"]["status"] == "error"
    assert by_name["provider.ollama"]["error"]
    assert by_name["provider.fake"]["status"] == "ok"
    assert by_name["router.generate"]["output"]["provider"] == "fake"
    health_registry.reset()


@pytest.mark.parametrize("engine", ["loop", "graph"])
def test_agent_ticket_traces_every_stage_for_both_engines(
    engine, store, embedder
):
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        agent_engine=engine,
        agent_dry_run=True,
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        unapproved = c.post("/agent/tickets", json={
            "title": "Forgot my password",
            "body": "Reset link not working",
            "approve": False,
        })
        t1 = c.get(f"/traces/{unapproved.headers['X-Trace-Id']}").json()
        stages_1 = [s["name"] for s in t1["spans"]]
        assert "agent.ticket" in stages_1
        assert "agent.classify" in stages_1
        assert "agent.retrieve" in stages_1
        assert "retrieval.search" in stages_1
        assert "agent.draft" in stages_1
        assert "agent.approval_gate" in stages_1
        assert "agent.act" not in stages_1  # gate blocked execution

        approved = c.post("/agent/tickets", json={
            "title": "Forgot my password",
            "body": "Reset link not working",
            "approve": True,
        })
        t2 = c.get(f"/traces/{approved.headers['X-Trace-Id']}").json()
        stages_2 = [s["name"] for s in t2["spans"]]
        assert "agent.act" in stages_2


def test_traces_list_filtering_eviction_and_disable_flag(store, embedder):
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        trace_max_entries=2,
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        r1 = c.get("/search", params={"q": "refund"})
        c.post("/ask", json={"question": "How do refunds work?"})
        c.post("/ingest", json={})  # 422 -> status="error"

        # Ring buffer size 2 evicted the oldest (r1)
        assert c.get(f"/traces/{r1.headers['X-Trace-Id']}").status_code == 404
        listing = c.get("/traces").json()
        assert listing["total"] == 2
        errors_only = c.get("/traces", params={"status": "error"}).json()
        assert len(errors_only["traces"]) == 1
        assert errors_only["traces"][0]["name"] == "ingest"

    # TRACE_ENABLED=false stops recording completely
    off_cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        trace_enabled=False,
        rate_limit_per_min=10000,
    )
    trace_store.reset()
    off_app = create_app(settings=off_cfg, store=store, embedder=embedder)
    with TestClient(off_app) as c:
        resp = c.post("/ask", json={"question": "How do refunds work?"})
        assert resp.status_code == 200
        assert c.get("/traces").json()["total"] == 0


def test_langfuse_receives_child_stage_spans_when_configured(
    monkeypatch, store, embedder
):
    import app.tracing as tracing

    fake_module = types.ModuleType("langfuse")
    fake_module.Langfuse = _FakeLangfuse
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "_client_tried", False)

    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
        cache_enabled=False,
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        resp = c.post("/ask", json={"question": "How do refunds work?"})
        assert resp.status_code == 200

    lf = _FakeLangfuse.instances[-1]
    assert [t.name for t in lf.traces] == ["ask"]
    assert [s.name for s in lf.spans] == [
        "rag.ask",
        "retrieval.search",
        "router.generate",
        "provider.fake",
    ]
    assert lf.flushes >= 1
