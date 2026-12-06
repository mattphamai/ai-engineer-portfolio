"""Python SDK (`gilia_sdk`): typed client, trace propagation, domain packs,
approval defaults, and typed error hierarchy."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from gilia_sdk import (
    GiliaAuthError,
    GiliaClient,
    GiliaNotFoundError,
    GiliaPermissionError,
)


def test_sdk_end_to_end_ask_packs_tickets_research_multi_trace_and_audit(
    client,
):
    sdk = GiliaClient(actor="sdk-integration", http_client=client)

    health = sdk.health()
    assert health["status"] == "ok"

    # 1. Citation-first ask + custom trace_id correlation
    ans = sdk.ask("How do refunds work?", trace_id="sdk-trace-001")
    assert ans.refused is False
    assert ans.citations[0].source == "refunds.md"
    assert ans.trace_id == "sdk-trace-001"
    trace = sdk.get_trace("sdk-trace-001")
    assert trace["name"] == "ask"

    # 2. Domain pack ask + governed ticket (defaults to approve=False)
    bank_ans = sdk.ask(
        "What is the daily online wire limit?", pack="banking"
    )
    assert bank_ans.refused is False
    assert bank_ans.pack == "banking"

    unapproved = sdk.submit_ticket(
        "Unauthorized debit charge",
        "Noticed unknown $200 debit today.",
        pack="banking",
    )
    assert unapproved.status == "awaiting_approval"
    assert unapproved.action is None

    approved = sdk.submit_ticket(
        "Unauthorized debit charge",
        "Noticed unknown $200 debit today.",
        pack="banking",
        approve=True,
    )
    assert approved.status == "acted"
    assert approved.action["dry_run"] is True

    # 3. Research + Multi-agent
    res = sdk.research(
        "How do I reset my password? How long do refunds take?"
    )
    assert res.status == "complete"
    assert len(res.subquestions) == 2

    ma = sdk.multi_agent(
        "Forgot my password", "Reset link expired.", approve=True
    )
    assert ma.status == "acted"
    assert ma.compliance["passed"] is True

    # 4. Audit trail attributes actor="sdk-integration" and verifies cleanly
    audit = sdk.list_audit(limit=10)
    assert any(e["actor"] == "sdk-integration" for e in audit["entries"])
    assert sdk.verify_audit()["valid"] is True


def test_sdk_maps_401_403_and_404_to_typed_exceptions(
    store, embedder, tmp_path
):
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        api_key="sdk-secret",
        agent_allowed_tools="kb.search",  # blocks github.create_issue
        audit_log_path=str(tmp_path / "sdk-err.jsonl"),
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as http:
        bad_auth = GiliaClient(api_key="wrong", http_client=http)
        with pytest.raises(GiliaAuthError) as exc_401:
            bad_auth.ask("How do refunds work?")
        assert exc_401.value.status_code == 401

        authed = GiliaClient(api_key="sdk-secret", http_client=http)
        with pytest.raises(GiliaNotFoundError):
            authed.ask("Question", pack="nonexistent_pack")

        with pytest.raises(GiliaPermissionError) as exc_403:
            authed.submit_ticket("Refund", "Please refund", approve=True)
        assert exc_403.value.status_code == 403
