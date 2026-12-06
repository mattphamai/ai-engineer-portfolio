"""Agent audit log: append-only JSONL ledger + SHA-256 tamper detection."""
import json

import pytest
from fastapi.testclient import TestClient

from app.audit import GENESIS_HASH, AuditLog
from app.config import Settings
from app.main import create_app


def test_audit_log_records_unapproved_and_approved_runs(client):
    # 1. Unapproved ticket: 1 agent_run (awaiting_approval), 0 tool_call rows
    r1 = client.post(
        "/agent/tickets",
        json={
            "title": "Forgot my password",
            "body": "Reset email not arriving.",
            "approve": False,
        },
        headers={"X-Actor": "triage-bot"},
    )
    assert r1.status_code == 200
    trace_1 = r1.headers["X-Trace-Id"]

    audit_1 = client.get("/audit").json()
    assert audit_1["total"] == 1
    e1 = audit_1["entries"][0]
    assert e1["event_type"] == "agent_run"
    assert e1["decision"] == "awaiting_approval"
    assert e1["approved"] is False
    assert e1["actor"] == "triage-bot"
    assert e1["tool"] is None
    assert e1["trace_id"] == trace_1
    assert "password-reset.md" in e1["sources"]
    assert e1["prev_hash"] == GENESIS_HASH

    # 2. Approved ticket: 1 tool_call + 1 agent_run (acted), linked by hash
    r2 = client.post(
        "/agent/tickets",
        json={
            "title": "Refund request for monthly plan",
            "body": "Purchased 2 days ago.",
            "approve": True,
            "actor": "alice@ops",
        },
    )
    assert r2.status_code == 200
    trace_2 = r2.headers["X-Trace-Id"]

    audit_2 = client.get("/audit").json()
    assert audit_2["total"] == 3  # seq 1 (run1), seq 2 (tool_call), seq 3 (run2)
    run2 = audit_2["entries"][0]
    tool2 = audit_2["entries"][1]
    assert run2["decision"] == "acted"
    assert run2["actor"] == "alice@ops"
    assert run2["trace_id"] == trace_2
    assert tool2["event_type"] == "tool_call"
    assert tool2["tool"] == "github.create_issue"
    assert tool2["dry_run"] is True
    assert tool2["trace_id"] == trace_2

    verify = client.get("/audit/verify").json()
    assert verify == {
        "valid": True,
        "entries": 3,
        "head_hash": run2["entry_hash"],
    }


@pytest.mark.parametrize("engine", ["loop", "graph"])
def test_audit_log_captures_both_agent_engines(
    engine, store, embedder, tmp_path
):
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        agent_engine=engine,
        audit_log_path=str(tmp_path / f"audit-{engine}.jsonl"),
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        c.post("/agent/tickets", json={
            "title": "How do refunds work?",
            "approve": True,
        })
        entries = c.get("/audit").json()["entries"]
        assert len(entries) == 2
        assert entries[0]["details"]["engine"] == engine
        assert c.get("/audit/verify").json()["valid"] is True


def test_audit_filtering_by_event_type_and_decision(client):
    client.post("/agent/tickets", json={
        "title": "Forgot password",
        "approve": False,
    })
    client.post("/agent/tickets", json={
        "title": "Refund monthly plan",
        "approve": True,
    })

    tools = client.get("/audit", params={"event_type": "tool_call"}).json()
    assert len(tools["entries"]) == 1
    assert tools["entries"][0]["tool"] == "github.create_issue"

    awaiting = client.get(
        "/audit", params={"decision": "awaiting_approval"}
    ).json()
    assert len(awaiting["entries"]) == 1


def test_audit_chain_detects_payload_edit_and_row_deletion(tmp_path):
    ledger_path = tmp_path / "audit.jsonl"
    log = AuditLog(ledger_path)
    log.record(agent="support_ops", event_type="agent_run",
               decision="awaiting_approval", raw_input="first")
    log.record(agent="support_ops", event_type="tool_call",
               decision="allowed", raw_input="second",
               approved=True, tool="github.create_issue", dry_run=True)
    log.record(agent="support_ops", event_type="agent_run",
               decision="acted", raw_input="second", approved=True)

    assert log.verify()["valid"] is True

    # 1. Tamper with entry 2's approved field in-place without updating hashes
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    tampered_lines = list(lines)
    row2 = json.loads(tampered_lines[1])
    row2["actor"] = "forged-approver"
    tampered_lines[1] = json.dumps(row2)
    ledger_path.write_text("\n".join(tampered_lines) + "\n", encoding="utf-8")

    v1 = log.verify()
    assert v1["valid"] is False
    assert v1["broken_at_seq"] == 2
    assert "entry_hash mismatch" in v1["reason"]

    # 2. Delete middle entry completely -> sequence gap caught
    ledger_path.write_text(f"{lines[0]}\n{lines[2]}\n", encoding="utf-8")
    v2 = log.verify()
    assert v2["valid"] is False
    assert v2["broken_at_seq"] == 2
    assert "sequence gap" in v2["reason"]


def test_audit_survives_fresh_instance_and_enforces_api_key(
    store, embedder, tmp_path
):
    ledger_path = tmp_path / "shared-audit.jsonl"
    first = AuditLog(ledger_path)
    e1 = first.record(agent="support_ops", event_type="agent_run",
                      decision="no_evidence", raw_input="unknown topic")

    # A brand new AuditLog instance resumes seq and prev_hash from disk
    second = AuditLog(ledger_path)
    e2 = second.record(agent="support_ops", event_type="agent_run",
                       decision="awaiting_approval", raw_input="password")
    assert e2.seq == 2
    assert e2.prev_hash == e1.entry_hash
    assert second.verify()["valid"] is True

    # Auth check on /audit and /audit/verify when GILIA_API_KEY is configured
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        api_key="secret-key",
        audit_log_path=str(ledger_path),
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        assert c.get("/audit").status_code == 401
        assert c.get("/audit/verify").status_code == 401
        ok = c.get("/audit/verify", headers={"X-API-Key": "secret-key"})
        assert ok.status_code == 200
        assert ok.json()["valid"] is True
