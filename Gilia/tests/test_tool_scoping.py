"""Tool scoping: per-agent tool permissions enforced in Python code."""
import pytest
from fastapi.testclient import TestClient

from app.agent.github_client import GitHubIssuesClient
from app.audit import AuditLog
from app.config import Settings
from app.connectors.slack_client import SlackClient
from app.main import create_app
from app.tools import (
    AgentToolPolicy,
    ScopedToolRunner,
    ToolApprovalRequiredError,
    ToolPermissionError,
    UnknownToolError,
    build_default_registry,
)


def test_readonly_agent_cannot_call_mutating_tools(searcher, tmp_path):
    github = GitHubIssuesClient(dry_run=True)
    slack = SlackClient(dry_run=True)
    audit = AuditLog(tmp_path / "audit.jsonl")
    registry = build_default_registry(
        searcher=searcher, github=github, slack=slack,
    )
    runner = ScopedToolRunner(
        registry=registry,
        policy=AgentToolPolicy.from_names("research", ["kb.search"]),
        audit_log=audit,
    )

    # Read-only kb.search works without approval
    hits = runner.invoke("kb.search", query="password reset", top_k=3)
    assert hits and hits[0]["source"] == "password-reset.md"

    # Even with approved=True, out-of-scope write tools are blocked in code
    with pytest.raises(ToolPermissionError, match="not permitted"):
        runner.invoke(
            "github.create_issue",
            approved=True,
            actor="research-worker",
            title="Escalation",
            body="Body",
        )
    assert github.recorded_actions == []

    with pytest.raises(ToolPermissionError, match="not permitted"):
        runner.invoke(
            "slack.post_message",
            approved=True,
            text="hi",
        )
    assert slack.recorded_actions == []

    denied = audit.list(event_type="tool_denied")
    assert len(denied) == 2
    assert {d["tool"] for d in denied} == {
        "github.create_issue", "slack.post_message"
    }
    assert audit.verify()["valid"] is True


def test_mutating_tool_requires_approval_even_when_in_scope(
    searcher, tmp_path
):
    github = GitHubIssuesClient(dry_run=True)
    audit = AuditLog(tmp_path / "audit.jsonl")
    registry = build_default_registry(searcher=searcher, github=github)
    runner = ScopedToolRunner(
        registry=registry,
        policy=AgentToolPolicy.from_names(
            "support_ops", ["kb.search", "github.create_issue"]
        ),
        audit_log=audit,
    )

    with pytest.raises(ToolApprovalRequiredError, match="approved=True"):
        runner.invoke(
            "github.create_issue",
            approved=False,
            title="Escalation",
            body="Body",
        )
    assert github.recorded_actions == []
    assert audit.list(event_type="tool_denied")[0]["details"]["reason"] == (
        "mutating_tool_requires_approval"
    )

    # With approved=True, execution succeeds and records tool_call
    res = runner.invoke(
        "github.create_issue",
        approved=True,
        actor="ops-lead",
        title="Escalation",
        body="Body",
    )
    assert res["dry_run"] is True
    assert len(github.recorded_actions) == 1
    assert len(audit.list(event_type="tool_call")) == 1


def test_unknown_tool_rejected_and_audited(searcher, tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    registry = build_default_registry(searcher=searcher)
    runner = ScopedToolRunner(
        registry=registry,
        policy=AgentToolPolicy.from_names("support_ops", ["kb.search", "shell.exec"]),
        audit_log=audit,
    )
    with pytest.raises(UnknownToolError):
        runner.invoke("shell.exec", approved=True)
    assert audit.list(event_type="tool_denied")[0]["details"]["reason"] == (
        "unknown_tool"
    )


@pytest.mark.parametrize("engine", ["loop", "graph"])
def test_api_enforces_per_agent_tool_scope_for_both_engines(
    engine, store, embedder, tmp_path
):
    # Allow kb.search + github.create_issue, but NOT slack.post_message
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        agent_engine=engine,
        agent_allowed_tools="kb.search,github.create_issue",
        audit_log_path=str(tmp_path / f"scope-{engine}.jsonl"),
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        tools_view = c.get("/tools").json()
        assert tools_view["policies"]["support_ops"] == [
            "github.create_issue", "kb.search"
        ]
        assert tools_view["policies"]["research"] == ["kb.search"]

        # Standard GitHub ticket creation succeeds (in scope + approved)
        ok = c.post("/agent/tickets", json={
            "title": "Refund monthly plan",
            "approve": True,
            "notify_slack": False,
        })
        assert ok.status_code == 200
        assert ok.json()["status"] == "acted"

        # Requesting notify_slack=True attempts slack.post_message -> 403 Forbidden
        blocked = c.post("/agent/tickets", json={
            "title": "Refund monthly plan",
            "approve": True,
            "notify_slack": True,
        })
        assert blocked.status_code == 403
        assert "slack.post_message" in blocked.json()["detail"]

        denied = c.get("/audit", params={"event_type": "tool_denied"}).json()
        assert len(denied["entries"]) == 1
        assert denied["entries"][0]["tool"] == "slack.post_message"


def test_agent_blocked_from_kb_search_when_scope_is_none(
    store, embedder, tmp_path
):
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        agent_allowed_tools="none",
        audit_log_path=str(tmp_path / "none.jsonl"),
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    with TestClient(app) as c:
        resp = c.post("/agent/tickets", json={
            "title": "Forgot my password",
            "approve": False,
        })
        assert resp.status_code == 403
        assert "kb.search" in resp.json()["detail"]
