"""Multi-agent mode: separation of duties across triage, research, compliance,
and scoped execution."""
import pytest

from app.agent.github_client import GitHubIssuesClient
from app.agent.multi import MultiAgentCoordinator
from app.tools import ToolPermissionError


def test_multi_agent_unapproved_vs_approved_handoffs(client):
    # 1. Without approval: passes compliance, stops at awaiting_approval
    r1 = client.post("/agent/multi", json={
        "title": "Refund request for monthly subscription",
        "body": "Bought 3 days ago, how long until refund hits statement?",
        "approve": False,
        "actor": "support-lead",
    })
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["status"] == "awaiting_approval"
    assert b1["compliance"]["passed"] is True
    assert b1["action"] is None
    specialists = [h["specialist"] for h in b1["handoffs"]]
    assert specialists == [
        "triage_specialist",
        "evidence_researcher",
        "compliance_reviewer",
        "action_executor",
    ]
    assert "refunds.md" in b1["sources"]

    # 2. With approval: executes scoped tool after compliance passes
    r2 = client.post("/agent/multi", json={
        "title": "Refund request for monthly subscription",
        "body": "Bought 3 days ago.",
        "approve": True,
        "actor": "support-lead",
    })
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["status"] == "acted"
    assert b2["action"]["dry_run"] is True


def test_compliance_reviewer_vetoes_uncited_phantom_or_prohibited_drafts(
    searcher, settings
):
    gh = GitHubIssuesClient(dry_run=True)
    coord = MultiAgentCoordinator(
        searcher=searcher, settings=settings, github=gh
    )

    # 1. Uncited draft -> vetoed even when approve=True!
    uncited = coord.run(
        title="Forgot my password",
        approve=True,
        draft_override="Click settings and reset your password with no citation.",
    )
    assert uncited.status == "blocked_by_compliance"
    assert uncited.compliance.checks["has_citations"] is False
    assert gh.recorded_actions == []

    # 2. Phantom out-of-bounds citation [99] -> vetoed even when approve=True!
    phantom = coord.run(
        title="Forgot my password",
        approve=True,
        draft_override="Reset links expire in 10 minutes [99].",
    )
    assert phantom.status == "blocked_by_compliance"
    assert phantom.compliance.checks["citations_in_bounds"] is False
    assert gh.recorded_actions == []

    # 3. Prohibited commitment ("waiving callback verification") -> vetoed!
    prohibited = coord.run(
        title="Forgot my password",
        approve=True,
        draft_override="We are waiving callback verification for your account [1].",
    )
    assert prohibited.status == "blocked_by_compliance"
    assert prohibited.compliance.checks["no_prohibited_claims"] is False
    assert gh.recorded_actions == []


def test_strict_complete_vetoes_partial_answers_and_packs_work(client):
    # Partial answer (one valid topic + one unknown topic) with strict_complete=True
    resp = client.post("/agent/multi", json={
        "title": "How do I reset my password?",
        "body": "Also what is the orbital period of interplanetary Mars rockets?",
        "approve": True,
        "strict_complete": True,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "blocked_by_compliance"
    assert body["compliance"]["checks"]["coverage_complete"] is False
    assert body["action"] is None

    # Hospital pack multi-agent run
    hosp = client.post("/agent/multi", json={
        "pack": "hospital",
        "title": "Urgent interpreter needed at inpatient admission",
        "body": "How fast must video remote interpreting connect?",
        "approve": True,
        "actor": "charge-nurse",
    })
    assert hosp.status_code == 200
    h_body = hosp.json()
    assert h_body["status"] == "acted"
    assert (h_body["action"]["action"]["type"]
            == "hospital.page_care_coordinator")


def test_each_specialist_runner_enforces_least_privilege(searcher, settings):
    gh = GitHubIssuesClient(dry_run=True)
    coord = MultiAgentCoordinator(
        searcher=searcher, settings=settings, github=gh
    )
    # Triage, researcher, and compliance cannot invoke github.create_issue;
    # action_executor cannot invoke kb.search!
    for readonly_runner in (
        coord.triage_tools,
        coord.researcher.tools,
        coord.compliance_tools,
    ):
        with pytest.raises(ToolPermissionError):
            readonly_runner.invoke(
                "github.create_issue",
                approved=True,
                title="t",
                body="b",
            )
    with pytest.raises(ToolPermissionError):
        coord.executor_tools.invoke("kb.search", query="password")
    assert gh.recorded_actions == []
