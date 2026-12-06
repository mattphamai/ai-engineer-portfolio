"""Research agent mode: multi-subquestion decomposition, cross-doc synthesis,
explicit evidence gaps, and enforced read-only tool scope."""
import pytest

from app.agent.github_client import GitHubIssuesClient
from app.agent.research import ResearchAgent, decompose_question
from app.tools import ToolPermissionError, build_default_registry


def test_question_decomposer_splits_compound_questions():
    subs = decompose_question(
        "How do I reset my password? What is the refund window; "
        "and how do I delete my account?"
    )
    assert len(subs) == 3
    assert "password" in subs[0].lower()
    assert "refund" in subs[1].lower()
    assert "delete" in subs[2].lower()


def test_research_agent_synthesizes_across_multiple_articles(client):
    resp = client.post("/agent/research", json={
        "question": (
            "How do I reset my password? "
            "How many days do I have to request a refund on a monthly plan?"
        ),
        "actor": "analyst-1",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "complete"
    assert body["refused"] is False
    assert body["gaps"] == []
    assert len(body["subquestions"]) == 2
    assert all(sq["covered"] is True for sq in body["subquestions"])

    # Pulls evidence from BOTH distinct documents
    sub_sources = {s for sq in body["subquestions"] for s in sq["sources"]}
    assert "password-reset.md" in sub_sources
    assert "refunds.md" in sub_sources
    assert body["citations"]


def test_research_agent_flags_partial_evidence_gaps_honestly(client):
    resp = client.post("/agent/research", json={
        "question": (
            "How do I reset my password? "
            "What is the orbital period of interplanetary Mars rockets?"
        ),
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "partial"
    assert body["refused"] is False
    assert len(body["gaps"]) == 1
    assert "Mars rocket" in body["gaps"][0]
    assert "Not covered in approved documents:" in body["answer"]


def test_research_agent_refuses_when_all_subquestions_lack_evidence(client):
    resp = client.post("/agent/research", json={
        "question": (
            "What is the boiling point of osmium? "
            "Who won the 1930 World Cup?"
        ),
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "refused"
    assert body["refused"] is True
    assert len(body["gaps"]) == 2
    assert body["citations"] == []


def test_research_agent_supports_domain_packs_and_blocks_write_tools(
    client, searcher, settings
):
    # Banking pack multi-part research
    resp = client.post("/agent/research", json={
        "pack": "banking",
        "question": (
            "What is the daily online wire limit? "
            "What is the $50 overdraft cushion rule?"
        ),
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "complete"
    sources = {s for sq in body["subquestions"] for s in sq["sources"]}
    assert "wire-transfers-and-limits.md" in sources
    assert "overdraft-and-fee-schedule.md" in sources

    # ResearchAgent's ScopedToolRunner physically rejects write tools
    gh = GitHubIssuesClient(dry_run=True)
    reg = build_default_registry(searcher=searcher, github=gh)
    agent = ResearchAgent(
        searcher=searcher, settings=settings, tool_registry=reg
    )
    with pytest.raises(ToolPermissionError):
        agent.tools.invoke(
            "github.create_issue",
            approved=True,
            title="Attempted write",
            body="Should never execute",
        )
    assert gh.recorded_actions == []
