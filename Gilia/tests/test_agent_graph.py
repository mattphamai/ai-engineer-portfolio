"""Piece 4: the LangGraph engine must behave exactly like the loop.

Same scenarios as tests/test_agent.py, run against LangGraphAgent,
plus a parity test: both engines on the same ticket must agree on
category, priority, sources, and status.
"""
from app.agent.agent import SupportAgent
from app.agent.github_client import GitHubIssuesClient
from app.agent.graph_agent import LangGraphAgent


def test_graph_without_approval_takes_no_action(searcher, settings):
    github = GitHubIssuesClient(dry_run=True)
    agent = LangGraphAgent(searcher=searcher, settings=settings, github=github)
    result = agent.process_ticket(
        title="Can't sign in, forgot my password",
        body="The reset email never arrives.",
        approve=False,
    )
    assert result.status == "awaiting_approval"
    assert result.action is None
    assert github.recorded_actions == []
    assert result.category == "account_access"
    assert result.draft
    assert "password-reset.md" in result.sources
    assert any("approval gate" in s for s in result.steps)


def test_graph_with_approval_acts_in_dry_run(searcher, settings):
    github = GitHubIssuesClient(token="", repo="", dry_run=True)
    agent = LangGraphAgent(searcher=searcher, settings=settings, github=github)
    result = agent.process_ticket(
        title="Refund request for my monthly plan",
        body="I bought it 3 days ago and want a refund.",
        approve=True,
    )
    assert result.status == "acted"
    assert result.action is not None
    assert result.action["dry_run"] is True
    assert len(github.recorded_actions) == 1
    assert github.recorded_actions[0]["type"] == "create_issue"


def test_graph_no_evidence_path(searcher, settings):
    github = GitHubIssuesClient(dry_run=True)
    agent = LangGraphAgent(searcher=searcher, settings=settings, github=github)
    result = agent.process_ticket(
        title="Do you sponsor local five-a-side football tournaments",
        body="Asking for a friend who runs a league.",
        approve=True,
    )
    assert result.status == "no_evidence"
    assert result.action is None
    assert github.recorded_actions == []


def test_graph_parity_with_hand_rolled_loop(searcher, settings):
    title = "Can't sign in, forgot my password"
    body = "The reset email never arrives."
    loop = SupportAgent(searcher=searcher, settings=settings,
                        github=GitHubIssuesClient(dry_run=True))
    graph = LangGraphAgent(searcher=searcher, settings=settings,
                           github=GitHubIssuesClient(dry_run=True))
    a = loop.process_ticket(title=title, body=body, approve=False)
    b = graph.process_ticket(title=title, body=body, approve=False)
    assert (a.category, a.priority, a.sources, a.status) == \
           (b.category, b.priority, b.sources, b.status)
    assert a.draft == b.draft
