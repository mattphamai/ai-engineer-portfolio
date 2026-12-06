"""Gilia MCP server — built with the official `mcp` Python package
(FastMCP, stdio and authenticated SSE/HTTP transports).

Tools:
  - search_kb(query, top_k, auth_token=""): hybrid search over the KB.
  - get_ticket_draft(title, body, auth_token=""): classify + retrieve + draft
    a support reply. Read-only by design — drafting never files or modifies a
    ticket; acting stays behind the agent's human approval gate (app/agent).
  - post_support_update(text, channel, auth_token=""): post an update to Slack
    via the Slack connector (requires `write` MCP scope). Dry-run by default
    (SLACK_DRY_RUN) — a real post needs a bot token AND dry-run explicitly off.
  - list_slack_channels(auth_token=""): channels the Slack connector can see.

Authentication (`mcp_server/auth.py`):
  - Dev mode when `GILIA_MCP_API_KEY` and `GILIA_MCP_TOKENS` are unset.
  - When set, every tool call verifies caller identity and read/write scope
    before running, and failed or mutating calls land in the audit log.
"""
from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from app.agent.agent import SupportAgent
from app.audit import AuditLog
from app.config import Settings
from app.connectors.slack_client import SlackClient
from app.ingestion.pipeline import ingest_directory
from app.retrieval.embeddings import FakeEmbedder, get_embedder
from app.retrieval.search import HybridSearcher
from app.retrieval.store import InMemoryStore
from mcp_server.auth import MCPAuthenticator, MCPAuthMiddleware

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_searcher(settings: Settings | None = None) -> HybridSearcher:
    settings = settings or Settings.from_env()
    store = InMemoryStore()
    embedder = (get_embedder(settings)
                if os.environ.get("GILIA_EMBEDDER") == "st"
                else FakeEmbedder())
    kb_dir = os.environ.get(
        "GILIA_KB_DIR", str(PROJECT_ROOT / "data" / "sample_kb")
    )
    ingest_directory(kb_dir, store, embedder,
                     settings.chunk_size, settings.chunk_overlap)
    return HybridSearcher(store=store, embedder=embedder)


def create_mcp_server(
    settings: Settings | None = None,
    searcher: HybridSearcher | None = None,
    slack: SlackClient | None = None,
    audit_log: AuditLog | None = None,
    authenticator: MCPAuthenticator | None = None,
) -> tuple[FastMCP, dict]:
    """Construct a FastMCP server and its wired governance dependencies."""
    cfg = settings or Settings.from_env()
    audit = audit_log or AuditLog.from_settings(cfg)
    auth = authenticator or MCPAuthenticator.from_settings(
        cfg, audit_log=audit
    )
    kb_searcher = searcher or build_searcher(cfg)
    slack_client = slack or SlackClient(
        token=cfg.slack_bot_token,
        channel=cfg.slack_channel,
        dry_run=cfg.slack_dry_run,
    )
    agent = SupportAgent(
        searcher=kb_searcher,
        settings=cfg,
        slack=slack_client,
        audit_log=audit,
    )

    server = FastMCP("gilia-kb")

    @server.tool()
    def search_kb(query: str, top_k: int = 5, auth_token: str = "") -> list[dict]:
        """Search the Gilia support knowledge base (hybrid vector + keyword).

        Returns ranked chunks with their source article names — use the source
        names as citations."""
        auth.authorize_tool(
            "search_kb", auth_token=auth_token, mutating=False, raw_input=query
        )
        results = kb_searcher.search(query, top_k=top_k)
        return [
            {
                "source": r.chunk.source,
                "title": r.chunk.title,
                "chunk_id": r.chunk.chunk_id,
                "text": r.chunk.text,
                "score": round(r.score, 6),
            }
            for r in results
        ]

    @server.tool()
    def get_ticket_draft(
        title: str, body: str = "", auth_token: str = ""
    ) -> dict:
        """Classify a support ticket and draft a reply from the knowledge base.

        Read-only: returns the category, priority, draft text, and sources.
        Nothing is filed or sent — a human approves before any action."""
        principal = auth.authorize_tool(
            "get_ticket_draft",
            auth_token=auth_token,
            mutating=False,
            raw_input=title,
        )
        result = agent.process_ticket(
            title=title,
            body=body,
            approve=False,
            actor=f"mcp:{principal.client_id}",
        )
        return {
            "category": result.category,
            "priority": result.priority,
            "draft": result.draft,
            "sources": result.sources,
            "status": result.status,
            "steps": result.steps,
        }

    @server.tool()
    def post_support_update(
        text: str, channel: str = "", auth_token: str = ""
    ) -> dict:
        """Post a support update to Slack (default channel from SLACK_CHANNEL).

        Requires `write` MCP scope. Dry-run by default: the post is recorded
        and returned, not sent. A real post needs SLACK_BOT_TOKEN set and
        SLACK_DRY_RUN=false."""
        principal = auth.authorize_tool(
            "post_support_update",
            auth_token=auth_token,
            mutating=True,
            raw_input=text,
        )
        res = slack_client.post_message(text, channel=channel)
        audit.record(
            agent="mcp_server",
            event_type="tool_call",
            decision="allowed",
            raw_input=text,
            actor=f"mcp:{principal.client_id}",
            approved=True,
            tool="post_support_update",
            dry_run=bool(res.get("dry_run")),
            details={"channel": channel or slack_client.channel},
        )
        return res

    @server.tool()
    def list_slack_channels(auth_token: str = "") -> list[dict]:
        """List the Slack channels the connector can post to. In dry-run
        mode (no token) this returns just the configured default channel."""
        auth.authorize_tool(
            "list_slack_channels", auth_token=auth_token, mutating=False
        )
        return slack_client.list_channels()

    deps = {
        "settings": cfg,
        "searcher": kb_searcher,
        "agent": agent,
        "slack": slack_client,
        "audit": audit,
        "auth": auth,
    }
    return server, deps


def create_authenticated_sse_app(
    server: FastMCP, authenticator: MCPAuthenticator
):
    """Wrap FastMCP's SSE ASGI app with Bearer / X-MCP-Token authentication."""
    return MCPAuthMiddleware(server.sse_app(), authenticator)


_settings = Settings.from_env()
mcp, _deps = create_mcp_server(settings=_settings)
_searcher = _deps["searcher"]
_agent = _deps["agent"]
_slack = _deps["slack"]
_auth = _deps["auth"]


if __name__ == "__main__":
    mcp.run(transport="stdio")
