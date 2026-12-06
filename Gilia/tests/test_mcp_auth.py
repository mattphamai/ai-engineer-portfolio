"""MCP authentication: constant-time token checks, read/write client scopes,
stdio + ASGI HTTP Bearer enforcement, and audit logging."""
import asyncio

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from app.audit import AuditLog
from app.config import Settings
from app.connectors.slack_client import SlackClient
from mcp_server.auth import (
    MCPAuthenticator,
    MCPAuthError,
    MCPAuthMiddleware,
    MCPScopeError,
    _current_principal,
)
from mcp_server.server import create_mcp_server


def test_mcp_dev_mode_allows_unauthenticated_calls(searcher, tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    cfg = Settings(llm_provider="fake", llm_fallbacks="")
    server, _ = create_mcp_server(
        settings=cfg, searcher=searcher, audit_log=audit
    )
    res = asyncio.run(server.call_tool("search_kb", {"query": "refund"}))
    assert res  # dev mode works out of the box when no MCP keys are set


def test_mcp_shared_key_blocks_missing_or_wrong_token(searcher, tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    slack = SlackClient(dry_run=True)
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        mcp_api_key="mcp-top-secret",
    )
    server, _ = create_mcp_server(
        settings=cfg, searcher=searcher, slack=slack, audit_log=audit
    )

    # Missing token -> rejected and audited
    with pytest.raises((MCPAuthError, ToolError)):
        asyncio.run(server.call_tool("search_kb", {"query": "refund"}))

    # Wrong token -> rejected and audited
    with pytest.raises((MCPAuthError, ToolError)):
        asyncio.run(server.call_tool(
            "search_kb", {"query": "refund", "auth_token": "wrong"}
        ))

    denied = audit.list(event_type="tool_denied")
    assert len(denied) == 2
    assert all(d["details"]["reason"] == "mcp_auth_failed" for d in denied)

    # Valid token -> succeeds on both read and write tools
    ok = asyncio.run(server.call_tool(
        "post_support_update",
        {"text": "All clear", "auth_token": "mcp-top-secret"},
    ))
    assert ok
    assert len(slack.recorded_actions) == 1
    calls = audit.list(event_type="tool_call")
    assert len(calls) == 1
    assert calls[0]["actor"] == "mcp:mcp-default"


def test_mcp_scoped_tokens_enforce_read_vs_write(
    searcher, tmp_path, monkeypatch
):
    audit = AuditLog(tmp_path / "audit.jsonl")
    slack = SlackClient(dry_run=True)
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        mcp_tokens="ide-reader:tok-ro:read,ops-admin:tok-rw:read+write",
    )
    server, deps = create_mcp_server(
        settings=cfg, searcher=searcher, slack=slack, audit_log=audit
    )
    auth: MCPAuthenticator = deps["auth"]

    # Direct unit checks on MCPAuthenticator exceptions
    p_ro = auth.authorize_tool("search_kb", auth_token="tok-ro")
    assert p_ro.client_id == "ide-reader"
    with pytest.raises(MCPScopeError, match="ide-reader"):
        auth.authorize_tool(
            "post_support_update", auth_token="tok-ro", mutating=True
        )

    # Via FastMCP tool dispatch using GILIA_MCP_CLIENT_TOKEN env var
    monkeypatch.setenv("GILIA_MCP_CLIENT_TOKEN", "tok-ro")
    draft = asyncio.run(server.call_tool(
        "get_ticket_draft", {"title": "Forgot my password"}
    ))
    assert draft

    with pytest.raises((MCPScopeError, ToolError)):
        asyncio.run(server.call_tool(
            "post_support_update", {"text": "Unauthorized write"}
        ))
    assert slack.recorded_actions == []

    # Switching to ops-admin write token allows post_support_update
    monkeypatch.setenv("GILIA_MCP_CLIENT_TOKEN", "tok-rw")
    asyncio.run(server.call_tool(
        "post_support_update", {"text": "Authorized write"}
    ))
    assert len(slack.recorded_actions) == 1
    assert audit.verify()["valid"] is True


def test_mcp_asgi_middleware_authenticates_bearer_and_propagates_principal(
    tmp_path
):
    audit = AuditLog(tmp_path / "audit.jsonl")
    auth = MCPAuthenticator(
        scoped_tokens="web-mcp:bearer-123:read",
        audit_log=audit,
    )

    async def whoami(_request):
        principal = _current_principal.get()
        return JSONResponse({
            "client_id": principal.client_id if principal else None,
            "scopes": sorted(principal.scopes) if principal else [],
        })

    inner = Starlette(routes=[Route("/sse", whoami)])
    wrapped = MCPAuthMiddleware(inner, auth)

    with TestClient(wrapped) as c:
        assert c.get("/sse").status_code == 401
        assert c.get(
            "/sse", headers={"Authorization": "Bearer wrong"}
        ).status_code == 401
        ok = c.get("/sse", headers={"Authorization": "Bearer bearer-123"})
        assert ok.status_code == 200
        assert ok.json() == {"client_id": "web-mcp", "scopes": ["read"]}
        ok2 = c.get("/sse", headers={"X-MCP-Token": "bearer-123"})
        assert ok2.status_code == 200
