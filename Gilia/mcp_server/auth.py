"""Authentication and per-client scope enforcement for the Gilia MCP server.

Supports both MCP transports without duplicating Gilia's audit model:
- **Stdio transport**: credentials come from an explicit `auth_token` tool
  argument or `GILIA_MCP_CLIENT_TOKEN` in the client environment.
- **HTTP / SSE ASGI transport**: `MCPAuthMiddleware` extracts `Authorization:
  Bearer <token>` or `X-MCP-Token`, rejects unauthenticated HTTP requests
  with `401`, and binds the verified `MCPPrincipal` into a `contextvars`
  slot read by every `@mcp.tool()` guard.

Token configuration (environment / `Settings`):
- Dev mode (both `GILIA_MCP_API_KEY` and `GILIA_MCP_TOKENS` empty): open,
  matching `GILIA_API_KEY` on the REST API, with a startup warning.
- `GILIA_MCP_API_KEY=<secret>`: single shared secret granting `read` + `write`.
- `GILIA_MCP_TOKENS="reader:sec1:read,ops:sec2:read+write"`: named clients
  with granular scopes (`read`, `write`, or explicit tool names like
  `search_kb`). Secrets are compared strictly with `hmac.compare_digest`.
"""
from __future__ import annotations

import contextvars
import hmac
import json
import os
from dataclasses import dataclass

from app.audit import AuditLog
from app.logging_config import get_logger

log = get_logger(__name__)

READ_TOOLS = frozenset({"search_kb", "get_ticket_draft", "list_slack_channels"})
WRITE_TOOLS = frozenset({"post_support_update"})


class MCPAuthError(PermissionError):
    """Missing or invalid MCP client token."""


class MCPScopeError(PermissionError):
    """Authenticated MCP client lacks permission for the requested tool."""


@dataclass(frozen=True)
class MCPPrincipal:
    client_id: str
    scopes: frozenset[str]  # e.g. {"read", "write"} or explicit tool names

    def allows_tool(self, tool_name: str, *, mutating: bool = False) -> bool:
        if "*" in self.scopes or tool_name in self.scopes:
            return True
        if mutating or tool_name in WRITE_TOOLS:
            return "write" in self.scopes
        return "read" in self.scopes or "write" in self.scopes


@dataclass(frozen=True)
class _TokenRecord:
    client_id: str
    secret: str
    scopes: frozenset[str]


_current_principal: contextvars.ContextVar[MCPPrincipal | None] = (
    contextvars.ContextVar("gilia_mcp_principal", default=None)
)


def parse_scoped_tokens(raw: str) -> list[_TokenRecord]:
    """Parse `client:secret:scope1+scope2,...` entries from GILIA_MCP_TOKENS."""
    out: list[_TokenRecord] = []
    if not raw or not raw.strip():
        return out
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"Invalid GILIA_MCP_TOKENS entry '{entry}'. "
                "Expected 'client_id:secret:scope1+scope2'."
            )
        client_id, secret, scope_str = (p.strip() for p in parts)
        if not client_id or not secret or not scope_str:
            raise ValueError(
                f"Invalid GILIA_MCP_TOKENS entry '{entry}': empty field."
            )
        scopes = frozenset(s.strip() for s in scope_str.split("+") if s.strip())
        out.append(_TokenRecord(client_id=client_id, secret=secret,
                                scopes=scopes))
    return out


class MCPAuthenticator:
    """Constant-time token verifier + per-tool scope guard + audit hook."""

    def __init__(
        self,
        *,
        shared_key: str = "",
        scoped_tokens: str = "",
        audit_log: AuditLog | None = None,
    ) -> None:
        self._records: list[_TokenRecord] = []
        if shared_key.strip():
            self._records.append(_TokenRecord(
                client_id="mcp-default",
                secret=shared_key.strip(),
                scopes=frozenset({"read", "write"}),
            ))
        self._records.extend(parse_scoped_tokens(scoped_tokens))
        self.audit_log = audit_log or AuditLog.from_settings()
        if not self.enabled:
            log.warning(
                "MCP auth is DISABLED (dev mode) — set GILIA_MCP_API_KEY or "
                "GILIA_MCP_TOKENS to require client tokens."
            )

    @classmethod
    def from_settings(cls, settings,
                      audit_log: AuditLog | None = None) -> "MCPAuthenticator":
        return cls(
            shared_key=getattr(settings, "mcp_api_key", ""),
            scoped_tokens=getattr(settings, "mcp_tokens", ""),
            audit_log=audit_log or AuditLog.from_settings(settings),
        )

    @property
    def enabled(self) -> bool:
        return bool(self._records)

    def authenticate_token(self, token: str | None) -> MCPPrincipal:
        if not self.enabled:
            return MCPPrincipal(
                client_id="dev-anonymous",
                scopes=frozenset({"read", "write"}),
            )
        candidate = (token or "").strip()
        if not candidate:
            raise MCPAuthError(
                "Missing MCP token. Pass `auth_token`, set "
                "GILIA_MCP_CLIENT_TOKEN, or send Authorization: Bearer <token>."
            )
        matched: _TokenRecord | None = None
        # Inspect every configured record so timing does not leak index early.
        for rec in self._records:
            if hmac.compare_digest(
                candidate.encode("utf-8"), rec.secret.encode("utf-8")
            ):
                matched = rec
        if matched is None:
            raise MCPAuthError("Invalid MCP token.")
        return MCPPrincipal(client_id=matched.client_id, scopes=matched.scopes)

    def authorize_tool(
        self,
        tool_name: str,
        *,
        auth_token: str = "",
        mutating: bool = False,
        raw_input: str = "",
    ) -> MCPPrincipal:
        """Verify caller identity and tool scope; audit failures and writes."""
        ctx_principal = _current_principal.get()
        effective_token = (
            auth_token.strip()
            or os.environ.get("GILIA_MCP_CLIENT_TOKEN", "").strip()
        )
        try:
            principal = (
                self.authenticate_token(effective_token)
                if (effective_token or ctx_principal is None)
                else ctx_principal
            )
        except MCPAuthError as exc:
            self.audit_log.record(
                agent="mcp_server",
                event_type="tool_denied",
                decision="denied",
                raw_input=raw_input,
                actor="unauthenticated",
                tool=tool_name,
                details={"reason": "mcp_auth_failed", "error": str(exc)},
            )
            raise

        if not principal.allows_tool(tool_name, mutating=mutating):
            self.audit_log.record(
                agent="mcp_server",
                event_type="tool_denied",
                decision="denied",
                raw_input=raw_input,
                actor=principal.client_id,
                tool=tool_name,
                details={
                    "reason": "mcp_scope_denied",
                    "scopes": sorted(principal.scopes),
                },
            )
            raise MCPScopeError(
                f"MCP client '{principal.client_id}' (scopes="
                f"{sorted(principal.scopes)}) is not permitted to call "
                f"'{tool_name}'."
            )
        return principal


class MCPAuthMiddleware:
    """ASGI wrapper enforcing Bearer / X-MCP-Token auth on HTTP/SSE MCP apps."""

    def __init__(self, app, authenticator: MCPAuthenticator) -> None:
        self.app = app
        self.authenticator = authenticator

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin1").lower(): v.decode("latin1")
            for k, v in scope.get("headers", [])
        }
        token = headers.get("x-mcp-token", "").strip()
        if not token:
            auth_hdr = headers.get("authorization", "")
            if auth_hdr.lower().startswith("bearer "):
                token = auth_hdr[7:].strip()

        try:
            principal = self.authenticator.authenticate_token(token)
        except MCPAuthError as exc:
            self.authenticator.audit_log.record(
                agent="mcp_server",
                event_type="tool_denied",
                decision="denied",
                raw_input=scope.get("path", ""),
                actor="unauthenticated",
                details={"reason": "mcp_http_auth_failed"},
            )
            body = json.dumps({"detail": str(exc)}).encode("utf-8")
            await send({
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            })
            await send({"type": "http.response.body", "body": body})
            return

        ctx_token = _current_principal.set(principal)
        try:
            await self.app(scope, receive, send)
        finally:
            _current_principal.reset(ctx_token)
