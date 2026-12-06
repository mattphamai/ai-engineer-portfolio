"""Zendesk-shaped ticket adapter — translates Zendesk v2 ticket/webhook
payloads into Gilia's governed workflow and back into Zendesk comment updates.

Safety contract (same pattern as GitHub and Slack connectors):
- **Dry-run by default** (`ZENDESK_DRY_RUN=true`), and sticky dry-run whenever
  `ZENDESK_SUBDOMAIN`, `ZENDESK_EMAIL`, or `ZENDESK_API_TOKEN` is missing.
- **Internal notes by default**: unapproved runs NEVER touch Zendesk and stage
  `comment.public = False`. Even approved runs post private internal notes
  unless `public_reply=True` is explicitly requested alongside `approve=True`.
- **Optional webhook HMAC verification**: when `ZENDESK_WEBHOOK_SECRET` is set,
  incoming `POST /adapters/zendesk/webhook` calls must carry a valid base64
  HMAC-SHA256 signature (`X-Zendesk-Webhook-Signature` over
  `timestamp + raw_body`).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.audit import AuditLog, sha256_text
from app.config import Settings
from app.logging_config import get_logger
from app.tools import AgentToolPolicy, ScopedToolRunner, ToolRegistry, ToolSpec
from app.tracing import start_span

log = get_logger(__name__)

_PRIORITY_MAP = {
    "high": "urgent",
    "medium": "normal",
    "low": "low",
}


class ZendeskSignatureError(PermissionError):
    """Webhook HMAC signature missing or invalid."""


def compute_zendesk_signature(
    secret: str, timestamp: str, raw_body: bytes
) -> str:
    """Zendesk webhook signing scheme: base64(HMAC-SHA256(secret, ts + body))."""
    mac = hmac.new(
        secret.encode("utf-8"),
        timestamp.encode("utf-8") + raw_body,
        hashlib.sha256,
    ).digest()
    return base64.b64encode(mac).decode("ascii")


def verify_zendesk_signature(
    secret: str,
    *,
    signature: str | None,
    timestamp: str | None,
    raw_body: bytes,
) -> None:
    if not secret:
        return
    if not signature or not timestamp:
        raise ZendeskSignatureError(
            "Missing X-Zendesk-Webhook-Signature or timestamp header."
        )
    expected = compute_zendesk_signature(secret, timestamp, raw_body)
    if not hmac.compare_digest(
        signature.strip().encode("utf-8"), expected.encode("utf-8")
    ):
        raise ZendeskSignatureError("Invalid Zendesk webhook signature.")


@dataclass
class ZendeskInboundTicket:
    ticket_id: int
    subject: str
    description: str = ""
    priority: str | None = None
    status: str = "new"
    tags: list[str] = field(default_factory=list)
    requester_email: str = ""
    requester_name: str = ""

    @classmethod
    def from_payload(cls, data: dict[str, Any]) -> "ZendeskInboundTicket":
        ticket = data.get("ticket") if isinstance(data.get("ticket"), dict) else data
        requester = ticket.get("requester") or {}
        raw_desc = (
            ticket.get("description")
            or (ticket.get("comment") or {}).get("body")
            or ""
        )
        return cls(
            ticket_id=int(ticket.get("id") or 0),
            subject=str(ticket.get("subject") or "").strip(),
            description=str(raw_desc).strip(),
            priority=(str(ticket["priority"]).lower()
                      if ticket.get("priority") else None),
            status=str(ticket.get("status") or "new"),
            tags=[str(t) for t in (ticket.get("tags") or [])],
            requester_email=str(requester.get("email") or ""),
            requester_name=str(requester.get("name") or ""),
        )


def build_zendesk_update_payload(
    inbound: ZendeskInboundTicket,
    *,
    category: str,
    gilia_priority: str,
    draft: str,
    sources: list[str],
    public: bool,
    status_after: str,
) -> dict[str, Any]:
    """Build a Zendesk REST v2 `{"ticket": {...}}` update body."""
    merged_tags = list(dict.fromkeys([
        *inbound.tags,
        "gilia_governed",
        f"gilia_{category}",
        "gilia_public_reply" if public else "gilia_internal_note",
    ]))
    citation_footer = (
        f"\n\n---\nApproved KB sources: {', '.join(sources)}"
        if sources else "\n\n---\nNo approved KB evidence matched; escalated."
    )
    return {
        "ticket": {
            "status": status_after,
            "priority": _PRIORITY_MAP.get(gilia_priority, "normal"),
            "tags": merged_tags,
            "comment": {
                "body": f"{draft}{citation_footer}",
                "public": bool(public),
            },
        }
    }


class ZendeskClient:
    """Zendesk Support v2 REST client via plain httpx, dry-run by default."""

    def __init__(
        self,
        subdomain: str = "",
        email: str = "",
        api_token: str = "",
        *,
        dry_run: bool = True,
        timeout: float = 30.0,
    ) -> None:
        self.subdomain = subdomain.strip()
        self.email = email.strip()
        self.api_token = api_token.strip()
        self.dry_run = dry_run or not (
            self.subdomain and self.email and self.api_token
        )
        self.timeout = timeout
        self.recorded_actions: list[dict[str, Any]] = []

    @classmethod
    def from_settings(cls, settings: Settings) -> "ZendeskClient":
        return cls(
            subdomain=settings.zendesk_subdomain,
            email=settings.zendesk_email,
            api_token=settings.zendesk_api_token,
            dry_run=settings.zendesk_dry_run,
        )

    def _headers(self) -> dict[str, str]:
        raw = f"{self.email}/token:{self.api_token}".encode("utf-8")
        encoded = base64.b64encode(raw).decode("ascii")
        return {
            "Authorization": f"Basic {encoded}",
            "Content-Type": "application/json",
        }

    def update_ticket(
        self, ticket_id: int, update_payload: dict[str, Any]
    ) -> dict[str, Any]:
        action = {
            "type": "zendesk.update_ticket",
            "subdomain": self.subdomain,
            "ticket_id": ticket_id,
            "payload": update_payload,
        }
        self.recorded_actions.append(action)
        if self.dry_run:
            log.info("DRY-RUN would update Zendesk ticket #%s", ticket_id)
            return {"dry_run": True, "action": action}

        url = f"https://{self.subdomain}.zendesk.com/api/v2/tickets/{ticket_id}.json"
        resp = httpx.put(
            url,
            headers=self._headers(),
            json=update_payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        t_out = data.get("ticket") or {}
        return {
            "dry_run": False,
            "ticket_id": t_out.get("id", ticket_id),
            "status": t_out.get("status"),
        }


class ZendeskAdapter:
    """Bridges inbound Zendesk tickets to Gilia's support agent or domain packs."""

    def __init__(
        self,
        *,
        settings: Settings,
        support_agent,
        pack_manager,
        audit_log: AuditLog,
        zendesk_client: ZendeskClient | None = None,
    ) -> None:
        self.settings = settings
        self.support_agent = support_agent
        self.pack_manager = pack_manager
        self.audit_log = audit_log
        self.client = zendesk_client or ZendeskClient.from_settings(settings)

        reg = ToolRegistry()
        reg.register(ToolSpec(
            name="zendesk.update_ticket",
            description="Update a Zendesk ticket with a comment, status, and tags.",
            mutating=True,
            handler=self.client.update_ticket,
        ))
        self.tools = ScopedToolRunner(
            registry=reg,
            policy=AgentToolPolicy.from_names(
                "zendesk_adapter", ["zendesk.update_ticket"]
            ),
            audit_log=audit_log,
            settings=settings,
        )

    def handle_webhook(
        self,
        payload: dict[str, Any],
        *,
        approve: bool = False,
        public_reply: bool = False,
        pack: str | None = None,
        actor: str = "zendesk-webhook",
    ) -> dict[str, Any]:
        inbound = ZendeskInboundTicket.from_payload(payload)
        if not inbound.subject:
            raise ValueError("Zendesk ticket payload requires a non-empty subject.")

        with start_span("adapter.zendesk", {
            "ticket_id": inbound.ticket_id,
            "pack": pack or "support",
            "approve": approve,
            "public_reply": public_reply,
        }, settings=self.settings) as span:
            # Always run the underlying support/pack agent in draft-only mode first
            # (`approve=False`) so Zendesk owns the outbound ticket write.
            if pack:
                runtime = self.pack_manager.get(pack)
                agent_res = runtime.process_ticket(
                    title=inbound.subject,
                    body=inbound.description,
                    approve=False,
                    actor=actor,
                )
            else:
                agent_res = self.support_agent.process_ticket(
                    title=inbound.subject,
                    body=inbound.description,
                    approve=False,
                    actor=actor,
                )

            has_evidence = agent_res.status != "no_evidence"
            # Public customer reply is allowed ONLY when approved, explicitly
            # requested (`public_reply=True`), AND backed by KB evidence.
            is_public = bool(approve and public_reply and has_evidence)
            next_zd_status = (
                "pending" if (approve and has_evidence) else "open"
            )
            zd_payload = build_zendesk_update_payload(
                inbound,
                category=agent_res.category,
                gilia_priority=agent_res.priority,
                draft=agent_res.draft,
                sources=agent_res.sources,
                public=is_public,
                status_after=next_zd_status,
            )

            if not has_evidence:
                final_status = "no_evidence"
                action = None
            elif not approve:
                final_status = "awaiting_approval"
                action = None
            else:
                action = self.tools.invoke(
                    "zendesk.update_ticket",
                    approved=True,
                    actor=actor,
                    raw_input=f"#{inbound.ticket_id}: {inbound.subject}",
                    sources=agent_res.sources,
                    ticket_id=inbound.ticket_id,
                    update_payload=zd_payload,
                )
                final_status = "acted"

            self.audit_log.record(
                agent="zendesk_adapter",
                event_type="agent_run",
                decision=final_status,
                raw_input=f"#{inbound.ticket_id}: {inbound.subject}",
                actor=actor,
                approved=approve,
                sources=agent_res.sources,
                tool="zendesk.update_ticket" if action else None,
                dry_run=(bool(action.get("dry_run")) if action else None),
                details={
                    "ticket_id": inbound.ticket_id,
                    "pack": pack or "support",
                    "public_comment": is_public,
                    "category": agent_res.category,
                    "draft_sha256": sha256_text(agent_res.draft),
                },
            )
            span.set_output(
                status=final_status,
                public_comment=is_public,
                category=agent_res.category,
            )
            return {
                "ticket_id": inbound.ticket_id,
                "pack": pack or "support",
                "status": final_status,
                "category": agent_res.category,
                "priority": agent_res.priority,
                "sources": agent_res.sources,
                "zendesk_update": zd_payload,
                "action": action,
            }
