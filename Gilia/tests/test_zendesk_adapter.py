"""Zendesk-shaped adapter: v2 ticket translation, private internal notes vs
approved public replies, sticky dry-run, live HTTP PUT via mock, and HMAC
webhook signature verification."""
import json

from fastapi.testclient import TestClient

import app.connectors.zendesk as zendesk_module
from app.config import Settings
from app.connectors.zendesk import (
    ZendeskClient,
    compute_zendesk_signature,
)
from app.main import create_app
from gilia_sdk import GiliaClient


def test_zendesk_unapproved_stages_internal_note_and_takes_no_action(client):
    resp = client.post("/adapters/zendesk/webhook", json={
        "ticket": {
            "id": 4821,
            "subject": "URGENT: Charged twice on my monthly invoice",
            "description": "Two $29 charges appeared this morning.",
            "tags": ["web_widget"],
            "requester": {"name": "Dana", "email": "dana@example.com"},
        },
        "approve": False,
        "public_reply": True,  # ignored when approve=False!
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["ticket_id"] == 4821
    assert body["status"] == "awaiting_approval"
    assert body["action"] is None
    zd = body["zendesk_update"]["ticket"]
    assert zd["priority"] == "urgent"
    assert zd["comment"]["public"] is False  # strictly internal note!
    assert "gilia_internal_note" in zd["tags"]
    assert "billing-and-invoices.md" in zd["comment"]["body"]


def test_zendesk_approved_internal_vs_public_reply_and_sdk_helper(client):
    sdk = GiliaClient(actor="zd-supervisor", http_client=client)

    # 1. Approved with default public_reply=False -> acts as internal note
    internal = sdk.zendesk_webhook(
        {"id": 5001, "subject": "How do I reset my password?"},
        approve=True,
        public_reply=False,
    )
    assert internal["status"] == "acted"
    assert internal["action"]["dry_run"] is True
    assert internal["zendesk_update"]["ticket"]["comment"]["public"] is False

    # 2. Approved + public_reply=True + banking pack -> customer-visible reply
    pub = sdk.zendesk_webhook(
        {
            "id": 5002,
            "subject": "What is my Regulation E liability for a stolen debit card?",
            "description": "Reported within 2 business days.",
        },
        approve=True,
        public_reply=True,
        pack="banking",
    )
    assert pub["status"] == "acted"
    assert pub["pack"] == "banking"
    assert pub["zendesk_update"]["ticket"]["comment"]["public"] is True
    assert "gilia_public_reply" in pub["zendesk_update"]["ticket"]["tags"]


def test_zendesk_client_sticky_dry_run_and_mocked_live_put(monkeypatch):
    # Sticky dry-run when credentials are missing
    assert ZendeskClient(dry_run=False).dry_run is True

    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"ticket": {"id": 99, "status": "pending"}}

    def fake_put(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, payload=json)
        return _Resp()

    monkeypatch.setattr(zendesk_module.httpx, "put", fake_put)
    live = ZendeskClient(
        subdomain="acmehelp",
        email="ops@acme.test",
        api_token="zd-tok-123",
        dry_run=False,
    )
    assert live.dry_run is False
    out = live.update_ticket(99, {"ticket": {"status": "pending"}})
    assert out == {"dry_run": False, "ticket_id": 99, "status": "pending"}
    assert captured["url"] == "https://acmehelp.zendesk.com/api/v2/tickets/99.json"
    assert captured["headers"]["Authorization"].startswith("Basic ")


def test_zendesk_webhook_hmac_signature_verification(
    store, embedder, tmp_path
):
    secret = "zd-webhook-signing-secret"
    cfg = Settings(
        llm_provider="fake",
        llm_fallbacks="",
        zendesk_webhook_secret=secret,
        audit_log_path=str(tmp_path / "zd.jsonl"),
        rate_limit_per_min=10000,
    )
    app = create_app(settings=cfg, store=store, embedder=embedder)
    raw = json.dumps({
        "ticket": {"id": 77, "subject": "How do refunds work?"}
    }).encode("utf-8")
    ts = "2026-12-06T10:00:00Z"
    valid_sig = compute_zendesk_signature(secret, ts, raw)

    with TestClient(app) as c:
        # Missing signature -> 401
        assert c.post(
            "/adapters/zendesk/webhook",
            content=raw,
            headers={"Content-Type": "application/json"},
        ).status_code == 401

        # Tampered signature -> 401
        assert c.post(
            "/adapters/zendesk/webhook",
            content=raw,
            headers={
                "Content-Type": "application/json",
                "X-Zendesk-Webhook-Signature": "bad-sig",
                "X-Zendesk-Webhook-Signature-Timestamp": ts,
            },
        ).status_code == 401

        # Valid signature -> 200 OK
        ok = c.post(
            "/adapters/zendesk/webhook",
            content=raw,
            headers={
                "Content-Type": "application/json",
                "X-Zendesk-Webhook-Signature": valid_sig,
                "X-Zendesk-Webhook-Signature-Timestamp": ts,
            },
        )
        assert ok.status_code == 200
        assert ok.json()["ticket_id"] == 77
