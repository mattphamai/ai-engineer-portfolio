"""Slack connector — the second business system Resolve talks to,
after GitHub Issues. Same safety pattern as the GitHub client:

- **Dry-run by default**: posts are recorded and returned, never sent.
- Even with dry-run off, a real post requires SLACK_BOT_TOKEN; without
  a token it stays in dry-run.

Talks to the Slack Web API with plain httpx — no vendor SDK. A free
Slack workspace + a bot token is all a live setup needs; the tests
run entirely against mocks.
"""
from __future__ import annotations

import httpx

from app.logging_config import get_logger

log = get_logger(__name__)

_API = "https://slack.com/api"


class SlackError(RuntimeError):
    """Slack answered with ok=false (its errors arrive as HTTP 200)."""


class SlackClient:
    def __init__(self, token: str = "", channel: str = "#support",
                 dry_run: bool = True, timeout: float = 30.0) -> None:
        self.token = token
        self.channel = channel
        # Dry-run is sticky: it can only be off when a token exists.
        self.dry_run = dry_run or not token
        self.timeout = timeout
        self.recorded_actions: list[dict] = []  # everything it *would* do

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}

    def post_message(self, text: str, channel: str = "") -> dict:
        target = channel or self.channel
        action = {"type": "post_message", "channel": target, "text": text}
        self.recorded_actions.append(action)
        if self.dry_run:
            log.info("DRY-RUN would post to Slack %s: %s", target, text[:80])
            return {"dry_run": True, "action": action}
        resp = httpx.post(f"{_API}/chat.postMessage",
                          headers=self._headers(),
                          json={"channel": target, "text": text},
                          timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise SlackError(f"Slack API error: {data.get('error')}")
        return {"dry_run": False, "channel": target, "ts": data.get("ts")}

    def list_channels(self) -> list[dict]:
        if self.dry_run:
            # No token (or dry-run on): the only channel we can honestly
            # claim to know is the configured default.
            return [{"name": self.channel, "id": None, "dry_run": True}]
        resp = httpx.get(f"{_API}/conversations.list",
                         headers=self._headers(),
                         params={"types": "public_channel,private_channel"},
                         timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise SlackError(f"Slack API error: {data.get('error')}")
        return [{"name": c["name"], "id": c["id"]}
                for c in data.get("channels", [])]
