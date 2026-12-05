"""The Slack connector: same safety contract as the GitHub client —
dry-run by default, sticky without a token, everything recorded.
Real sends are proven against mocked HTTP; no test touches Slack."""
import asyncio

import pytest

import app.connectors.slack_client as slack_module
from app.connectors.slack_client import SlackClient, SlackError


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _no_http(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("dry-run must never call Slack")
    monkeypatch.setattr(slack_module.httpx, "post", boom)
    monkeypatch.setattr(slack_module.httpx, "get", boom)


def test_dry_run_is_default_and_sticky_without_token(monkeypatch):
    _no_http(monkeypatch)
    client = SlackClient()  # no token, dry_run default
    assert client.dry_run is True
    result = client.post_message("Deploy finished")
    assert result["dry_run"] is True
    assert result["action"]["channel"] == "#support"
    assert client.recorded_actions[0]["text"] == "Deploy finished"
    # Even asking for live mode can't turn dry-run off without a token.
    assert SlackClient(dry_run=False).dry_run is True


def test_real_post_uses_the_web_api(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, payload=json)
        return _FakeResponse({"ok": True, "ts": "1700.0001"})

    monkeypatch.setattr(slack_module.httpx, "post", fake_post)
    client = SlackClient(token="xoxb-test", dry_run=False)
    result = client.post_message("Hello team", channel="#alerts")
    assert result == {"dry_run": False, "channel": "#alerts",
                      "ts": "1700.0001"}
    assert captured["url"] == "https://slack.com/api/chat.postMessage"
    assert captured["headers"]["Authorization"] == "Bearer xoxb-test"
    assert captured["payload"] == {"channel": "#alerts", "text": "Hello team"}


def test_slack_error_surfaces_as_slack_error(monkeypatch):
    monkeypatch.setattr(
        slack_module.httpx, "post",
        lambda *a, **k: _FakeResponse(
            {"ok": False, "error": "channel_not_found"}))
    client = SlackClient(token="xoxb-test", dry_run=False)
    with pytest.raises(SlackError, match="channel_not_found"):
        client.post_message("hi")


def test_list_channels_dry_run_returns_configured_default(monkeypatch):
    _no_http(monkeypatch)
    client = SlackClient(channel="#ops")
    assert client.list_channels() == [
        {"name": "#ops", "id": None, "dry_run": True}]


def test_list_channels_live(monkeypatch):
    monkeypatch.setattr(
        slack_module.httpx, "get",
        lambda *a, **k: _FakeResponse({"ok": True, "channels": [
            {"name": "support", "id": "C1"},
            {"name": "alerts", "id": "C2"}]}))
    client = SlackClient(token="xoxb-test", dry_run=False)
    assert client.list_channels() == [
        {"name": "support", "id": "C1"}, {"name": "alerts", "id": "C2"}]


def test_mcp_server_registers_the_slack_tools():
    from mcp_server import server

    names = {tool.name for tool in asyncio.run(server.mcp.list_tools())}
    assert {"search_kb", "get_ticket_draft",
            "post_support_update", "list_slack_channels"} <= names
    # The server's own client starts in dry-run (no token in the env).
    assert server._slack.dry_run is True
