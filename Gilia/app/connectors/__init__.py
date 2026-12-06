"""Business-system connectors (Slack, Zendesk; GitHub Issues lives in
app/agent/github_client.py, where it started as the agent's hands)."""
from app.connectors.slack_client import SlackClient, SlackError
from app.connectors.zendesk import (
    ZendeskAdapter,
    ZendeskClient,
    ZendeskInboundTicket,
    ZendeskSignatureError,
    compute_zendesk_signature,
    verify_zendesk_signature,
)

__all__ = [
    "SlackClient",
    "SlackError",
    "ZendeskAdapter",
    "ZendeskClient",
    "ZendeskInboundTicket",
    "ZendeskSignatureError",
    "compute_zendesk_signature",
    "verify_zendesk_signature",
]
