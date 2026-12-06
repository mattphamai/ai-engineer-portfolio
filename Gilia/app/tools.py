"""Per-agent tool registry and code-enforced tool scoping.

Rules enforced at the execution boundary (`ScopedToolRunner.invoke`), never
left to prompt instructions or documentation:

1. **Allowlist check**: an agent may only invoke tools listed in its
   `AgentToolPolicy.allowed_tools`. Any call outside that set raises
   `ToolPermissionError` before the underlying connector runs and writes a
   `tool_denied` record to the governance `AuditLog`.
2. **Mutation gate**: tools marked `mutating=True` (creating issues, posting
   comments, sending Slack messages, modifying external state) require
   `approved=True` at invocation time. Even if caller control flow forgets
   to check the approval flag, the runner blocks unapproved mutations with
   `ToolApprovalRequiredError` and audits the denial.
3. **Centralized trace + audit**: every allowed tool call runs inside a
   `tool.<name>` trace span and writes an audited `tool_call` record.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.agent.github_client import GitHubIssuesClient
from app.audit import AuditLog
from app.connectors.slack_client import SlackClient
from app.retrieval.search import HybridSearcher
from app.tracing import start_span


class ToolPermissionError(PermissionError):
    """Raised when an agent attempts to call a tool outside its allowed scope."""


class ToolApprovalRequiredError(ToolPermissionError):
    """Raised when a mutating tool is invoked without explicit human approval."""


class UnknownToolError(KeyError):
    """Raised when an unregistered tool name is requested."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    mutating: bool
    handler: Callable[..., Any]

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "mutating": self.mutating,
        }


@dataclass(frozen=True)
class AgentToolPolicy:
    agent_name: str
    allowed_tools: frozenset[str]

    @classmethod
    def from_names(cls, agent_name: str,
                   tools: set[str] | frozenset[str] | list[str]) -> "AgentToolPolicy":
        cleaned = frozenset(t.strip() for t in tools if t and t.strip())
        return cls(agent_name=agent_name, allowed_tools=cleaned)

    def allows(self, tool_name: str) -> bool:
        return tool_name in self.allowed_tools


# Default per-agent scopes across Gilia. Individual deployments or packs can
# narrow `support_ops` further via AGENT_ALLOWED_TOOLS.
DEFAULT_AGENT_SCOPES: dict[str, frozenset[str]] = {
    "support_ops": frozenset({
        "kb.search",
        "github.create_issue",
        "github.post_comment",
        "slack.list_channels",
        "slack.post_message",
    }),
    "research": frozenset({
        "kb.search",
    }),
    "triage_readonly": frozenset({
        "kb.search",
    }),
    "compliance_reviewer": frozenset({
        "kb.search",
    }),
}


def parse_tool_list(raw: str | None) -> frozenset[str] | None:
    """Parse a comma-separated env override (`AGENT_ALLOWED_TOOLS`).

    Returns None when unset (`""` or `None`) so the default policy applies;
    `"none"` explicitly grants zero tools.
    """
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.lower() == "none":
        return frozenset()
    return frozenset(part.strip() for part in stripped.split(",") if part.strip())


def policy_for_agent(agent_name: str,
                     override_csv: str | None = None) -> AgentToolPolicy:
    parsed = parse_tool_list(override_csv)
    if parsed is not None:
        return AgentToolPolicy(agent_name=agent_name, allowed_tools=parsed)
    default = DEFAULT_AGENT_SCOPES.get(agent_name, frozenset({"kb.search"}))
    return AgentToolPolicy(agent_name=agent_name, allowed_tools=default)


class ToolRegistry:
    """Catalog of callable platform and pack tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise UnknownToolError(f"Unknown tool '{name}'.")
        return self._tools[name]

    def list_specs(self) -> list[dict[str, Any]]:
        return [self._tools[k].metadata() for k in sorted(self._tools)]

    def names(self) -> list[str]:
        return sorted(self._tools)


def build_default_registry(
    *,
    searcher: HybridSearcher | None = None,
    github: GitHubIssuesClient | None = None,
    slack: SlackClient | None = None,
) -> ToolRegistry:
    """Register the core platform tools against live or dry-run connectors."""
    registry = ToolRegistry()

    if searcher is not None:
        def _kb_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
            hits = searcher.search(query, top_k=top_k)
            return [
                {
                    "source": r.chunk.source,
                    "title": r.chunk.title,
                    "chunk_id": r.chunk.chunk_id,
                    "text": r.chunk.text,
                    "score": round(r.score, 6),
                    "cosine": round(r.cosine, 4),
                }
                for r in hits
            ]

        registry.register(ToolSpec(
            name="kb.search",
            description="Hybrid vector + BM25 search over approved KB chunks.",
            mutating=False,
            handler=_kb_search,
        ))

    if github is not None:
        registry.register(ToolSpec(
            name="github.create_issue",
            description="Create a GitHub issue for an approved support ticket.",
            mutating=True,
            handler=github.create_issue,
        ))
        registry.register(ToolSpec(
            name="github.post_comment",
            description="Post a comment on an existing GitHub issue.",
            mutating=True,
            handler=github.post_comment,
        ))

    if slack is not None:
        registry.register(ToolSpec(
            name="slack.list_channels",
            description="List Slack channels available to the connector.",
            mutating=False,
            handler=slack.list_channels,
        ))
        registry.register(ToolSpec(
            name="slack.post_message",
            description="Post a support update message to Slack.",
            mutating=True,
            handler=slack.post_message,
        ))

    return registry


class ScopedToolRunner:
    """Enforces an `AgentToolPolicy` and human-approval rules on a registry."""

    def __init__(
        self,
        registry: ToolRegistry,
        policy: AgentToolPolicy,
        audit_log: AuditLog,
        *,
        settings=None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.audit_log = audit_log
        self.settings = settings

    @property
    def allowed_tools(self) -> frozenset[str]:
        return self.policy.allowed_tools

    def invoke(
        self,
        tool_name: str,
        *,
        approved: bool = False,
        actor: str = "api",
        raw_input: str = "",
        sources: list[str] | None = None,
        audit_read: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Execute `tool_name` iff permitted by scope and approval rules."""
        try:
            spec = self.registry.get(tool_name)
        except UnknownToolError:
            self.audit_log.record(
                agent=self.policy.agent_name,
                event_type="tool_denied",
                decision="denied",
                raw_input=raw_input,
                actor=actor,
                approved=approved,
                sources=sources,
                tool=tool_name,
                details={"reason": "unknown_tool"},
            )
            raise

        if not self.policy.allows(tool_name):
            msg = (
                f"Agent '{self.policy.agent_name}' is not permitted to call "
                f"tool '{tool_name}'. Allowed tools: "
                f"{sorted(self.policy.allowed_tools)}."
            )
            self.audit_log.record(
                agent=self.policy.agent_name,
                event_type="tool_denied",
                decision="denied",
                raw_input=raw_input,
                actor=actor,
                approved=approved,
                sources=sources,
                tool=tool_name,
                details={
                    "reason": "tool_not_in_agent_scope",
                    "allowed_tools": sorted(self.policy.allowed_tools),
                },
            )
            raise ToolPermissionError(msg)

        if spec.mutating and not approved:
            msg = (
                f"Tool '{tool_name}' is mutating and requires explicit human "
                f"approval (approved=True)."
            )
            self.audit_log.record(
                agent=self.policy.agent_name,
                event_type="tool_denied",
                decision="denied",
                raw_input=raw_input,
                actor=actor,
                approved=False,
                sources=sources,
                tool=tool_name,
                details={"reason": "mutating_tool_requires_approval"},
            )
            raise ToolApprovalRequiredError(msg)

        with start_span(f"tool.{tool_name}", {
            "agent": self.policy.agent_name,
            "mutating": spec.mutating,
            "approved": approved,
        }, settings=self.settings) as span:
            output = spec.handler(**kwargs)
            dry_run = (bool(output.get("dry_run"))
                       if isinstance(output, dict) and "dry_run" in output
                       else None)
            span.set_output(dry_run=dry_run)
            if spec.mutating or audit_read:
                summary_details: dict[str, Any] = {}
                for k, v in kwargs.items():
                    if k == "body" and isinstance(v, str):
                        summary_details["body_chars"] = len(v)
                    elif isinstance(v, (str, int, float, bool, list)):
                        summary_details[k] = v
                self.audit_log.record(
                    agent=self.policy.agent_name,
                    event_type="tool_call",
                    decision="allowed",
                    raw_input=raw_input,
                    actor=actor,
                    approved=approved,
                    sources=sources,
                    tool=tool_name,
                    dry_run=dry_run,
                    details=summary_details,
                )
            return output
