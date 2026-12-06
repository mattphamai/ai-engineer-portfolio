"""The support-ops agent loop.

    classify -> retrieve -> draft -> [HUMAN APPROVAL GATE] -> act

The gate is the design's center: without explicit approval the agent is
read-only — it can think and draft, but it cannot touch the ticket system.
Every step is recorded in `steps` (the run trace) so a human can audit
exactly what the agent did and why.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.agent.classify import classify_ticket
from app.agent.classify_llm import classify_ticket_llm
from app.agent.github_client import GitHubIssuesClient
from app.audit import AuditLog, sha256_text
from app.config import Settings
from app.connectors.slack_client import SlackClient
from app.logging_config import get_logger
from app.providers.base import ProviderError
from app.providers.factory import generate_with_fallback
from app.retrieval.search import HybridSearcher
from app.tools import (
    AgentToolPolicy,
    ScopedToolRunner,
    ToolRegistry,
    build_default_registry,
    policy_for_agent,
)
from app.tracing import start_span

log = get_logger(__name__)

MAX_DRAFT_SOURCES = 3


@dataclass
class AgentResult:
    category: str
    priority: str
    draft: str
    sources: list[str] = field(default_factory=list)
    status: str = "awaiting_approval"   # awaiting_approval | acted | no_evidence
    action: dict | None = None
    steps: list[str] = field(default_factory=list)


class SupportAgent:
    def __init__(self, searcher: HybridSearcher, settings: Settings,
                 github: GitHubIssuesClient | None = None,
                 slack: SlackClient | None = None,
                 audit_log: AuditLog | None = None,
                 agent_name: str = "support_ops",
                 tool_registry: ToolRegistry | None = None,
                 tool_policy: AgentToolPolicy | None = None) -> None:
        self.searcher = searcher
        self.settings = settings
        self.agent_name = agent_name
        self.audit_log = audit_log or AuditLog.from_settings(settings)
        self.github = github or GitHubIssuesClient(
            token=settings.github_token,
            repo=settings.github_repo,
            dry_run=settings.agent_dry_run,
        )
        self.slack = slack or SlackClient(
            token=settings.slack_bot_token,
            channel=settings.slack_channel,
            dry_run=settings.slack_dry_run,
        )
        registry = tool_registry or build_default_registry(
            searcher=self.searcher, github=self.github, slack=self.slack,
        )
        policy = tool_policy or policy_for_agent(
            agent_name, settings.agent_allowed_tools,
        )
        self.tools = ScopedToolRunner(
            registry=registry,
            policy=policy,
            audit_log=self.audit_log,
            settings=settings,
        )

    # -- steps ------------------------------------------------------------
    def _classify(self, title: str, body: str, steps: list[str]) -> tuple[str, str]:
        with start_span("agent.classify",
                        {"classifier": self.settings.agent_classifier},
                        settings=self.settings) as span:
            if self.settings.agent_classifier == "llm":
                result = classify_ticket_llm(title, body, self.settings)
                steps.append(f"classify: category={result.category} "
                             f"priority={result.priority} "
                             f"(classifier={result.source})")
                span.set_output(category=result.category,
                                priority=result.priority,
                                classifier=result.source)
                return result.category, result.priority
            category, priority = classify_ticket(title, body)
            steps.append(f"classify: category={category} priority={priority}")
            span.set_output(category=category, priority=priority,
                            classifier="rules")
            return category, priority

    def _retrieve(self, title: str, body: str, steps: list[str], *,
                  actor: str = "api"):
        with start_span("agent.retrieve", {
            "top_k": MAX_DRAFT_SOURCES,
            "min_cosine": self.settings.ask_min_cosine,
        }, settings=self.settings) as span:
            query = f"{title} {body}".strip()
            if not self.tools.policy.allows("kb.search"):
                # Delegate to the runner so the denial is audited uniformly.
                self.tools.invoke("kb.search", actor=actor, raw_input=query,
                                  query=query, top_k=MAX_DRAFT_SOURCES)
            results = self.searcher.search(query, top_k=MAX_DRAFT_SOURCES)
            kept = [r for r in results if r.cosine >= self.settings.ask_min_cosine]
            steps.append(f"retrieve: {len(results)} candidates, "
                         f"{len(kept)} above evidence threshold")
            span.set_output(candidates=len(results), kept=len(kept),
                            sources=[r.chunk.source for r in kept])
            return kept

    def _draft(self, title: str, body: str, results, steps: list[str]) -> str:
        with start_span("agent.draft", {"sources": len(results)},
                        settings=self.settings) as span:
            if not results:
                steps.append("draft: skipped (no evidence)")
                span.set_output(mode="no_evidence", chars=0)
                return (
                    "Thanks for reaching out. I don't have a knowledge-base "
                    "article that covers this yet, so I've flagged your ticket "
                    "for a human agent who can help directly."
                )
            # Same source-block shape as the RAG prompt (app/rag.build_prompt),
            # so every provider — real or fake — sees one consistent format.
            context = "\n\n".join(
                f"[{i}] Source: {r.chunk.source} — {r.chunk.title}\n{r.chunk.text}"
                for i, r in enumerate(results, start=1)
            )
            prompt = (
                "Draft a helpful, concise support reply to this ticket using "
                "ONLY the knowledge-base excerpts. Cite excerpts as [1], [2].\n\n"
                f"Ticket title: {title}\nTicket body: {body}\n\n"
                f"Sources:\n{context}\n\n"
                f"Question: {title} {body}"
            )
            try:
                text, provider, latency_ms = generate_with_fallback(
                    self.settings, prompt)
                steps.append(f"draft: generated by provider '{provider}' "
                             f"in {latency_ms} ms")
                span.set_output(mode="llm", provider=provider,
                                latency_ms=latency_ms, chars=len(text))
                return text
            except ProviderError as exc:
                steps.append(f"draft: provider unavailable ({exc}); "
                             "used template draft from top source")
                top = results[0].chunk
                fallback_draft = (
                    "Thanks for reaching out. Based on our help article "
                    f"\"{top.title}\" ({top.source}):\n\n{top.text[:600]}\n\n"
                    "If that doesn't solve it, reply here and a human will follow up."
                )
                span.set_output(mode="template", chars=len(fallback_draft))
                return fallback_draft

    def _gate(self, results, approve: bool, steps: list[str]) -> str:
        with start_span("agent.approval_gate", {
            "approve": approve,
            "has_evidence": bool(results),
        }, settings=self.settings) as span:
            if not results:
                span.set_output(decision="no_evidence")
                return "no_evidence"
            if not approve:
                steps.append("approval gate: NOT approved — no action taken")
                span.set_output(decision="awaiting_approval")
                return "awaiting_approval"
            steps.append("approval gate: approved by human — acting")
            span.set_output(decision="approved")
            return "approved"

    def _act(self, category: str, priority: str, title: str,
             draft: str, steps: list[str], *,
             approve: bool = True,
             notify_slack: bool = False,
             actor: str = "api",
             sources: list[str] | None = None) -> dict:
        with start_span("agent.act", {
            "tool": "github.create_issue",
            "notify_slack": notify_slack,
            "category": category,
            "priority": priority,
        }, settings=self.settings) as span:
            issue_title = f"[{category}/{priority}] {title}"
            labels = [category, f"priority:{priority}"]
            action = self.tools.invoke(
                "github.create_issue",
                approved=approve,
                actor=actor,
                raw_input=title,
                sources=sources,
                title=issue_title,
                body=draft,
                labels=labels,
            )
            dry = bool(action.get("dry_run"))
            steps.append(f"act: create_issue (dry_run={action.get('dry_run')})")
            if notify_slack:
                slack_out = self.tools.invoke(
                    "slack.post_message",
                    approved=approve,
                    actor=actor,
                    raw_input=title,
                    sources=sources,
                    text=f"Ticket handled: {issue_title}",
                )
                action = {**action, "slack": slack_out}
                steps.append(
                    f"act: slack.post_message (dry_run={slack_out.get('dry_run')})"
                )
            span.set_output(dry_run=dry)
            return action

    def _record_run_audit(
        self,
        *,
        title: str,
        body: str,
        approve: bool,
        actor: str,
        engine: str,
        result: AgentResult,
    ) -> None:
        self.audit_log.record(
            agent=self.agent_name,
            event_type="agent_run",
            decision=result.status,
            raw_input=f"{title}\n{body}".strip(),
            actor=actor,
            approved=approve,
            sources=result.sources,
            tool="github.create_issue" if result.action else None,
            dry_run=(bool(result.action.get("dry_run"))
                     if result.action else None),
            details={
                "engine": engine,
                "category": result.category,
                "priority": result.priority,
                "draft_sha256": sha256_text(result.draft),
            },
        )

    # -- main loop ----------------------------------------------------------
    def process_ticket(self, title: str, body: str = "",
                       approve: bool = False,
                       actor: str = "api",
                       notify_slack: bool = False) -> AgentResult:
        with start_span("agent.ticket", {
            "title": title[:200],
            "approve": approve,
            "engine": "loop",
        }, settings=self.settings) as span:
            steps: list[str] = []
            category, priority = self._classify(title, body, steps)
            results = self._retrieve(title, body, steps, actor=actor)
            draft = self._draft(title, body, results, steps)
            sources = [r.chunk.source for r in results]

            decision = self._gate(results, approve, steps)
            if decision != "approved":
                if decision == "awaiting_approval":
                    log.info("ticket processed, awaiting approval: %s", title)
                span.set_output(category=category, priority=priority,
                                status=decision, sources=sources)
                out = AgentResult(category, priority, draft, sources,
                                  status=decision, action=None, steps=steps)
                self._record_run_audit(
                    title=title, body=body, approve=approve, actor=actor,
                    engine="loop", result=out,
                )
                return out

            action = self._act(
                category, priority, title, draft, steps,
                approve=approve, notify_slack=notify_slack,
                actor=actor, sources=sources,
            )
            span.set_output(category=category, priority=priority,
                            status="acted", sources=sources)
            out = AgentResult(category, priority, draft, sources,
                              status="acted", action=action, steps=steps)
            self._record_run_audit(
                title=title, body=body, approve=approve, actor=actor,
                engine="loop", result=out,
            )
            return out
