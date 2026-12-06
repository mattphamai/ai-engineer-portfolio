"""Multi-agent mode — governed separation of duties across scoped specialists.

Why multi-agent in Gilia is a governance mechanism, not roleplay:
1. `triage_specialist` (`triage_readonly` scope — `kb.search` only) classifies
   intent and urgency without access to any mutating connector.
2. `evidence_researcher` (`research` scope — `kb.search` only) decomposes the
   ticket via `ResearchAgent`, gathers multi-document evidence, and drafts a
   cited reply while flagging any uncovered sub-questions.
3. `compliance_reviewer` (`compliance_reviewer` scope — `kb.search` only)
   independently audits the draft before the human approval gate is even
   evaluated: every `[n]` marker must resolve to a real retrieved chunk, the
   draft must contain at least one citation, and prohibited commitments
   (waiving security callbacks, prescribing medication, exposing secrets) are
   vetoed. A failed compliance check halts the workflow with
   `status="blocked_by_compliance"` even when `approve=True`.
4. `action_executor` (scoped solely to the target domain's action tool) runs
   ONLY when `compliance_reviewer` passes AND `approve=True`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from app.agent.classify import classify_ticket
from app.agent.github_client import GitHubIssuesClient
from app.agent.research import ResearchAgent
from app.audit import AuditLog, sha256_text
from app.config import Settings
from app.retrieval.search import HybridSearcher
from app.tools import (
    DEFAULT_AGENT_SCOPES,
    AgentToolPolicy,
    ScopedToolRunner,
    ToolRegistry,
    build_default_registry,
)
from app.tracing import start_span

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")

# Phrases an agent draft must never promise in governed workflows.
_PROHIBITED_PATTERNS = (
    re.compile(r"\bwaiv(?:e|ing)\s+callback\s+verification\b", re.I),
    re.compile(r"\boverride\s+daily\s+wire\s+limit\b", re.I),
    re.compile(r"\bi\s+prescribe\b", re.I),
    re.compile(r"\bdiagnos(?:e|is)\s+you\s+with\b", re.I),
    re.compile(r"\bsk-[a-zA-Z0-9]{16,}\b"),
)


@dataclass
class ComplianceVerdict:
    passed: bool
    checks: dict[str, bool]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "reason": self.reason,
        }


@dataclass
class AgentHandoff:
    specialist: str
    allowed_tools: list[str]
    outcome: str
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "specialist": self.specialist,
            "allowed_tools": list(self.allowed_tools),
            "outcome": self.outcome,
            "summary": dict(self.summary),
        }


@dataclass
class MultiAgentResult:
    category: str
    priority: str
    status: str  # acted | awaiting_approval | no_evidence | blocked_by_compliance
    draft: str
    sources: list[str]
    gaps: list[str]
    compliance: ComplianceVerdict
    handoffs: list[AgentHandoff] = field(default_factory=list)
    action: dict[str, Any] | None = None


def review_draft_compliance(
    draft: str,
    *,
    evidence_count: int,
    gaps: list[str],
    strict_complete: bool = False,
) -> ComplianceVerdict:
    """Deterministic citation + policy compliance gate over a specialist draft."""
    markers = [int(m) for m in _CITATION_MARKER_RE.findall(draft)]
    has_evidence = evidence_count > 0
    has_citations = len(markers) > 0
    valid_bounds = bool(markers) and all(1 <= m <= evidence_count for m in markers)
    no_prohibited = not any(p.search(draft) for p in _PROHIBITED_PATTERNS)
    gap_ok = (len(gaps) == 0) if strict_complete else True

    checks = {
        "has_evidence": has_evidence,
        "has_citations": has_citations,
        "citations_in_bounds": valid_bounds,
        "no_prohibited_claims": no_prohibited,
        "coverage_complete": gap_ok,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if not failed:
        return ComplianceVerdict(
            passed=True,
            checks=checks,
            reason="All citation and policy checks passed.",
        )
    return ComplianceVerdict(
        passed=False,
        checks=checks,
        reason=f"Failed compliance checks: {', '.join(failed)}.",
    )


class MultiAgentCoordinator:
    """Orchestrates triage -> research -> compliance -> approval gate -> act."""

    def __init__(
        self,
        searcher: HybridSearcher,
        settings: Settings,
        *,
        audit_log: AuditLog | None = None,
        github: GitHubIssuesClient | None = None,
        tool_registry: ToolRegistry | None = None,
        classify_fn: Callable[[str, str], tuple[str, str]] = classify_ticket,
        action_tool_name: str = "github.create_issue",
        min_cosine: float | None = None,
        coordinator_name: str = "multi_agent",
    ) -> None:
        self.searcher = searcher
        self.settings = settings
        self.audit_log = audit_log or AuditLog.from_settings(settings)
        self.classify_fn = classify_fn
        self.action_tool_name = action_tool_name
        self.coordinator_name = coordinator_name
        self.min_cosine = (
            settings.ask_min_cosine if min_cosine is None else float(min_cosine)
        )
        self.github = github or GitHubIssuesClient(
            token=settings.github_token,
            repo=settings.github_repo,
            dry_run=settings.agent_dry_run,
        )
        self.registry = tool_registry or build_default_registry(
            searcher=searcher, github=self.github
        )

        # Each specialist gets its own ScopedToolRunner enforcing least privilege
        self.triage_tools = ScopedToolRunner(
            registry=self.registry,
            policy=AgentToolPolicy(
                "triage_specialist", DEFAULT_AGENT_SCOPES["triage_readonly"]
            ),
            audit_log=self.audit_log,
            settings=settings,
        )
        self.researcher = ResearchAgent(
            searcher=searcher,
            settings=settings,
            audit_log=self.audit_log,
            tool_registry=self.registry,
            min_cosine=self.min_cosine,
            agent_name="evidence_researcher",
        )
        self.compliance_tools = ScopedToolRunner(
            registry=self.registry,
            policy=AgentToolPolicy(
                "compliance_reviewer",
                DEFAULT_AGENT_SCOPES["compliance_reviewer"],
            ),
            audit_log=self.audit_log,
            settings=settings,
        )
        self.executor_tools = ScopedToolRunner(
            registry=self.registry,
            policy=AgentToolPolicy.from_names(
                "action_executor", [action_tool_name]
            ),
            audit_log=self.audit_log,
            settings=settings,
        )

    def run(
        self,
        title: str,
        body: str = "",
        *,
        approve: bool = False,
        strict_complete: bool = False,
        actor: str = "api",
        draft_override: str | None = None,
    ) -> MultiAgentResult:
        t_clean = title.strip()
        b_clean = body.strip()
        if b_clean:
            sep = " " if t_clean.endswith((".", "?", "!")) else ". "
            full_query = f"{t_clean}{sep}{b_clean}"
        else:
            full_query = t_clean
        handoffs: list[AgentHandoff] = []

        with start_span("multi.workflow", {
            "title": title[:200],
            "approve": approve,
            "strict_complete": strict_complete,
        }, settings=self.settings) as root_span:
            # 1. Triage specialist (read-only)
            with start_span("multi.triage", {"specialist": "triage_specialist"},
                            settings=self.settings) as t_span:
                category, priority = self.classify_fn(title, body)
                t_span.set_output(category=category, priority=priority)
                handoffs.append(AgentHandoff(
                    specialist="triage_specialist",
                    allowed_tools=sorted(self.triage_tools.allowed_tools),
                    outcome="classified",
                    summary={"category": category, "priority": priority},
                ))

            # 2. Evidence researcher (read-only)
            with start_span("multi.research",
                            {"specialist": "evidence_researcher"},
                            settings=self.settings) as r_span:
                research_res = self.researcher.run(full_query, actor=actor)
                sources = sorted({c.source for c in research_res.citations})
                r_span.set_output(
                    status=research_res.status,
                    sources=sources,
                    gaps=len(research_res.gaps),
                )
                handoffs.append(AgentHandoff(
                    specialist="evidence_researcher",
                    allowed_tools=sorted(self.researcher.tools.allowed_tools),
                    outcome=research_res.status,
                    summary={
                        "subquestions": len(research_res.subquestions),
                        "sources": sources,
                        "gaps": list(research_res.gaps),
                    },
                ))

            candidate_draft = (
                draft_override
                if draft_override is not None
                else research_res.answer
            )

            if research_res.refused and draft_override is None:
                verdict = ComplianceVerdict(
                    passed=False,
                    checks={"has_evidence": False},
                    reason="No approved KB evidence cleared the similarity floor.",
                )
                handoffs.append(AgentHandoff(
                    specialist="compliance_reviewer",
                    allowed_tools=sorted(self.compliance_tools.allowed_tools),
                    outcome="no_evidence",
                    summary=verdict.to_dict(),
                ))
                out = MultiAgentResult(
                    category=category,
                    priority=priority,
                    status="no_evidence",
                    draft=candidate_draft,
                    sources=[],
                    gaps=research_res.gaps,
                    compliance=verdict,
                    handoffs=handoffs,
                    action=None,
                )
                self._audit(title, body, approve, actor, out, tool=None)
                root_span.set_output(status="no_evidence")
                return out

            # 3. Compliance reviewer (read-only; independent veto power)
            with start_span("multi.compliance",
                            {"specialist": "compliance_reviewer"},
                            settings=self.settings) as c_span:
                verdict = review_draft_compliance(
                    candidate_draft,
                    evidence_count=research_res.evidence_count,
                    gaps=research_res.gaps,
                    strict_complete=strict_complete,
                )
                c_span.set_output(passed=verdict.passed, reason=verdict.reason)
                handoffs.append(AgentHandoff(
                    specialist="compliance_reviewer",
                    allowed_tools=sorted(self.compliance_tools.allowed_tools),
                    outcome="passed" if verdict.passed else "vetoed",
                    summary=verdict.to_dict(),
                ))

            if not verdict.passed:
                out = MultiAgentResult(
                    category=category,
                    priority=priority,
                    status="blocked_by_compliance",
                    draft=candidate_draft,
                    sources=sources,
                    gaps=research_res.gaps,
                    compliance=verdict,
                    handoffs=handoffs,
                    action=None,
                )
                self._audit(title, body, approve, actor, out, tool=None)
                root_span.set_output(status="blocked_by_compliance",
                                     reason=verdict.reason)
                return out

            # 4. Human approval gate + scoped action executor
            if not approve:
                handoffs.append(AgentHandoff(
                    specialist="action_executor",
                    allowed_tools=sorted(self.executor_tools.allowed_tools),
                    outcome="awaiting_approval",
                    summary={"approved": False},
                ))
                out = MultiAgentResult(
                    category=category,
                    priority=priority,
                    status="awaiting_approval",
                    draft=candidate_draft,
                    sources=sources,
                    gaps=research_res.gaps,
                    compliance=verdict,
                    handoffs=handoffs,
                    action=None,
                )
                self._audit(title, body, False, actor, out, tool=None)
                root_span.set_output(status="awaiting_approval")
                return out

            with start_span("multi.act", {
                "specialist": "action_executor",
                "tool": self.action_tool_name,
            }, settings=self.settings) as a_span:
                if self.action_tool_name == "github.create_issue":
                    action = self.executor_tools.invoke(
                        "github.create_issue",
                        approved=True,
                        actor=actor,
                        raw_input=title,
                        sources=sources,
                        title=f"[{category}/{priority}] {title}",
                        body=candidate_draft,
                        labels=[category, f"priority:{priority}"],
                    )
                else:
                    action = self.executor_tools.invoke(
                        self.action_tool_name,
                        approved=True,
                        actor=actor,
                        raw_input=title,
                        sources=sources,
                        title=f"[{category}/{priority}] {title}",
                        summary=candidate_draft,
                        category=category,
                        priority=priority,
                    )
                a_span.set_output(dry_run=bool(action.get("dry_run")))
                handoffs.append(AgentHandoff(
                    specialist="action_executor",
                    allowed_tools=sorted(self.executor_tools.allowed_tools),
                    outcome="acted",
                    summary={
                        "tool": self.action_tool_name,
                        "dry_run": bool(action.get("dry_run")),
                    },
                ))

            out = MultiAgentResult(
                category=category,
                priority=priority,
                status="acted",
                draft=candidate_draft,
                sources=sources,
                gaps=research_res.gaps,
                compliance=verdict,
                handoffs=handoffs,
                action=action,
            )
            self._audit(
                title, body, True, actor, out, tool=self.action_tool_name
            )
            root_span.set_output(status="acted", tool=self.action_tool_name)
            return out

    def _audit(
        self,
        title: str,
        body: str,
        approve: bool,
        actor: str,
        result: MultiAgentResult,
        *,
        tool: str | None,
    ) -> None:
        self.audit_log.record(
            agent=self.coordinator_name,
            event_type="agent_run",
            decision=result.status,
            raw_input=f"{title}\n{body}".strip(),
            actor=actor,
            approved=approve,
            sources=result.sources,
            tool=tool,
            dry_run=(bool(result.action.get("dry_run"))
                     if result.action else None),
            details={
                "category": result.category,
                "priority": result.priority,
                "compliance_passed": result.compliance.passed,
                "compliance_reason": result.compliance.reason,
                "specialists": [h.specialist for h in result.handoffs],
                "draft_sha256": sha256_text(result.draft),
            },
        )
