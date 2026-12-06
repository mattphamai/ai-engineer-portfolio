"""Research agent mode — multi-step decomposition, iterative retrieval, and
gap-aware synthesis under a strictly read-only tool scope.

Why this exists alongside single-shot `/ask`:
- A compound question ("How do I reset my password, what is the monthly refund
  window, and do you accept wire transfers in crypto?") blends unrelated
  topics into one query vector. Single-pass top-k retrieval can let one long
  article crowd out the second topic, and it cannot distinguish *which* part
  of a compound request lacked evidence.
- `ResearchAgent` decomposes the request into focused sub-questions, retrieves
  and evidence-checks each sub-question independently through a `kb.search`-only
  `ScopedToolRunner` (`DEFAULT_AGENT_SCOPES["research"]`), synthesizes a
  cross-document answer with `[n]` citations over the covered sub-questions,
  and explicitly reports every sub-question that fell below the evidence floor
  instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from app.audit import AuditLog, sha256_text
from app.config import Settings
from app.providers.factory import generate_with_fallback
from app.rag import Citation, REFUSAL_MESSAGE
from app.retrieval.search import HybridSearcher
from app.structured import StructuredOutputError, generate_structured
from app.tools import (
    DEFAULT_AGENT_SCOPES,
    ScopedToolRunner,
    ToolRegistry,
    AgentToolPolicy,
    build_default_registry,
)
from app.tracing import start_span

_RESEARCH_SYSTEM = (
    "You are Gilia Research Assistant. Synthesize a concise, multi-part answer "
    "strictly from the numbered sources provided. Cite every factual claim "
    "with [1], [2]. Do not invent facts for any topic absent from the sources."
)

_SPLIT_CONJUNCTIONS = re.compile(
    r"(?:\?[.\s]*\s+|\s*;\s*|\s+\band\s+(?=(?:what|how|when|where|who|can|do|does|is|are|will)\b))",
    re.IGNORECASE,
)


class _SubQuestionPlan(BaseModel):
    subquestions: list[str] = Field(min_length=1, max_length=6)


@dataclass
class SubQuestionFinding:
    question: str
    covered: bool
    best_cosine: float
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "covered": self.covered,
            "best_cosine": self.best_cosine,
            "sources": list(self.sources),
        }


@dataclass
class ResearchResult:
    question: str
    status: str  # complete | partial | refused
    refused: bool
    answer: str
    subquestions: list[SubQuestionFinding]
    gaps: list[str]
    citations: list[Citation]
    evidence_count: int = 0
    provider: str | None = None
    latency_ms: int | None = None


def decompose_question(question: str, max_subquestions: int = 4) -> list[str]:
    """Deterministic, $0 multi-clause splitter for compound research queries."""
    cleaned = " ".join(question.strip().split())
    if not cleaned:
        return []
    raw_parts = [p.strip(" ,") for p in _SPLIT_CONJUNCTIONS.split(cleaned)]
    parts: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        if len(part) < 6:
            continue
        if not part.endswith("?"):
            part = f"{part}?"
        key = part.lower()
        if key not in seen:
            seen.add(key)
            parts.append(part)
        if len(parts) >= max_subquestions:
            break
    return parts or [cleaned]


class ResearchAgent:
    """Strictly read-only multi-step research agent."""

    def __init__(
        self,
        searcher: HybridSearcher,
        settings: Settings,
        *,
        audit_log: AuditLog | None = None,
        tool_registry: ToolRegistry | None = None,
        min_cosine: float | None = None,
        agent_name: str = "research",
    ) -> None:
        self.searcher = searcher
        self.settings = settings
        self.agent_name = agent_name
        self.min_cosine = (
            settings.ask_min_cosine if min_cosine is None else float(min_cosine)
        )
        self.audit_log = audit_log or AuditLog.from_settings(settings)
        registry = tool_registry or build_default_registry(searcher=searcher)
        policy = AgentToolPolicy(
            agent_name=agent_name,
            allowed_tools=DEFAULT_AGENT_SCOPES["research"],  # {"kb.search"} only
        )
        self.tools = ScopedToolRunner(
            registry=registry,
            policy=policy,
            audit_log=self.audit_log,
            settings=settings,
        )

    def _plan(self, question: str, *, max_subquestions: int,
              planner: str) -> list[str]:
        with start_span("research.plan", {
            "planner": planner,
            "max_subquestions": max_subquestions,
        }, settings=self.settings) as span:
            if planner == "llm":
                try:
                    parsed, _prov = generate_structured(
                        self.settings,
                        (
                            "Break this research question into at most "
                            f"{max_subquestions} standalone sub-questions:\n"
                            f"{question}"
                        ),
                        _SubQuestionPlan,
                    )
                    subs = [q.strip() for q in parsed.subquestions if q.strip()][
                        :max_subquestions
                    ]
                    if subs:
                        span.set_output(count=len(subs), mode="llm")
                        return subs
                except StructuredOutputError:
                    pass
            subs = decompose_question(question, max_subquestions=max_subquestions)
            span.set_output(count=len(subs), mode="rules")
            return subs

    def run(
        self,
        question: str,
        *,
        max_subquestions: int = 4,
        per_query_top_k: int = 3,
        planner: str = "rules",
        actor: str = "api",
    ) -> ResearchResult:
        with start_span("research.run", {
            "question": question[:200],
            "max_subquestions": max_subquestions,
            "planner": planner,
        }, settings=self.settings) as span:
            subquestions = self._plan(
                question, max_subquestions=max_subquestions, planner=planner
            )
            findings: list[SubQuestionFinding] = []
            # Deduplicated pool of evidence chunks across all sub-questions
            evidence_pool: list[dict[str, Any]] = []
            seen_chunks: set[str] = set()

            for sq in subquestions:
                with start_span("research.subquery", {"question": sq},
                                settings=self.settings) as sq_span:
                    hits = self.tools.invoke(
                        "kb.search",
                        actor=actor,
                        raw_input=sq,
                        query=sq,
                        top_k=per_query_top_k,
                    )
                    kept = [h for h in hits if h["cosine"] >= self.min_cosine]
                    best_cos = round(
                        max((h["cosine"] for h in hits), default=0.0), 4
                    )
                    sq_sources: list[str] = []
                    for h in kept:
                        if h["source"] not in sq_sources:
                            sq_sources.append(h["source"])
                        if h["chunk_id"] not in seen_chunks:
                            seen_chunks.add(h["chunk_id"])
                            evidence_pool.append(h)
                    covered = bool(kept)
                    findings.append(SubQuestionFinding(
                        question=sq,
                        covered=covered,
                        best_cosine=best_cos,
                        sources=sq_sources,
                    ))
                    sq_span.set_output(
                        covered=covered,
                        best_cosine=best_cos,
                        sources=sq_sources,
                    )

            gaps = [f.question for f in findings if not f.covered]
            covered_questions = [f.question for f in findings if f.covered]

            if not evidence_pool:
                out = ResearchResult(
                    question=question,
                    status="refused",
                    refused=True,
                    answer=REFUSAL_MESSAGE,
                    subquestions=findings,
                    gaps=gaps,
                    citations=[],
                )
                self._audit(question, actor, out)
                span.set_output(status="refused", subquestions=len(findings),
                                gaps=len(gaps))
                return out

            with start_span("research.synthesize", {
                "evidence_chunks": len(evidence_pool),
                "covered_subquestions": len(covered_questions),
                "gaps": len(gaps),
            }, settings=self.settings) as syn_span:
                source_blocks = "\n\n".join(
                    f"[{i}] Source: {chunk['source']} — {chunk['title']}\n"
                    f"{chunk['text']}"
                    for i, chunk in enumerate(evidence_pool, start=1)
                )
                joined_q = " ".join(covered_questions)
                prompt = (
                    f"Sources:\n{source_blocks}\n\n"
                    f"Question: {joined_q}\n\n"
                    "Answer with citations:"
                )
                answer_text, provider, latency_ms = generate_with_fallback(
                    self.settings, prompt, system=_RESEARCH_SYSTEM
                )
                if gaps:
                    gap_note = (
                        "\n\nNot covered in approved documents: "
                        + "; ".join(gaps)
                    )
                    answer_text = f"{answer_text}{gap_note}"

                cited_nums = {
                    int(n) for n in re.findall(r"\[(\d+)\]", answer_text)
                }
                citations: list[Citation] = []
                for num in sorted(cited_nums):
                    if 1 <= num <= len(evidence_pool):
                        ch = evidence_pool[num - 1]
                        citations.append(Citation(
                            source=ch["source"],
                            chunk_id=ch["chunk_id"],
                            snippet=ch["text"][:240],
                        ))
                if not citations:
                    for ch in evidence_pool:
                        citations.append(Citation(
                            source=ch["source"],
                            chunk_id=ch["chunk_id"],
                            snippet=ch["text"][:240],
                        ))
                syn_span.set_output(provider=provider, citations=len(citations))

            status = "partial" if gaps else "complete"
            out = ResearchResult(
                question=question,
                status=status,
                refused=False,
                answer=answer_text,
                subquestions=findings,
                gaps=gaps,
                citations=citations,
                evidence_count=len(evidence_pool),
                provider=provider,
                latency_ms=latency_ms,
            )
            self._audit(question, actor, out)
            span.set_output(
                status=status,
                subquestions=len(findings),
                gaps=len(gaps),
                citations=len(citations),
            )
            return out

    def _audit(self, question: str, actor: str, result: ResearchResult) -> None:
        unique_sources = sorted({c.source for c in result.citations})
        self.audit_log.record(
            agent=self.agent_name,
            event_type="agent_run",
            decision=result.status,
            raw_input=question,
            actor=actor,
            approved=False,
            sources=unique_sources,
            details={
                "subquestions": len(result.subquestions),
                "gaps": list(result.gaps),
                "answer_sha256": sha256_text(result.answer),
            },
        )
