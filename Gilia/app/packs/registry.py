"""Domain packs — hospital, banking, music (plus support ops) on ONE platform.

Every pack reuses Gilia's exact core:
- `HybridSearcher` + `rag.ask` (citation-first answers, refusal below `min_cosine`)
- `ScopedToolRunner` + `AgentToolPolicy` (each pack agent can ONLY call its
  own domain's read + dry-run action tool, never another domain's tools)
- Human approval gate (`approve=True` required before any mutating tool runs)
- `start_span` end-to-end tracing and `AuditLog` SHA-256 hash-chained records

Each pack brings only what differs across industries: its approved document
corpus (`data/packs/<name>/`), its domain system prompt and refusal floor,
its ticket categories, and its dry-run-by-default operational handoff tool.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app import rag
from app.agent.agent import AgentResult
from app.audit import AuditLog, sha256_text
from app.config import Settings
from app.ingestion.loaders import SUPPORTED_SUFFIXES
from app.ingestion.pipeline import ingest_directory
from app.providers.base import ProviderError
from app.providers.factory import generate_with_fallback
from app.retrieval.embeddings import Embedder
from app.retrieval.search import HybridSearcher
from app.retrieval.store import InMemoryStore
from app.tools import (
    AgentToolPolicy,
    ScopedToolRunner,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
)
from app.tracing import start_span

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class DryRunDomainConnector:
    """Dry-run operational handoff recorder for regulated domain packs."""

    def __init__(self, domain: str, action_type: str,
                 dry_run: bool = True) -> None:
        self.domain = domain
        self.action_type = action_type
        self.dry_run = dry_run
        self.recorded_actions: list[dict[str, Any]] = []

    def execute(self, *, title: str, summary: str, category: str,
                priority: str) -> dict[str, Any]:
        payload = {
            "domain": self.domain,
            "type": self.action_type,
            "title": title,
            "summary": summary,
            "category": category,
            "priority": priority,
        }
        self.recorded_actions.append(payload)
        return {"dry_run": self.dry_run, "action": payload}


def _keyword_classify(
    rules: list[tuple[str, tuple[str, ...]]],
    urgent_terms: tuple[str, ...],
    default_category: str,
) -> Callable[[str, str], tuple[str, str]]:
    def _classify(title: str, body: str = "") -> tuple[str, str]:
        text = f"{title} {body}".lower()
        priority = (
            "high"
            if any(term in text for term in urgent_terms)
            else ("medium" if "?" in text or len(text) > 40 else "low")
        )
        for category, keywords in rules:
            if any(kw in text for kw in keywords):
                return category, priority
        return default_category, priority

    return _classify


@dataclass(frozen=True)
class DomainPackSpec:
    name: str
    title: str
    domain: str
    description: str
    kb_dir: Path
    min_cosine: float
    system_prompt: str
    categories: tuple[str, ...]
    action_tool_name: str
    action_tool_description: str
    classify_fn: Callable[[str, str], tuple[str, str]]


PACK_SPECS: dict[str, DomainPackSpec] = {
    "support": DomainPackSpec(
        name="support",
        title="SaaS Support Operations",
        domain="customer_support",
        description=(
            "Account access, billing, refunds, plans, API keys, and shipping "
            "governed against the SaaS help center."
        ),
        kb_dir=DATA_DIR / "sample_kb",
        min_cosine=0.20,
        system_prompt=(
            "You are Gilia Support Ops. Answer ONLY from the numbered support "
            "sources provided, citing every factual claim with [1], [2]. "
            "Never invent refund windows, prices, or SLAs."
        ),
        categories=(
            "account_access", "billing", "refund", "shipping",
            "api_technical", "account_deletion", "general",
        ),
        action_tool_name="support.create_escalation",
        action_tool_description=(
            "Create an escalated support ticket handoff (dry-run by default)."
        ),
        classify_fn=_keyword_classify(
            [
                ("account_access", ("password", "locked", "sign in", "login", "reset")),
                ("refund", ("refund", "money back", "reimburse")),
                ("billing", ("invoice", "charged", "card", "payment", "grace")),
                ("shipping", ("package", "shipping", "tracking", "delivery")),
                ("api_technical", ("api key", "401", "429", "token", "endpoint")),
                ("account_deletion", ("delete", "erase", "close my account")),
            ],
            urgent_terms=("urgent", "fraud", "locked", "outage", "twice"),
            default_category="general",
        ),
    ),
    "hospital": DomainPackSpec(
        name="hospital",
        title="Hospital Operations & Patient Access",
        domain="healthcare",
        description=(
            "Patient intake, interpreter SLAs, inpatient discharge checklists, "
            "HIPAA records release, and visitation/isolation PPE SOPs. Never "
            "diagnoses conditions or modifies clinical orders."
        ),
        kb_dir=DATA_DIR / "packs" / "hospital",
        min_cosine=0.22,
        system_prompt=(
            "You are Gilia Hospital Operations Assistant. Answer ONLY from the "
            "approved hospital policy excerpts provided, citing every claim "
            "with [1], [2]. Never provide medical diagnoses, prescribe or "
            "alter medications, or extrapolate clinical advice beyond the text."
        ),
        categories=(
            "patient_intake", "discharge_followup", "hipaa_records",
            "visitation_ppe", "clinical_escalation",
        ),
        action_tool_name="hospital.page_care_coordinator",
        action_tool_description=(
            "Page the human care-coordination desk with a cited intake/ops "
            "brief (dry-run by default; requires human approval)."
        ),
        classify_fn=_keyword_classify(
            [
                ("hipaa_records", ("hipaa", "medical record", "roi", "portal", "chart", "release")),
                ("discharge_followup", ("discharge", "follow-up", "followup", "after-visit", "reconciliation")),
                ("visitation_ppe", ("visit", "icu", "isolation", "n95", "ppe", "airborne", "mask")),
                ("patient_intake", ("admission", "intake", "interpreter", "insurance", "emtala", "id")),
            ],
            urgent_terms=("urgent", "emergency", "icu", "sepsis", "airborne", "immediate"),
            default_category="clinical_escalation",
        ),
    ),
    "banking": DomainPackSpec(
        name="banking",
        title="Retail Banking & Dispute Operations",
        domain="financial_services",
        description=(
            "Regulation E debit/ACH disputes, domestic Fedwire cutoffs and "
            "callback limits, card freeze/replacement, and overdraft grace "
            "policies. Never overrides wire limits or fabricates fee waivers."
        ),
        kb_dir=DATA_DIR / "packs" / "banking",
        min_cosine=0.22,
        system_prompt=(
            "You are Gilia Banking Operations Assistant. Answer ONLY from the "
            "approved banking policy excerpts provided, citing every claim "
            "with [1], [2]. Keep dollar limits, Regulation E windows, and "
            "cutoff times exact; never invent rates or waive security controls."
        ),
        categories=(
            "reg_e_dispute", "wire_transfer", "card_fraud_freeze",
            "overdraft_fees", "banking_general",
        ),
        action_tool_name="banking.open_dispute_case",
        action_tool_description=(
            "Open a Reg E / fraud-ops case file for human review (dry-run by "
            "default; requires human approval)."
        ),
        classify_fn=_keyword_classify(
            [
                ("reg_e_dispute", ("dispute", "unauthorized", "reg e", "regulation e", "provisional", "ach")),
                ("wire_transfer", ("wire", "fedwire", "cutoff", "beneficiary", "callback")),
                ("card_fraud_freeze", ("freeze", "stolen", "lost card", "replacement", "pan", "fraud")),
                ("overdraft_fees", ("overdraft", "cushion", "nsf", "grace", "negative balance")),
            ],
            urgent_terms=("stolen", "unauthorized", "fraud", "wire", "urgent"),
            default_category="banking_general",
        ),
    ),
    "music": DomainPackSpec(
        name="music",
        title="Music Catalog, Sync & Rights Operations",
        domain="music_and_rights",
        description=(
            "One-stop vs split sync licensing, collaborator split sheets and "
            "monthly royalty payouts, 24-bit/48kHz stem specs, and sample / "
            "AI vocal likeness clearance rules."
        ),
        kb_dir=DATA_DIR / "packs" / "music",
        min_cosine=0.20,
        system_prompt=(
            "You are Gilia Music Rights & Catalog Assistant. Answer ONLY from "
            "the approved catalog, licensing, royalty, and delivery policy "
            "excerpts provided, citing every claim with [1], [2]. Never grant "
            "uncleared rights or invent payout terms."
        ),
        categories=(
            "sync_licensing", "royalty_payouts", "stem_delivery",
            "rights_clearance", "catalog_general",
        ),
        action_tool_name="music.create_clearance_request",
        action_tool_description=(
            "Create a sync/rights clearance ticket for the licensing desk "
            "(dry-run by default; requires human approval)."
        ),
        classify_fn=_keyword_classify(
            [
                ("sync_licensing", ("sync", "one-stop", "trailer", "broadcast", "master", "publishing", "quote")),
                ("royalty_payouts", ("royalty", "royalties", "split", "payout", "w-9", "w-8ben", "statement")),
                ("stem_delivery", ("stem", "wav", "lufs", "48 khz", "24-bit", "instrumental", "tv mix")),
                ("rights_clearance", ("sample", "dmca", "takedown", "likeness", "ai vocal", "interpolation")),
            ],
            urgent_terms=("dmca", "takedown", "trailer", "dispute", "hold", "urgent"),
            default_category="catalog_general",
        ),
    ),
    "media": DomainPackSpec(
        name="media",
        title="Media & Broadcast Production Operations",
        domain="media_and_broadcast",
        description=(
            "Broadcast loudness and PSE QC standards, archival footage rights "
            "windows, timecoded WebVTT/SRT interview transcripts, and JSON "
            "production cue-sheet manifests."
        ),
        kb_dir=DATA_DIR / "packs" / "media",
        min_cosine=0.20,
        system_prompt=(
            "You are Gilia Media & Broadcast Operations Assistant. Answer ONLY "
            "from the approved broadcast QC specs, rights policies, timecoded "
            "transcripts, and cue sheets provided, citing every factual claim "
            "with [1], [2] and preserving timecode references when present. "
            "Never declare fair use autonomously or clear unverified footage."
        ),
        categories=(
            "broadcast_qc", "footage_rights", "transcript_editorial",
            "cue_sheet_clearance", "media_general",
        ),
        action_tool_name="media.publish_clearance_memo",
        action_tool_description=(
            "Publish a broadcast clearance / QC sign-off memo for human "
            "standards-and-practices approval (dry-run by default)."
        ),
        classify_fn=_keyword_classify(
            [
                ("broadcast_qc", ("lufs", "lkfs", "ebu", "atsc", "pse", "flashes", "caption", "cea-708")),
                ("footage_rights", ("archival", "b-roll", "fair use", "territory", "festival", "license")),
                ("transcript_editorial", ("keynote", "embargo", "november 15", "lower-third", "transcript")),
                ("cue_sheet_clearance", ("cue sheet", "doc-104", "episode 104", "clip", "segment")),
            ],
            urgent_terms=("embargo", "expired", "pse", "violation", "broadcast", "urgent"),
            default_category="media_general",
        ),
    ),
}


@dataclass
class PackRuntime:
    """Live instantiated runtime for one domain pack."""

    spec: DomainPackSpec
    store: InMemoryStore
    searcher: HybridSearcher
    connector: DryRunDomainConnector
    tools: ScopedToolRunner
    settings: Settings
    audit_log: AuditLog
    documents_loaded: int = 0
    chunks_loaded: int = 0
    _extra_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def agent_id(self) -> str:
        return f"pack:{self.spec.name}"

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "title": self.spec.title,
            "domain": self.spec.domain,
            "description": self.spec.description,
            "min_cosine": self.spec.min_cosine,
            "categories": list(self.spec.categories),
            "allowed_tools": sorted(self.tools.allowed_tools),
            "action_tool": self.spec.action_tool_name,
            "documents": self.documents_loaded,
            "chunks": self.store.count(),
            **self._extra_meta,
        }

    def ask(self, question: str, top_k: int = 5) -> rag.AskResponse:
        with start_span(f"pack.{self.spec.name}.ask", {
            "pack": self.spec.name,
            "question": question[:200],
            "top_k": top_k,
        }, settings=self.settings):
            return rag.ask(
                question,
                self.searcher,
                self.settings,
                top_k=top_k,
                system=self.spec.system_prompt,
                min_cosine=self.spec.min_cosine,
            )

    def process_ticket(
        self,
        title: str,
        body: str = "",
        *,
        approve: bool = False,
        actor: str = "api",
        requested_tool: str | None = None,
    ) -> AgentResult:
        """Run the governed classify -> retrieve -> draft -> gate -> scoped act loop."""
        with start_span(f"pack.{self.spec.name}.ticket", {
            "pack": self.spec.name,
            "title": title[:200],
            "approve": approve,
        }, settings=self.settings) as span:
            steps: list[str] = []
            category, priority = self.spec.classify_fn(title, body)
            steps.append(f"classify: pack={self.spec.name} category={category} "
                         f"priority={priority}")

            query = f"{title} {body}".strip()
            if not self.tools.policy.allows("kb.search"):
                self.tools.invoke("kb.search", actor=actor, raw_input=query,
                                  query=query, top_k=3)
            raw_hits = self.searcher.search(query, top_k=3)
            kept = [r for r in raw_hits if r.cosine >= self.spec.min_cosine]
            sources = [r.chunk.source for r in kept]
            steps.append(f"retrieve: {len(raw_hits)} candidates, "
                         f"{len(kept)} above pack threshold ({self.spec.min_cosine})")

            if not kept:
                draft = (
                    f"I don't have an approved {self.spec.title} policy "
                    "covering this request, so I have refused to guess and "
                    "flagged it for a qualified human specialist."
                )
                steps.append("draft: refused (below domain evidence threshold)")
                out = AgentResult(
                    category=category,
                    priority=priority,
                    draft=draft,
                    sources=[],
                    status="no_evidence",
                    action=None,
                    steps=steps,
                )
                self._audit_run(title, body, approve, actor, out, tool=None)
                span.set_output(status="no_evidence", category=category)
                return out

            context = "\n\n".join(
                f"[{i}] Source: {r.chunk.source} — {r.chunk.title}\n{r.chunk.text}"
                for i, r in enumerate(kept, start=1)
            )
            prompt = (
                f"Draft a concise, policy-accurate {self.spec.title} reply "
                "using ONLY the numbered excerpts below. Cite every factual "
                "claim with [1], [2].\n\n"
                f"Request title: {title}\nRequest details: {body}\n\n"
                f"Sources:\n{context}\n\nQuestion: {query}"
            )
            try:
                draft, provider, latency_ms = generate_with_fallback(
                    self.settings, prompt, system=self.spec.system_prompt,
                )
                steps.append(f"draft: generated by '{provider}' in {latency_ms} ms")
            except ProviderError:
                top = kept[0].chunk
                draft = (
                    f"Per approved policy \"{top.title}\" ({top.source}) [1]:\n\n"
                    f"{top.text[:600]}"
                )
                steps.append("draft: provider unavailable; used cited excerpt")

            if not approve:
                steps.append("approval gate: NOT approved — no action taken")
                out = AgentResult(
                    category=category,
                    priority=priority,
                    draft=draft,
                    sources=sources,
                    status="awaiting_approval",
                    action=None,
                    steps=steps,
                )
                self._audit_run(title, body, False, actor, out, tool=None)
                span.set_output(status="awaiting_approval", category=category)
                return out

            steps.append("approval gate: approved by human — invoking scoped tool")
            tool_to_call = requested_tool or self.spec.action_tool_name
            action = self.tools.invoke(
                tool_to_call,
                approved=True,
                actor=actor,
                raw_input=title,
                sources=sources,
                title=f"[{self.spec.name}/{category}] {title}",
                summary=draft,
                category=category,
                priority=priority,
            )
            steps.append(
                f"act: {tool_to_call} (dry_run={action.get('dry_run')})"
            )
            out = AgentResult(
                category=category,
                priority=priority,
                draft=draft,
                sources=sources,
                status="acted",
                action=action,
                steps=steps,
            )
            self._audit_run(title, body, True, actor, out, tool=tool_to_call)
            span.set_output(status="acted", category=category, tool=tool_to_call)
            return out

    def _audit_run(
        self,
        title: str,
        body: str,
        approve: bool,
        actor: str,
        result: AgentResult,
        *,
        tool: str | None,
    ) -> None:
        self.audit_log.record(
            agent=self.agent_id,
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
                "pack": self.spec.name,
                "domain": self.spec.domain,
                "category": result.category,
                "priority": result.priority,
                "draft_sha256": sha256_text(result.draft),
            },
        )


class PackManager:
    """Lazy loader and registry of all governed domain packs on the platform."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        audit_log: AuditLog,
        specs: dict[str, DomainPackSpec] | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.audit_log = audit_log
        self._specs: dict[str, DomainPackSpec] = dict(specs or PACK_SPECS)
        self._runtimes: dict[str, PackRuntime] = {}
        self._lock = threading.Lock()

    def register_spec(self, spec: DomainPackSpec) -> None:
        with self._lock:
            self._specs[spec.name] = spec
            self._runtimes.pop(spec.name, None)

    def names(self) -> list[str]:
        return sorted(self._specs)

    def get(self, name: str) -> PackRuntime:
        key = name.strip().lower()
        if key not in self._specs:
            raise KeyError(
                f"Unknown pack '{name}'. Available packs: {sorted(self._specs)}."
            )
        with self._lock:
            if key in self._runtimes:
                return self._runtimes[key]
            spec = self._specs[key]
            store = InMemoryStore()
            stats = ingest_directory(
                str(spec.kb_dir),
                store,
                self.embedder,
                self.settings.chunk_size,
                self.settings.chunk_overlap,
            )
            searcher = HybridSearcher(
                store=store,
                embedder=self.embedder,
                rerank_enabled=self.settings.rerank_enabled,
                rerank_model=self.settings.rerank_model,
            )
            connector = DryRunDomainConnector(
                domain=spec.domain,
                action_type=spec.action_tool_name,
                dry_run=self.settings.agent_dry_run,
            )
            # Register ALL domain tools in one shared catalog so cross-domain
            # calls fail explicitly as ToolPermissionError (not UnknownToolError).
            registry = self._build_cross_pack_registry(searcher, connector, spec)
            policy = AgentToolPolicy.from_names(
                f"pack:{spec.name}",
                ["kb.search", spec.action_tool_name],
            )
            runner = ScopedToolRunner(
                registry=registry,
                policy=policy,
                audit_log=self.audit_log,
                settings=self.settings,
            )
            runtime = PackRuntime(
                spec=spec,
                store=store,
                searcher=searcher,
                connector=connector,
                tools=runner,
                settings=self.settings,
                audit_log=self.audit_log,
                documents_loaded=stats["documents"],
                chunks_loaded=stats["chunks"],
            )
            self._runtimes[key] = runtime
            return runtime

    def _build_cross_pack_registry(
        self,
        searcher: HybridSearcher,
        own_connector: DryRunDomainConnector,
        own_spec: DomainPackSpec,
    ) -> ToolRegistry:
        registry = build_default_registry(searcher=searcher)
        for spec in self._specs.values():
            conn = (
                own_connector
                if spec.name == own_spec.name
                else DryRunDomainConnector(
                    domain=spec.domain,
                    action_type=spec.action_tool_name,
                    dry_run=True,
                )
            )
            registry.register(ToolSpec(
                name=spec.action_tool_name,
                description=spec.action_tool_description,
                mutating=True,
                handler=conn.execute,
            ))
        return registry

    def list_packs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name in sorted(self._specs):
            spec = self._specs[name]
            if name in self._runtimes:
                out.append(self._runtimes[name].metadata())
            else:
                doc_files = (
                    sum(1 for p in spec.kb_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
                    if spec.kb_dir.exists() else 0
                )
                out.append({
                    "name": spec.name,
                    "title": spec.title,
                    "domain": spec.domain,
                    "description": spec.description,
                    "min_cosine": spec.min_cosine,
                    "categories": list(spec.categories),
                    "allowed_tools": ["kb.search", spec.action_tool_name],
                    "action_tool": spec.action_tool_name,
                    "documents": doc_files,
                    "loaded": False,
                })
        return out
