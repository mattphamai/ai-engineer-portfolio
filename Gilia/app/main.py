"""Gilia — AI Support Operations Platform (FastAPI app).

Layers:
  1. Knowledge core  — POST /ingest, GET /search   (ingestion + retrieval)
  2. RAG assistant   — POST /ask                   (citation-first answers)
  3. Eval harness    — the evals/ package          (python -m evals.run)
  4. Support agent   — POST /agent/tickets         (classify/retrieve/draft,
                                                    human approval gate)

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app import rag, summarize
from app.agent.agent import SupportAgent
from app.agent.classify import classify_ticket
from app.agent.classify_llm import classify_ticket_llm
from app.agent.multi import MultiAgentCoordinator
from app.agent.research import ResearchAgent
from app.audit import AuditLog
from app.cache import AnswerCache, ResponseCache
from app.config import Settings
from app.connectors.zendesk import (
    ZendeskAdapter,
    ZendeskSignatureError,
    verify_zendesk_signature,
)
from app.tracing import start_span, start_trace, trace_store, tracing_enabled
from app.ingestion.pipeline import ingest_directory, ingest_texts
from app.logging_config import get_logger, setup_logging
from app.packs import PackManager
from app.providers.base import ProviderError
from app.ratelimit import RateLimitMiddleware
from app.retrieval.embeddings import FakeEmbedder, get_embedder
from app.retrieval.search import HybridSearcher
from app.retrieval.store import InMemoryStore, PostgresStore
from app.security import make_api_key_dependency
from app.tools import DEFAULT_AGENT_SCOPES, ToolPermissionError, policy_for_agent
from app.voice import VoiceInputError, VoiceSession

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    directory: str | None = Field(
        default=None, description="Server-side directory of .md/.txt/.html files"
    )
    documents: list[dict] | None = Field(
        default=None, description="Inline docs: [{source, title?, text}]"
    )


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


class SummarizeRequest(BaseModel):
    text: str | None = Field(
        default=None, description="Raw text to summarize")
    messages: list[str] | None = Field(
        default=None, description="A ticket/issue thread, one string per message")
    source: str | None = Field(
        default=None, description="A knowledge-base article's source name")


class ClassifyRequest(BaseModel):
    title: str
    body: str = ""


class TicketRequest(BaseModel):
    title: str
    body: str = ""
    approve: bool = Field(
        default=False,
        description="Human approval: the agent only 'acts' when true.",
    )
    actor: str = Field(
        default="",
        description="Optional human or service identity recorded in the audit log.",
    )
    notify_slack: bool = Field(
        default=False,
        description="When approved, also post an update through slack.post_message.",
    )


class VoiceAskRequest(BaseModel):
    transcript: str | None = Field(
        default=None,
        description="Spoken question text (from client Web Speech or transcript).",
    )
    audio_wav_base64: str | None = Field(
        default=None,
        description="Base64-encoded RIFF/WAV audio when server-side STT should run.",
    )
    pack: str | None = Field(
        default=None,
        description="Optional domain pack (hospital, banking, music).",
    )
    top_k: int = Field(default=5, ge=1, le=25)
    synthesize_audio: bool = Field(
        default=True,
        description="Include base64 16 kHz mono WAV audio output.",
    )
    actor: str = Field(default="")


class MultiAgentRequest(BaseModel):
    title: str = Field(min_length=1)
    body: str = ""
    pack: str | None = Field(
        default=None,
        description="Optional domain pack (hospital, banking, music); omit for default KB.",
    )
    approve: bool = Field(
        default=False,
        description="Human approval: action_executor runs only when compliance passes AND approve=true.",
    )
    strict_complete: bool = Field(
        default=False,
        description="When true, compliance vetoes partial-coverage answers that left sub-question gaps.",
    )
    actor: str = Field(default="")


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1)
    pack: str | None = Field(
        default=None,
        description="Optional domain pack (hospital, banking, music); omit for default KB.",
    )
    max_subquestions: int = Field(default=4, ge=1, le=6)
    planner: str = Field(default="rules", pattern="^(rules|llm)$")
    actor: str = Field(default="")


class PackTicketRequest(BaseModel):
    title: str
    body: str = ""
    approve: bool = Field(
        default=False,
        description="Human approval required before the pack's action tool runs.",
    )
    actor: str = Field(default="")
    requested_tool: str | None = Field(
        default=None,
        description="Optional override tool name (must still pass pack tool scope).",
    )


# ---------------------------------------------------------------------------
# App construction (dependencies are injectable for tests)
# ---------------------------------------------------------------------------

def create_app(settings: Settings | None = None,
               store=None, embedder=None) -> FastAPI:
    setup_logging()
    settings = settings or Settings.from_env()

    if store is None:
        if os.environ.get("GILIA_STORE", "").lower() == "memory":
            store = InMemoryStore()
        else:
            try:
                store = PostgresStore(settings.database_url)
                store.init_schema()
            except Exception as exc:  # no DB reachable (local dev/tests)
                log.warning(
                    "Postgres unavailable (%s); falling back to in-memory "
                    "store. Set GILIA_STORE=memory to silence this.", exc,
                )
                store = InMemoryStore()
    if embedder is None:
        embedder = (FakeEmbedder() if os.environ.get("GILIA_EMBEDDER") == "fake"
                    else get_embedder(settings))

    searcher = HybridSearcher(
        store=store,
        embedder=embedder,
        rerank_enabled=settings.rerank_enabled,
        rerank_model=settings.rerank_model,
    )
    audit_log = AuditLog.from_settings(settings)
    pack_manager = PackManager(
        settings=settings, embedder=embedder, audit_log=audit_log,
    )
    research_agent = ResearchAgent(
        searcher=searcher, settings=settings, audit_log=audit_log,
    )
    multi_coordinator = MultiAgentCoordinator(
        searcher=searcher, settings=settings, audit_log=audit_log,
    )
    if settings.agent_engine == "graph":
        from app.agent.graph_agent import LangGraphAgent
        agent = LangGraphAgent(
            searcher=searcher, settings=settings, audit_log=audit_log,
        )
    else:
        agent = SupportAgent(
            searcher=searcher, settings=settings, audit_log=audit_log,
        )
    zendesk_adapter = ZendeskAdapter(
        settings=settings,
        support_agent=agent,
        pack_manager=pack_manager,
        audit_log=audit_log,
    )
    require_key = make_api_key_dependency(settings)
    answer_cache = AnswerCache(
        ttl_seconds=settings.cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
        semantic_threshold=settings.semantic_cache_threshold,
    ) if settings.cache_enabled else None
    search_cache = ResponseCache(
        ttl_seconds=settings.cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
    ) if settings.cache_enabled else None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        log.info("Gilia starting (provider=%s, chunks=%d)",
                 settings.llm_provider, store.count())
        yield

    app = FastAPI(title="Gilia — AI Support Operations Platform",
                  version="1.0.0", lifespan=lifespan)
    app.add_middleware(RateLimitMiddleware,
                       limit_per_min=settings.rate_limit_per_min)
    # The Piece 5 web front end (frontend/, Vite dev server or a static
    # build) runs on its own origin and calls this API from the browser.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                       "http://localhost:4173", "http://127.0.0.1:4173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.store = store
    app.state.searcher = searcher
    app.state.agent = agent
    app.state.research_agent = research_agent
    app.state.multi_coordinator = multi_coordinator
    app.state.zendesk_adapter = zendesk_adapter
    app.state.audit_log = audit_log
    app.state.pack_manager = pack_manager
    app.state.answer_cache = answer_cache
    app.state.search_cache = search_cache
    trace_store.configure(
        enabled=settings.trace_enabled,
        max_entries=settings.trace_max_entries,
    )
    app.state.trace_store = trace_store

    _UNTRACED_PATHS = {
        "/health", "/usage", "/routing", "/traces", "/evals", "/audit",
        "/tools", "/packs", "/docs", "/openapi.json", "/redoc",
    }

    @app.middleware("http")
    async def trace_requests(request: Request, call_next):
        path = request.url.path
        if (path in _UNTRACED_PATHS
                or path.startswith("/traces/")
                or path.startswith("/evals/")
                or path.startswith("/audit/")):
            return await call_next(request)
        op_name = path.strip("/").replace("/", ".") or "root"
        incoming_id = request.headers.get("X-Trace-Id")
        with start_trace(
            op_name,
            trace_id=incoming_id,
            metadata={"method": request.method, "path": path},
            settings=settings,
        ) as root:
            response = await call_next(request)
            cache_hdr = response.headers.get("X-Cache")
            root.set_metadata(
                status_code=response.status_code,
                **({"cache": cache_hdr} if cache_hdr else {}),
            )
            if response.status_code >= 400 and root.trace is not None:
                root.trace.status = "error"
            if root.trace_id:
                response.headers["X-Trace-Id"] = root.trace_id
            return response

    # ------------------------------------------------------------------
    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "chunks": store.count(),
            "provider": settings.llm_provider,
            "auth_enabled": bool(settings.api_key),
            "cache": (answer_cache.stats() if answer_cache is not None
                      else {"entries": 0, "disabled": True}),
            "search_cache": (search_cache.stats()
                             if search_cache is not None
                             else {"entries": 0, "disabled": True}),
            "tracing": {
                "enabled": settings.trace_enabled,
                "stored": trace_store.count(),
                "langfuse": tracing_enabled(settings),
            },
        }

    @app.get("/usage")
    def usage() -> dict:
        """Per-provider request and token counts for this process —
        the one place to see what each lane has actually served."""
        from app.usage import tracker as usage_tracker
        return usage_tracker.summary()

    @app.get("/routing")
    def routing() -> dict:
        """The routing layer's live state: the configured chain, each
        provider's health (failures, cooldown), and the token budget."""
        from app.providers.factory import provider_chain
        from app.routing import health_registry
        from app.usage import tracker as usage_tracker
        used = sum(bucket["total_tokens"] for bucket in
                   usage_tracker.summary()["providers"].values())
        return {
            "chain": [p.name for p in provider_chain(settings)],
            "health": health_registry.snapshot(),
            "token_budget": settings.router_token_budget,
            "tokens_used": used,
            "cooldown_seconds": settings.router_cooldown_seconds,
        }

    @app.get("/traces", dependencies=[Depends(require_key)])
    def list_traces(
        limit: int = Query(50, ge=1, le=200),
        name: str | None = Query(default=None),
        status: str | None = Query(default=None),
    ) -> dict:
        """Recent end-to-end traces (newest first), filterable by operation
        name (e.g. `ask`, `agent.tickets`) or status (`ok`, `error`)."""
        return {
            "traces": trace_store.list(limit=limit, name=name, status=status),
            "total": trace_store.count(),
        }

    @app.get("/traces/{trace_id}", dependencies=[Depends(require_key)])
    def get_trace(trace_id: str) -> dict:
        """One end-to-end trace in full: flat span waterfall + nested tree."""
        found = trace_store.get(trace_id)
        if found is None:
            raise HTTPException(status_code=404,
                                detail=f"No trace found with id '{trace_id}'.")
        return found

    @app.get("/packs", dependencies=[Depends(require_key)])
    def list_packs() -> dict:
        """All governed domain packs registered on the platform."""
        return {"packs": pack_manager.list_packs()}

    @app.post("/packs/{pack_name}/ask", dependencies=[Depends(require_key)])
    def pack_ask(pack_name: str, payload: AskRequest) -> dict:
        """Citation-first RAG over one domain pack's approved corpus."""
        try:
            runtime = pack_manager.get(pack_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            response = runtime.ask(payload.question, top_k=payload.top_k)
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "pack": runtime.spec.name,
            "domain": runtime.spec.domain,
            "question": response.question,
            "answer": response.answer,
            "refused": response.refused,
            "provider": response.provider,
            "latency_ms": response.latency_ms,
            "citations": [
                {"source": c.source, "chunk_id": c.chunk_id,
                 "snippet": c.snippet}
                for c in response.citations
            ],
        }

    @app.post("/packs/{pack_name}/tickets", dependencies=[Depends(require_key)])
    def pack_ticket(
        pack_name: str,
        payload: PackTicketRequest,
        x_actor: str | None = Header(default=None),
    ) -> dict:
        """Run a domain pack's governed ticket workflow behind human approval."""
        try:
            runtime = pack_manager.get(pack_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        actor_id = (payload.actor or x_actor or "api").strip() or "api"
        try:
            result = runtime.process_ticket(
                title=payload.title,
                body=payload.body,
                approve=payload.approve,
                actor=actor_id,
                requested_tool=payload.requested_tool,
            )
        except ToolPermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {
            "pack": runtime.spec.name,
            "domain": runtime.spec.domain,
            "ticket": {"title": payload.title, "body": payload.body},
            "category": result.category,
            "priority": result.priority,
            "draft": result.draft,
            "sources": result.sources,
            "status": result.status,
            "action": result.action,
            "steps": result.steps,
        }

    @app.get("/tools", dependencies=[Depends(require_key)])
    def list_tools() -> dict:
        """Registered platform tools and active per-agent permission scopes."""
        policies = {
            name: sorted(tools)
            for name, tools in sorted(DEFAULT_AGENT_SCOPES.items())
        }
        policies["support_ops"] = sorted(
            policy_for_agent("support_ops", settings.agent_allowed_tools).allowed_tools
        )
        return {
            "tools": agent.tools.registry.list_specs(),
            "policies": policies,
        }

    @app.get("/audit", dependencies=[Depends(require_key)])
    def list_audit_entries(
        limit: int = Query(100, ge=1, le=500),
        agent_name: str | None = Query(default=None, alias="agent"),
        event_type: str | None = Query(default=None),
        decision: str | None = Query(default=None),
    ) -> dict:
        """Durable governance audit trail of agent runs and tool calls."""
        return {
            "entries": audit_log.list(
                limit=limit,
                agent=agent_name,
                event_type=event_type,
                decision=decision,
            ),
            "total": audit_log.count(),
        }

    @app.get("/audit/verify", dependencies=[Depends(require_key)])
    def verify_audit_chain() -> dict:
        """Recompute every SHA-256 link in the audit ledger to detect tampering."""
        return audit_log.verify()

    @app.get("/evals")
    def eval_runs() -> dict:
        """Stored eval runs, newest first — the review side of the
        eval harness. Runs land here via `python -m evals.run --save`."""
        from evals.storage import EvalRunStore
        return {"runs": EvalRunStore.from_env().list()}

    @app.get("/evals/dashboard", response_class=HTMLResponse)
    def eval_dashboard() -> str:
        """A small review page over the eval store: every run's
        headline numbers and gate verdict, plus the newest run's
        failing questions spelled out."""
        from evals.storage import EvalRunStore, render_dashboard
        store = EvalRunStore.from_env()
        summaries = store.list()
        latest = store.get(summaries[0]["run_id"]) if summaries else None
        return render_dashboard(summaries, latest)

    @app.get("/evals/{run_id}")
    def eval_run(run_id: str) -> dict:
        """One stored eval run in full, per-item rows included."""
        from evals.storage import EvalRunStore
        payload = EvalRunStore.from_env().get(run_id)
        if payload is None:
            raise HTTPException(status_code=404,
                                detail=f"No eval run named '{run_id}'.")
        return payload

    # ------------------------------------------------------------------
    @app.post("/ingest", dependencies=[Depends(require_key)])
    def ingest(payload: IngestRequest) -> dict:
        with start_span("ingest", {
            "directory": payload.directory,
            "inline_docs": (len(payload.documents)
                            if payload.documents is not None else 0),
        }, settings=settings) as span:
            if payload.directory:
                try:
                    result = ingest_directory(
                        payload.directory, store, embedder,
                        settings.chunk_size, settings.chunk_overlap,
                    )
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=404, detail=str(exc)) from exc
            elif payload.documents:
                result = ingest_texts(
                    payload.documents, store, embedder,
                    settings.chunk_size, settings.chunk_overlap,
                )
            else:
                raise HTTPException(
                    status_code=422,
                    detail="Provide either 'directory' or 'documents'.",
                )
            span.set_output(**result, total_chunks=store.count())
        log.info("ingested: %s (total chunks now %d)", result, store.count())
        if answer_cache is not None:
            answer_cache.clear()  # cached answers must not outlive the corpus
        if search_cache is not None:
            search_cache.clear()  # same for cached search results
        return {**result, "total_chunks": store.count()}

    # ------------------------------------------------------------------
    @app.get("/search", dependencies=[Depends(require_key)])
    def search(q: str = Query(..., min_length=1),
               top_k: int = Query(5, ge=1, le=25),
               response: Response = None) -> dict:
        # Cache key = the request's meaningful inputs: normalized query,
        # top_k, and whether reranking is on (it changes the ranking).
        cache_key = None
        if search_cache is not None:
            cache_key = (
                f"search|rerank={int(settings.rerank_enabled)}|"
                f"top_k={top_k}|{' '.join(q.lower().split())}"
            )
            cached = search_cache.get(cache_key)
            if cached is not None:
                with start_span("cache.hit", {"kind": "search", "top_k": top_k},
                                settings=settings) as cspan:
                    cspan.set_output(hit=True)
                if response is not None:
                    response.headers["X-Cache"] = "HIT"
                return cached
        results = searcher.search(q, top_k=top_k)
        result = {
            "query": q,
            "results": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "source": r.chunk.source,
                    "title": r.chunk.title,
                    "text": r.chunk.text,
                    "score": round(r.score, 6),
                    "cosine": round(r.cosine, 4),
                    "vector_rank": r.vector_rank,
                    "keyword_rank": r.keyword_rank,
                }
                for r in results
            ],
        }
        if search_cache is not None:
            search_cache.put(cache_key, result)
            if response is not None:
                response.headers["X-Cache"] = "MISS"
        return result

    # ------------------------------------------------------------------
    @app.post("/voice/ask", dependencies=[Depends(require_key)])
    def voice_ask(
        payload: VoiceAskRequest,
        x_actor: str | None = Header(default=None),
    ) -> dict:
        """Governed voice turn: WAV/transcript -> RAG with refusal & [n]
        citations -> spoken-citation formatter -> optional 16 kHz WAV TTS."""
        actor_id = (payload.actor or x_actor or "api").strip() or "api"
        target_searcher = searcher
        sys_prompt = None
        min_cos = None
        agent_name = "voice"
        if payload.pack:
            try:
                pack_rt = pack_manager.get(payload.pack)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            target_searcher = pack_rt.searcher
            sys_prompt = pack_rt.spec.system_prompt
            min_cos = pack_rt.spec.min_cosine
            agent_name = f"voice:{pack_rt.spec.name}"
        session = VoiceSession(
            searcher=target_searcher,
            settings=settings,
            audit_log=audit_log,
            system_prompt=sys_prompt,
            min_cosine=min_cos,
            agent_name=agent_name,
        )
        try:
            turn = session.respond(
                transcript=payload.transcript,
                audio_wav_base64=payload.audio_wav_base64,
                top_k=payload.top_k,
                synthesize_audio=payload.synthesize_audio,
                actor=actor_id,
            )
        except VoiceInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "pack": payload.pack,
            "transcript": turn.transcript,
            "stt_provider": turn.stt_provider,
            "answer": turn.written_answer,
            "spoken_answer": turn.spoken_answer,
            "refused": turn.refused,
            "provider": turn.llm_provider,
            "latency_ms": turn.latency_ms,
            "citations": [
                {"source": c.source, "chunk_id": c.chunk_id,
                 "snippet": c.snippet}
                for c in turn.citations
            ],
            "audio_wav_base64": turn.audio_wav_base64,
            "audio_meta": turn.audio_meta,
        }

    # ------------------------------------------------------------------
    @app.post("/ask", dependencies=[Depends(require_key)])
    def ask_endpoint(payload: AskRequest,
                     http_response: Response = None) -> dict:
        if answer_cache is not None:
            cached = answer_cache.get(
                payload.question, payload.top_k, embedder=embedder,
                namespace=settings.llm_provider,
            )
            if cached is not None:
                with start_span("cache.hit", {
                    "kind": "ask",
                    "top_k": payload.top_k,
                    "namespace": settings.llm_provider,
                }, settings=settings) as cspan:
                    cspan.set_output(hit=True)
                if http_response is not None:
                    http_response.headers["X-Cache"] = "HIT"
                return cached
        try:
            response = rag.ask(payload.question, searcher, settings,
                               top_k=payload.top_k)
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        result = {
            "question": response.question,
            "answer": response.answer,
            "refused": response.refused,
            "provider": response.provider,
            "latency_ms": response.latency_ms,
            "citations": [
                {"source": c.source, "chunk_id": c.chunk_id,
                 "snippet": c.snippet}
                for c in response.citations
            ],
        }
        if answer_cache is not None:
            answer_cache.put(
                payload.question, payload.top_k, result,
                embedder=embedder, namespace=settings.llm_provider,
            )
            if http_response is not None:
                http_response.headers["X-Cache"] = "MISS"
        return result

    # ------------------------------------------------------------------
    @app.post("/summarize", dependencies=[Depends(require_key)])
    def summarize_endpoint(payload: SummarizeRequest) -> dict:
        """Summarize raw text, a ticket thread (messages), or one KB
        article (source). Long input is map-reduced automatically."""
        provided = [payload.text is not None, payload.messages is not None,
                    payload.source is not None]
        if sum(provided) != 1:
            raise HTTPException(
                status_code=422,
                detail="Provide exactly one of 'text', 'messages', 'source'.",
            )
        try:
            if payload.text is not None:
                result = summarize.summarize_text(settings, payload.text)
            elif payload.messages is not None:
                result = summarize.summarize_thread(settings, payload.messages)
            else:
                result = summarize.summarize_source(
                    settings, store, payload.source)
                if result is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"No knowledge-base article named "
                               f"'{payload.source}'.",
                    )
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "summary": result.summary,
            "provider": result.provider,
            "sections": result.sections,
            "latency_ms": result.latency_ms,
            "source": payload.source,
        }

    # ------------------------------------------------------------------
    @app.post("/agent/classify", dependencies=[Depends(require_key)])
    def classify_endpoint(payload: ClassifyRequest) -> dict:
        """Classify one ticket. Rules by default (deterministic, $0);
        with AGENT_CLASSIFIER=llm the model answers through structured
        outputs — its category is schema-validated before it is trusted,
        and the response names which classifier actually ran."""
        if settings.agent_classifier == "llm":
            result = classify_ticket_llm(payload.title, payload.body, settings)
            return {
                "category": result.category,
                "priority": result.priority,
                "classifier": result.source,
                "rationale": result.rationale,
            }
        category, priority = classify_ticket(payload.title, payload.body)
        return {
            "category": category,
            "priority": priority,
            "classifier": "rules",
            "rationale": "",
        }

    # ------------------------------------------------------------------
    @app.post("/agent/multi", dependencies=[Depends(require_key)])
    def run_multi_agent(
        payload: MultiAgentRequest,
        x_actor: str | None = Header(default=None),
    ) -> dict:
        """Run the governed four-specialist multi-agent workflow:
        triage -> research -> compliance review -> approval gate -> action."""
        actor_id = (payload.actor or x_actor or "api").strip() or "api"
        coordinator = multi_coordinator
        if payload.pack:
            try:
                pack_rt = pack_manager.get(payload.pack)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            coordinator = MultiAgentCoordinator(
                searcher=pack_rt.searcher,
                settings=settings,
                audit_log=audit_log,
                tool_registry=pack_rt.tools.registry,
                classify_fn=pack_rt.spec.classify_fn,
                action_tool_name=pack_rt.spec.action_tool_name,
                min_cosine=pack_rt.spec.min_cosine,
                coordinator_name=f"multi_agent:{pack_rt.spec.name}",
            )
        try:
            result = coordinator.run(
                title=payload.title,
                body=payload.body,
                approve=payload.approve,
                strict_complete=payload.strict_complete,
                actor=actor_id,
            )
        except ToolPermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "pack": payload.pack,
            "ticket": {"title": payload.title, "body": payload.body},
            "category": result.category,
            "priority": result.priority,
            "status": result.status,
            "draft": result.draft,
            "sources": result.sources,
            "gaps": result.gaps,
            "compliance": result.compliance.to_dict(),
            "handoffs": [h.to_dict() for h in result.handoffs],
            "action": result.action,
        }

    # ------------------------------------------------------------------
    @app.post("/agent/research", dependencies=[Depends(require_key)])
    def run_research(
        payload: ResearchRequest,
        x_actor: str | None = Header(default=None),
    ) -> dict:
        """Decompose a multi-part question, retrieve per sub-question under
        a read-only tool scope, synthesize with [n] citations, and list gaps."""
        actor_id = (payload.actor or x_actor or "api").strip() or "api"
        runner = research_agent
        if payload.pack:
            try:
                pack_rt = pack_manager.get(payload.pack)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            runner = ResearchAgent(
                searcher=pack_rt.searcher,
                settings=settings,
                audit_log=audit_log,
                min_cosine=pack_rt.spec.min_cosine,
                agent_name=f"research:{pack_rt.spec.name}",
            )
        try:
            result = runner.run(
                payload.question,
                max_subquestions=payload.max_subquestions,
                planner=payload.planner,
                actor=actor_id,
            )
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "question": result.question,
            "pack": payload.pack,
            "status": result.status,
            "refused": result.refused,
            "answer": result.answer,
            "provider": result.provider,
            "latency_ms": result.latency_ms,
            "subquestions": [sq.to_dict() for sq in result.subquestions],
            "gaps": result.gaps,
            "citations": [
                {"source": c.source, "chunk_id": c.chunk_id,
                 "snippet": c.snippet}
                for c in result.citations
            ],
        }

    # ------------------------------------------------------------------
    @app.post("/agent/tickets", dependencies=[Depends(require_key)])
    def process_ticket(
        payload: TicketRequest,
        x_actor: str | None = Header(default=None),
    ) -> dict:
        """Run the support-ops agent on one ticket. Without approve=true
        the agent classifies, retrieves, and drafts — but takes NO action."""
        actor_id = (payload.actor or x_actor or "api").strip() or "api"
        try:
            result = agent.process_ticket(
                title=payload.title,
                body=payload.body,
                approve=payload.approve,
                actor=actor_id,
                notify_slack=payload.notify_slack,
            )
        except ToolPermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {
            "ticket": {"title": payload.title, "body": payload.body},
            "category": result.category,
            "priority": result.priority,
            "draft": result.draft,
            "sources": result.sources,
            "status": result.status,
            "action": result.action,
            "steps": result.steps,
        }

    # ------------------------------------------------------------------
    @app.post("/adapters/zendesk/webhook", dependencies=[Depends(require_key)])
    async def zendesk_webhook(
        request: Request,
        x_actor: str | None = Header(default=None),
        x_zendesk_webhook_signature: str | None = Header(default=None),
        x_zendesk_webhook_signature_timestamp: str | None = Header(default=None),
    ) -> dict:
        """Accept a Zendesk v2 ticket webhook payload, run Gilia's governed
        draft/approval workflow, and stage or send a Zendesk ticket update."""
        raw_body = await request.body()
        try:
            verify_zendesk_signature(
                settings.zendesk_webhook_secret,
                signature=x_zendesk_webhook_signature,
                timestamp=x_zendesk_webhook_signature_timestamp,
                raw_body=raw_body,
            )
        except ZendeskSignatureError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid JSON body: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422, detail="Expected a JSON object payload."
            )

        actor_id = (
            str(payload.get("actor") or x_actor or "zendesk-webhook").strip()
            or "zendesk-webhook"
        )
        try:
            return zendesk_adapter.handle_webhook(
                payload,
                approve=bool(payload.get("approve", False)),
                public_reply=bool(payload.get("public_reply", False)),
                pack=(str(payload["pack"]) if payload.get("pack") else None),
                actor=actor_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


app = create_app()
