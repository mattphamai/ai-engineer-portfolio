"""Typed Python client for the Gilia governed agent platform.

Built directly on `httpx` (already part of Gilia's $0 dependency stack),
with zero extra runtime dependencies:

    from gilia_sdk import GiliaClient

    with GiliaClient("http://localhost:8001", api_key="...", actor="ops-cli") as gilia:
        ans = gilia.ask("How do refunds work?")
        if not ans.refused:
            print(ans.answer, ans.citations)

Every mutating call defaults to `approve=False` so callers must opt in to
human approval explicitly, matching the server's safety contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx


class GiliaAPIError(RuntimeError):
    """Base error raised on non-2xx responses from the Gilia API."""

    def __init__(self, status_code: int, detail: str,
                 trace_id: str | None = None) -> None:
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
        self.trace_id = trace_id


class GiliaAuthError(GiliaAPIError):
    """401 Unauthorized (missing or invalid X-API-Key)."""


class GiliaPermissionError(GiliaAPIError):
    """403 Forbidden (tool scope violation or blocked action)."""


class GiliaNotFoundError(GiliaAPIError):
    """404 Not Found (unknown pack, trace, eval run, or KB source)."""


@dataclass(frozen=True)
class CitationItem:
    source: str
    chunk_id: str
    snippet: str


@dataclass(frozen=True)
class AskResult:
    question: str
    answer: str
    refused: bool
    citations: list[CitationItem]
    provider: str | None = None
    latency_ms: int | None = None
    pack: str | None = None
    trace_id: str | None = None
    cache_status: str | None = None


@dataclass(frozen=True)
class TicketResult:
    category: str
    priority: str
    draft: str
    sources: list[str]
    status: str
    action: dict[str, Any] | None
    steps: list[str]
    pack: str | None = None
    trace_id: str | None = None


@dataclass(frozen=True)
class ResearchReply:
    question: str
    status: str
    refused: bool
    answer: str
    subquestions: list[dict[str, Any]]
    gaps: list[str]
    citations: list[CitationItem]
    provider: str | None = None
    latency_ms: int | None = None
    pack: str | None = None
    trace_id: str | None = None


@dataclass(frozen=True)
class MultiAgentReply:
    category: str
    priority: str
    status: str
    draft: str
    sources: list[str]
    gaps: list[str]
    compliance: dict[str, Any]
    handoffs: list[dict[str, Any]] = field(default_factory=list)
    action: dict[str, Any] | None = None
    pack: str | None = None
    trace_id: str | None = None


def _parse_citations(raw: list[dict[str, Any]] | None) -> list[CitationItem]:
    return [
        CitationItem(
            source=item["source"],
            chunk_id=item["chunk_id"],
            snippet=item["snippet"],
        )
        for item in (raw or [])
    ]


class GiliaClient:
    """Small synchronous SDK for Gilia's RAG, agent, pack, and governance APIs."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        api_key: str = "",
        actor: str = "",
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.actor = actor
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(
            base_url=self.base_url, timeout=timeout
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> "GiliaClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _headers(self, *, trace_id: str | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.api_key:
            hdrs["X-API-Key"] = self.api_key
        if self.actor:
            hdrs["X-Actor"] = self.actor
        if trace_id:
            hdrs["X-Trace-Id"] = trace_id
        return hdrs

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> httpx.Response:
        clean_params = (
            {k: v for k, v in params.items() if v is not None}
            if params else None
        )
        resp = self._http.request(
            method,
            path,
            params=clean_params,
            json=json_body,
            headers=self._headers(trace_id=trace_id),
        )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            resp_tid = resp.headers.get("X-Trace-Id")
            if resp.status_code == 401:
                raise GiliaAuthError(401, str(detail), trace_id=resp_tid)
            if resp.status_code == 403:
                raise GiliaPermissionError(403, str(detail), trace_id=resp_tid)
            if resp.status_code == 404:
                raise GiliaNotFoundError(404, str(detail), trace_id=resp_tid)
            raise GiliaAPIError(resp.status_code, str(detail), trace_id=resp_tid)
        return resp

    # -- Core & KB ---------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health").json()

    def ingest_documents(self, documents: list[dict[str, str]]) -> dict[str, Any]:
        return self._request(
            "POST", "/ingest", json_body={"documents": documents}
        ).json()

    def ingest_directory(self, directory: str) -> dict[str, Any]:
        return self._request(
            "POST", "/ingest", json_body={"directory": directory}
        ).json()

    def search(self, query: str, *, top_k: int = 5) -> dict[str, Any]:
        return self._request(
            "GET", "/search", params={"q": query, "top_k": top_k}
        ).json()

    # -- RAG & Summarization -----------------------------------------------
    def ask(
        self,
        question: str,
        *,
        top_k: int = 5,
        pack: str | None = None,
        trace_id: str | None = None,
    ) -> AskResult:
        endpoint = f"/packs/{pack}/ask" if pack else "/ask"
        resp = self._request(
            "POST",
            endpoint,
            json_body={"question": question, "top_k": top_k},
            trace_id=trace_id,
        )
        data = resp.json()
        return AskResult(
            question=data["question"],
            answer=data["answer"],
            refused=data["refused"],
            citations=_parse_citations(data.get("citations")),
            provider=data.get("provider"),
            latency_ms=data.get("latency_ms"),
            pack=data.get("pack", pack),
            trace_id=resp.headers.get("X-Trace-Id"),
            cache_status=resp.headers.get("X-Cache"),
        )

    def summarize(
        self,
        *,
        text: str | None = None,
        messages: list[str] | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        body = {
            k: v
            for k, v in (("text", text), ("messages", messages), ("source", source))
            if v is not None
        }
        return self._request("POST", "/summarize", json_body=body).json()

    # -- Governed Agents & Packs -------------------------------------------
    def submit_ticket(
        self,
        title: str,
        body: str = "",
        *,
        approve: bool = False,
        pack: str | None = None,
        notify_slack: bool = False,
        requested_tool: str | None = None,
        trace_id: str | None = None,
    ) -> TicketResult:
        if pack:
            payload: dict[str, Any] = {
                "title": title,
                "body": body,
                "approve": approve,
            }
            if requested_tool:
                payload["requested_tool"] = requested_tool
            resp = self._request(
                "POST", f"/packs/{pack}/tickets", json_body=payload, trace_id=trace_id
            )
        else:
            resp = self._request(
                "POST",
                "/agent/tickets",
                json_body={
                    "title": title,
                    "body": body,
                    "approve": approve,
                    "notify_slack": notify_slack,
                },
                trace_id=trace_id,
            )
        data = resp.json()
        return TicketResult(
            category=data["category"],
            priority=data["priority"],
            draft=data["draft"],
            sources=list(data.get("sources") or []),
            status=data["status"],
            action=data.get("action"),
            steps=list(data.get("steps") or []),
            pack=data.get("pack", pack),
            trace_id=resp.headers.get("X-Trace-Id"),
        )

    def research(
        self,
        question: str,
        *,
        pack: str | None = None,
        max_subquestions: int = 4,
        planner: str = "rules",
        trace_id: str | None = None,
    ) -> ResearchReply:
        resp = self._request(
            "POST",
            "/agent/research",
            json_body={
                "question": question,
                "pack": pack,
                "max_subquestions": max_subquestions,
                "planner": planner,
            },
            trace_id=trace_id,
        )
        data = resp.json()
        return ResearchReply(
            question=data["question"],
            status=data["status"],
            refused=data["refused"],
            answer=data["answer"],
            subquestions=list(data.get("subquestions") or []),
            gaps=list(data.get("gaps") or []),
            citations=_parse_citations(data.get("citations")),
            provider=data.get("provider"),
            latency_ms=data.get("latency_ms"),
            pack=data.get("pack"),
            trace_id=resp.headers.get("X-Trace-Id"),
        )

    def multi_agent(
        self,
        title: str,
        body: str = "",
        *,
        approve: bool = False,
        pack: str | None = None,
        strict_complete: bool = False,
        trace_id: str | None = None,
    ) -> MultiAgentReply:
        resp = self._request(
            "POST",
            "/agent/multi",
            json_body={
                "title": title,
                "body": body,
                "approve": approve,
                "pack": pack,
                "strict_complete": strict_complete,
            },
            trace_id=trace_id,
        )
        data = resp.json()
        return MultiAgentReply(
            category=data["category"],
            priority=data["priority"],
            status=data["status"],
            draft=data["draft"],
            sources=list(data.get("sources") or []),
            gaps=list(data.get("gaps") or []),
            compliance=dict(data.get("compliance") or {}),
            handoffs=list(data.get("handoffs") or []),
            action=data.get("action"),
            pack=data.get("pack"),
            trace_id=resp.headers.get("X-Trace-Id"),
        )

    def voice_ask(
        self,
        *,
        transcript: str | None = None,
        audio_wav_base64: str | None = None,
        pack: str | None = None,
        synthesize_audio: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/voice/ask",
            json_body={
                "transcript": transcript,
                "audio_wav_base64": audio_wav_base64,
                "pack": pack,
                "synthesize_audio": synthesize_audio,
            },
        ).json()

    # -- Platform Governance & Observability -------------------------------
    def list_packs(self) -> list[dict[str, Any]]:
        return self._request("GET", "/packs").json()["packs"]

    def list_tools(self) -> dict[str, Any]:
        return self._request("GET", "/tools").json()

    def list_traces(
        self,
        *,
        limit: int = 50,
        name: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/traces",
            params={"limit": limit, "name": name, "status": status},
        ).json()

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        return self._request("GET", f"/traces/{trace_id}").json()

    def list_audit(
        self,
        *,
        limit: int = 100,
        agent: str | None = None,
        event_type: str | None = None,
        decision: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/audit",
            params={
                "limit": limit,
                "agent": agent,
                "event_type": event_type,
                "decision": decision,
            },
        ).json()

    def verify_audit(self) -> dict[str, Any]:
        return self._request("GET", "/audit/verify").json()

    def zendesk_webhook(
        self,
        ticket: dict[str, Any],
        *,
        approve: bool = False,
        public_reply: bool = False,
        pack: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/adapters/zendesk/webhook",
            json_body={
                "ticket": ticket,
                "approve": approve,
                "public_reply": public_reply,
                "pack": pack,
            },
        ).json()
