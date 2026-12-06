"""End-to-end request tracing — built-in in-memory span trees + optional Langfuse.

Every request through Gilia (RAG answers, hybrid search, summarization,
structured classification, and the support-ops agent loop/graph) produces
one trace made of nested, timed spans:

    ask
      └── rag.ask
            ├── retrieval.search (→ retrieval.rerank)
            └── router.generate
                  ├── provider.ollama  [error: connection refused]
                  └── provider.gemini  [ok: 310 ms]

Design rules:
1. Works out of the box for $0 with zero external keys: recent traces live
   in a bounded, thread-safe in-memory ring buffer (`trace_store`, exposed
   at `GET /traces` and `GET /traces/{trace_id}`) and propagate automatically
   across call layers via `contextvars`. Every traced HTTP response carries
   an `X-Trace-Id` header (honoring an incoming safe `X-Trace-Id` when sent).
2. Optional Langfuse forwarding stays fully opt-in: only when BOTH
   `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set is the `langfuse`
   package lazily imported and fed the same root traces and stage spans.
3. Tracing must NEVER break application work: internal bookkeeping errors
   and Langfuse SDK errors are caught and logged, while real application
   exceptions pass straight through after recording `status="error"` on the
   active span.
"""
from __future__ import annotations

import contextvars
import re
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.logging_config import get_logger

log = get_logger(__name__)

_SAFE_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{4,64}$")

_client = None
_client_tried = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_trace_id(candidate: str | None = None) -> str:
    """Accept a caller-supplied X-Trace-Id if safe; otherwise mint a new one."""
    if candidate and _SAFE_TRACE_ID_RE.match(candidate.strip()):
        return candidate.strip()
    return uuid.uuid4().hex[:16]


def _new_span_id() -> str:
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# Optional Langfuse sink (lazy import, silent degradation)
# ---------------------------------------------------------------------------

def _get_client(settings):
    """Return the Langfuse client, or None when tracing keys are off/unavailable."""
    global _client, _client_tried
    if settings is None:
        return None
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    if _client is not None:
        return _client
    if _client_tried:
        return None
    _client_tried = True
    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        log.info("Langfuse tracing enabled (host=%s)", settings.langfuse_host)
    except Exception as exc:  # package missing or bad config — stay silent
        log.warning("Langfuse tracing unavailable (%s); continuing without it.",
                    exc)
        _client = None
    return _client


def tracing_enabled(settings) -> bool:
    """True when external Langfuse export is configured and reachable."""
    return _get_client(settings) is not None


@contextmanager
def trace_span(settings, name: str, input_data: dict | None = None):
    """Direct Langfuse span helper (kept compatible with M5 callers/tests).

    Yields None when Langfuse keys are not configured; otherwise starts a
    Langfuse trace + span and yields a handle with `.end(output=...)`.
    """
    client = _get_client(settings)
    if client is None:
        yield None
        return
    started = time.monotonic()
    span = None
    try:
        trace = client.trace(name=name, input=input_data)
        span = trace.span(name=name, input=input_data)
    except Exception as exc:
        log.warning("Langfuse trace start failed: %s", exc)
        yield None
        return

    class _Span:
        def end(self, output=None):
            try:
                span.end(output=output,
                         metadata={"duration_ms": round(
                             (time.monotonic() - started) * 1000)})
                client.flush()
            except Exception as exc:
                log.warning("Langfuse trace end failed: %s", exc)

    yield _Span()


# ---------------------------------------------------------------------------
# Built-in end-to-end span model + bounded ring-buffer store
# ---------------------------------------------------------------------------

@dataclass
class SpanRecord:
    span_id: str
    parent_span_id: str | None
    name: str
    started_at: str
    duration_ms: float = 0.0
    status: str = "ok"  # ok | error
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "input": dict(self.input),
            "output": dict(self.output),
            "error": self.error,
        }


@dataclass
class TraceRecord:
    trace_id: str
    name: str
    started_at: str
    duration_ms: float = 0.0
    status: str = "ok"  # ok | error
    metadata: dict[str, Any] = field(default_factory=dict)
    spans: list[SpanRecord] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "started_at": self.started_at,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "span_count": len(self.spans),
            "stages": [s.name for s in self.spans],
            "metadata": dict(self.metadata),
        }

    def to_dict(self) -> dict[str, Any]:
        spans_out = [s.to_dict() for s in self.spans]
        return {
            **self.summary(),
            "spans": spans_out,
            "tree": _build_span_tree(spans_out),
        }


def _build_span_tree(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct nested parent->children hierarchy from flat ordered spans."""
    nodes: dict[str, dict[str, Any]] = {}
    roots: list[dict[str, Any]] = []
    for s in spans:
        node = {**s, "children": []}
        nodes[s["span_id"]] = node
    for s in spans:
        node = nodes[s["span_id"]]
        parent_id = s.get("parent_span_id")
        if parent_id and parent_id in nodes:
            nodes[parent_id]["children"].append(node)
        else:
            roots.append(node)
    return roots


class TraceStore:
    """Thread-safe bounded ring buffer of recent end-to-end traces."""

    def __init__(self, max_entries: int = 200, enabled: bool = True) -> None:
        self._lock = threading.Lock()
        self._enabled = enabled
        self._max_entries = max(1, max_entries)
        self._order: deque[str] = deque()
        self._by_id: dict[str, TraceRecord] = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def configure(self, *, enabled: bool | None = None,
                  max_entries: int | None = None) -> None:
        with self._lock:
            if enabled is not None:
                self._enabled = bool(enabled)
            if max_entries is not None and max_entries >= 1:
                self._max_entries = int(max_entries)
                while len(self._order) > self._max_entries:
                    oldest = self._order.popleft()
                    self._by_id.pop(oldest, None)

    def record(self, trace: TraceRecord) -> None:
        if not self._enabled:
            return
        with self._lock:
            if trace.trace_id in self._by_id:
                try:
                    self._order.remove(trace.trace_id)
                except ValueError:
                    pass
            elif len(self._order) >= self._max_entries:
                oldest = self._order.popleft()
                self._by_id.pop(oldest, None)
            self._order.append(trace.trace_id)
            self._by_id[trace.trace_id] = trace

    def list(self, *, limit: int = 50, name: str | None = None,
             status: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            records = [self._by_id[tid] for tid in reversed(self._order)
                       if tid in self._by_id]
        out: list[dict[str, Any]] = []
        for rec in records:
            if name and rec.name != name:
                continue
            if status and rec.status != status:
                continue
            out.append(rec.summary())
            if len(out) >= max(1, limit):
                break
        return out

    def get(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._by_id.get(trace_id)
            return rec.to_dict() if rec is not None else None

    def count(self) -> int:
        with self._lock:
            return len(self._by_id)

    def reset(self) -> None:
        with self._lock:
            self._order.clear()
            self._by_id.clear()


# Process-wide store — same pattern as app/usage.py and app/routing.py.
trace_store = TraceStore()


@dataclass
class _ActiveTrace:
    record: TraceRecord
    span_stack: list[str] = field(default_factory=list)
    lf_client: Any = None
    lf_trace: Any = None


_active_trace: contextvars.ContextVar[_ActiveTrace | None] = (
    contextvars.ContextVar("gilia_active_trace", default=None)
)


class SpanHandle:
    """Mutable handle yielded inside `start_span` / `start_trace`."""

    def __init__(self, record: SpanRecord | None = None,
                 trace: TraceRecord | None = None) -> None:
        self.record = record
        self.trace = trace

    @property
    def trace_id(self) -> str | None:
        if self.trace is not None:
            return self.trace.trace_id
        ctx = _active_trace.get()
        return ctx.record.trace_id if ctx is not None else None

    @property
    def span_id(self) -> str | None:
        return self.record.span_id if self.record is not None else None

    def set_output(self, data: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if self.record is None:
            return
        if data:
            self.record.output.update(data)
        if kwargs:
            self.record.output.update(kwargs)

    def set_metadata(self, data: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if self.trace is None:
            return
        if data:
            self.trace.metadata.update(data)
        if kwargs:
            self.trace.metadata.update(kwargs)

    def mark_error(self, error: str) -> None:
        if self.record is not None:
            self.record.status = "error"
            self.record.error = error
        if self.trace is not None:
            self.trace.status = "error"

    def end(self, output: dict[str, Any] | None = None) -> None:
        if output:
            self.set_output(output)


def current_trace_id() -> str | None:
    ctx = _active_trace.get()
    return ctx.record.trace_id if ctx is not None else None


@contextmanager
def start_trace(name: str, *, trace_id: str | None = None,
                input_data: dict[str, Any] | None = None,
                metadata: dict[str, Any] | None = None,
                settings=None,
                store: TraceStore | None = None):
    """Open a root trace for an incoming HTTP request or standalone job."""
    target_store = store or trace_store
    enabled = (settings.trace_enabled if settings is not None and
               hasattr(settings, "trace_enabled") else target_store.enabled)
    lf_client = _get_client(settings) if settings is not None else None

    if not enabled and lf_client is None:
        yield SpanHandle()
        return

    tid = normalize_trace_id(trace_id)
    meta = dict(metadata or {})
    if input_data:
        meta.setdefault("input", dict(input_data))
    record = TraceRecord(
        trace_id=tid,
        name=name,
        started_at=_now_iso(),
        metadata=meta,
    )
    lf_trace = None
    if lf_client is not None:
        try:
            lf_trace = lf_client.trace(name=name, input=input_data)
        except Exception as exc:
            log.warning("Langfuse trace start failed: %s", exc)

    ctx = _ActiveTrace(record=record, lf_client=lf_client, lf_trace=lf_trace)
    token = _active_trace.set(ctx)
    started = time.perf_counter()
    handle = SpanHandle(trace=record)
    try:
        yield handle
    except BaseException as exc:
        record.status = "error"
        record.metadata["error"] = str(exc)[:300]
        raise
    finally:
        record.duration_ms = round((time.perf_counter() - started) * 1000, 2)
        if any(s.status == "error" for s in record.spans):
            # Only flip root trace to error if no stage succeeded afterwards
            # (e.g. a provider fallback error followed by a winning provider
            # keeps the overall request status "ok" unless the root failed).
            pass
        _active_trace.reset(token)
        if enabled:
            try:
                target_store.record(record)
            except Exception as exc:
                log.warning("Trace store record failed: %s", exc)
        if lf_client is not None:
            try:
                lf_client.flush()
            except Exception as exc:
                log.warning("Langfuse flush failed: %s", exc)


@contextmanager
def start_span(name: str, input_data: dict[str, Any] | None = None,
               *, settings=None):
    """Record one stage span inside the active trace.

    If called directly from Python when no root trace is open yet (for
    example `rag.ask(...)` or `agent.process_ticket(...)` in a script or
    unit test), automatically opens an implicit root trace so standalone
    calls produce complete end-to-end traces too.
    """
    ctx = _active_trace.get()
    if ctx is None:
        if not trace_store.enabled and _get_client(settings) is None:
            yield SpanHandle()
            return
        with start_trace(name, input_data=input_data, settings=settings):
            with start_span(name, input_data=input_data, settings=settings) as h:
                yield h
        return

    parent_id = ctx.span_stack[-1] if ctx.span_stack else None
    span_rec = SpanRecord(
        span_id=_new_span_id(),
        parent_span_id=parent_id,
        name=name,
        started_at=_now_iso(),
        input=dict(input_data or {}),
    )
    ctx.record.spans.append(span_rec)
    ctx.span_stack.append(span_rec.span_id)

    lf_span = None
    if ctx.lf_trace is not None:
        try:
            lf_span = ctx.lf_trace.span(name=name, input=input_data)
        except Exception as exc:
            log.warning("Langfuse child span start failed: %s", exc)

    started = time.perf_counter()
    handle = SpanHandle(record=span_rec, trace=ctx.record)
    try:
        yield handle
    except BaseException as exc:
        span_rec.status = "error"
        span_rec.error = str(exc)[:300]
        raise
    finally:
        span_rec.duration_ms = round((time.perf_counter() - started) * 1000, 2)
        if ctx.span_stack and ctx.span_stack[-1] == span_rec.span_id:
            ctx.span_stack.pop()
        if lf_span is not None:
            try:
                lf_span.end(
                    output=span_rec.output or None,
                    metadata={
                        "duration_ms": span_rec.duration_ms,
                        "status": span_rec.status,
                        **({"error": span_rec.error} if span_rec.error else {}),
                    },
                )
            except Exception as exc:
                log.warning("Langfuse child span end failed: %s", exc)
