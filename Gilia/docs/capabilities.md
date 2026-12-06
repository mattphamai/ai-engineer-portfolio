# Gilia Capabilities Guide (Plain-Words Reference)

Every capability in Gilia exists to solve a concrete problem in governed AI operations. This guide explains each capability in plain language: **what it does**, **why it is there**, and **what its boundaries are**.

---

## End-to-End Tracing (`app/tracing.py`, `GET /traces`)

**What it does:** Every request through Gilia (answering a question, searching the knowledge base, summarizing a document, or processing a support ticket) gets a unique trace ID (`X-Trace-Id` response header) and a tree of timed sub-steps called *spans*. A single `/ask` or `/agent/tickets` trace shows the exact sequence of stages that ran — hybrid retrieval, optional reranking, model routing across providers (including any failed local or hosted call before a fallback succeeded), citation extraction, ticket classification, the human approval gate, and tool execution — along with each stage's inputs, outputs, status, and duration in milliseconds. Recent traces are stored in a bounded in-memory ring buffer (`TRACE_MAX_ENTRIES`, default `200`) and can be inspected immediately via `GET /traces` and `GET /traces/{trace_id}` with zero external accounts. When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, the same root traces and child spans are also forwarded to Langfuse's free tier.

**Why it is there:** Looking only at the final JSON response tells you *what* the system answered, not *why* it took four seconds, *which* provider failed before a fallback caught it, or *where* an unexpected refusal happened. End-to-end traces let an engineer debug latency, fallback behavior, and agent control flow in seconds without adding paid infrastructure or risking request crashes when tracing is disabled.

**Honest scope:** The built-in trace store is an in-process ring buffer meant for live debugging and inspection, so restarting the server clears it. Long-term external trace retention uses the optional Langfuse sink, while permanent governance records of agent decisions and tool actions live in the separate Agent Audit Log.
