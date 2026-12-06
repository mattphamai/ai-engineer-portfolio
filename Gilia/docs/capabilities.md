# Gilia Capabilities Guide (Plain-Words Reference)

Every capability in Gilia exists to solve a concrete problem in governed AI operations. This guide explains each capability in plain language: **what it does**, **why it is there**, and **what its boundaries are**.

---

## End-to-End Tracing (`app/tracing.py`, `GET /traces`)

**What it does:** Every request through Gilia (answering a question, searching the knowledge base, summarizing a document, or processing a support ticket) gets a unique trace ID (`X-Trace-Id` response header) and a tree of timed sub-steps called *spans*. A single `/ask` or `/agent/tickets` trace shows the exact sequence of stages that ran — hybrid retrieval, optional reranking, model routing across providers (including any failed local or hosted call before a fallback succeeded), citation extraction, ticket classification, the human approval gate, and tool execution — along with each stage's inputs, outputs, status, and duration in milliseconds. Recent traces are stored in a bounded in-memory ring buffer (`TRACE_MAX_ENTRIES`, default `200`) and can be inspected immediately via `GET /traces` and `GET /traces/{trace_id}` with zero external accounts. When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, the same root traces and child spans are also forwarded to Langfuse's free tier.

**Why it is there:** Looking only at the final JSON response tells you *what* the system answered, not *why* it took four seconds, *which* provider failed before a fallback caught it, or *where* an unexpected refusal happened. End-to-end traces let an engineer debug latency, fallback behavior, and agent control flow in seconds without adding paid infrastructure or risking request crashes when tracing is disabled.

**Honest scope:** The built-in trace store is an in-process ring buffer meant for live debugging and inspection, so restarting the server clears it. Long-term external trace retention uses the optional Langfuse sink, while permanent governance records of agent decisions and tool actions live in the separate Agent Audit Log.

---

## Agent Audit Log (`app/audit.py`, `GET /audit`, `GET /audit/verify`)

**What it does:** Every agent run and every tool action writes a permanent, append-only record to a JSON Lines ledger on disk (`data/audit/audit.jsonl`, configurable via `GILIA_AUDIT_LOG`). Each record captures *which* agent ran, *who* triggered or approved it (`actor` / `X-Actor`), the SHA-256 fingerprint of the input and draft, the exact knowledge-base sources retrieved, whether a human approved execution, which tool ran (and whether it was dry-run or live), and the matching `trace_id`. Each entry also hashes its own contents together with the previous entry's hash (`prev_hash` → `entry_hash`), forming a tamper-evident SHA-256 chain verified on demand by `GET /audit/verify`.

**Why it is there:** In regulated or high-stakes workflows (healthcare, banking, customer refunds), runtime logs that roll over after a few hundred requests are not an audit trail. Teams and auditors need a durable answer to "what did the agent see, did a human approve it, what did it touch, and has anyone edited the record afterward?"

**Honest scope:** Hash chaining detects accidental corruption or silent edits/deletions inside the ledger file; in a multi-host production deployment, the ledger head hash would also be anchored in write-once object storage or an external append-only database so a host administrator could not rewrite the entire file from entry 1.
