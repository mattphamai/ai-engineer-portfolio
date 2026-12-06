# Gilia Architecture

Gilia is a single governed agent platform built around one rule: **every domain pack, interface, and agent workflow runs through the same evidence gate, model router, scoped tool runner, trace collector, and hash-chained audit ledger.**

## System Overview

```mermaid
flowchart TB
    subgraph Clients["Clients & Entry Surfaces"]
        UI["React Support Console (frontend/)"]
        SDK["Python SDK (gilia_sdk/)"]
        ZD["Zendesk v2 Webhook (/adapters/zendesk/webhook)"]
        VOICE["Voice Interface (/voice/ask: Whisper STT + WAV TTS)"]
        MCP["MCP Clients (mcp_server/: stdio & Bearer SSE)"]
    end

    subgraph API["FastAPI Governance Boundary (app/main.py)"]
        AUTH["API-Key Auth + Rate Limiter + X-Trace-Id Middleware"]
        CACHE["Response & Semantic Answer Caches (app/cache.py)"]
    end

    subgraph Modes["Governed Execution Modes"]
        RAG["Citation-First RAG (app/rag.py)"]
        OPS["Support-Ops Agent: Loop & LangGraph (app/agent/)"]
        RES["Read-Only Research Agent (app/agent/research.py)"]
        MULTI["Multi-Agent Separation of Duties (app/agent/multi.py)"]
        PACKS["Domain Packs: Support · Hospital · Banking · Music · Media (app/packs/)"]
    end

    subgraph Core["Platform Core"]
        INGEST["Multi-Format Ingestion: .md .txt .html .vtt .srt .json (app/ingestion/)"]
        SEARCH["Hybrid Search: pgvector Cosine + BM25 + RRF + Rerank (app/retrieval/)"]
        ROUTER["Circuit-Breaking Model Router + Token Budget (app/routing.py)"]
        TOOLS["Enforced ScopedToolRunner + Human Approval Gate (app/tools.py)"]
    end

    subgraph Lanes["LLM Provider Lanes ($0 Local + Free Hosted + Cloud)"]
        OLLAMA["Ollama Local (gpt-oss:120b)"]
        GEMINI["Google Gemini (Free Tier)"]
        GROQ["Groq (Free Tier)"]
        CLAUDE["Anthropic Claude (Interface + Mocked)"]
        BEDROCK["AWS Bedrock (SigV4 Converse)"]
    end

    subgraph Connectors["Scoped External Connectors (Dry-Run by Default)"]
        GH["GitHub Issues"]
        SLACK["Slack Web API"]
        ZDC["Zendesk REST v2"]
        DOM["Domain Pack Handoff Connectors"]
    end

    subgraph Gov["Observability, Audit & Release Gates"]
        TRACE["End-to-End Span Store + Opt-In Langfuse (app/tracing.py)"]
        AUDIT["SHA-256 Hash-Chained JSONL Audit Log (app/audit.py)"]
        USAGE["Per-Provider Token & Request Tracker (app/usage.py)"]
        EVAL["40-Item Golden Eval Harness + CI Gate + Review UI (evals/)"]
    end

    Clients --> AUTH --> CACHE --> Modes
    MCP --> OPS
    Modes --> SEARCH
    INGEST --> SEARCH
    Modes --> ROUTER
    ROUTER --> OLLAMA & GEMINI & GROQ & CLAUDE & BEDROCK
    OPS & MULTI & PACKS & ZD --> TOOLS
    TOOLS --> GH & SLACK & ZDC & DOM
    AUTH -.contextvars spans.-> TRACE
    TOOLS & Modes -.append-only SHA-256.-> AUDIT
    ROUTER -.usageMetadata.-> USAGE
    EVAL -.grades recall@5 & MRR.-> SEARCH & RAG
```

## Governed Multi-Agent & Tool-Execution Sequence

```mermaid
sequenceDiagram
    participant Caller as Operator / SDK / Zendesk
    participant API as FastAPI + Trace Middleware
    participant Triage as Triage Specialist (kb.search)
    participant Research as Evidence Researcher (kb.search)
    participant Comp as Compliance Reviewer (kb.search)
    participant Runner as ScopedToolRunner
    participant Audit as SHA-256 AuditLog

    Caller->>API: POST /agent/multi (title, body, approve, X-Actor)
    API->>Triage: Classify category & priority
    Triage-->>API: category, priority
    API->>Research: Decompose sub-questions & retrieve per sub-question
    Research-->>API: Cited draft [1][2] + explicit uncovered gaps
    API->>Comp: Verify [n] bounds, evidence floor & prohibited-claim rules
    alt Compliance vetoed OR no evidence
        Comp-->>API: blocked_by_compliance / no_evidence
        API->>Audit: Append signed agent_run (no tool executed)
        API-->>Caller: Status + compliance failure breakdown + X-Trace-Id
    else Compliance passed, approve=false
        API->>Audit: Append signed agent_run (awaiting_approval)
        API-->>Caller: Cited draft staged for human review + X-Trace-Id
    else Compliance passed AND approve=true
        API->>Runner: invoke(action_tool, approved=True)
        Runner->>Runner: Verify AgentToolPolicy allowlist + mutating flag
        Runner->>Audit: Append signed tool_call (dry_run or live)
        API->>Audit: Append signed agent_run (acted)
        API-->>Caller: Action receipt + handoffs + X-Trace-Id
    end
```

## Module Map

| Layer | Files | Responsibility |
|---|---|---|
| API & Auth | `app/main.py`, `app/security.py`, `app/ratelimit.py` | FastAPI endpoints, `X-API-Key` guard, per-IP rate limiting, `X-Trace-Id` propagation |
| Knowledge Core | `app/ingestion/`, `app/retrieval/`, `app/db.py`, `db/init.sql` | `.md`/`.txt`/`.html`/`.vtt`/`.srt`/`.json` loading, boundary chunking, lazy `sentence-transformers`, Postgres+`pgvector`, BM25+cosine RRF, cross-encoder rerank |
| Provider Gateway | `app/providers/`, `app/routing.py`, `app/usage.py`, `app/structured.py`, `app/summarize.py` | Unified `generate()` across Ollama, Gemini, Groq, Claude, Bedrock, and Fake; circuit breaker + rate-limit cooldown + token cap; schema-validated JSON; map-reduce summarization |
| Governed Agents | `app/rag.py`, `app/agent/agent.py`, `app/agent/graph_agent.py`, `app/agent/research.py`, `app/agent/multi.py` | Citation-first RAG with refusal floor, hand-rolled & LangGraph support-ops twins, multi-subquestion research, 4-role compliance-gated multi-agent workflow |
| Domain Packs | `app/packs/`, `data/packs/{hospital,banking,music,media}/` | Industry corpora, refusal thresholds, system prompts, categories, and isolated dry-run tools on the shared core |
| Tool Governance & Audit | `app/tools.py`, `app/audit.py`, `app/tracing.py` | Code-enforced per-agent allowlists + mutation approval checks, SHA-256 hash-chained JSONL audit log, nested `contextvars` spans + opt-in Langfuse |
| Connectors, Voice & SDK | `app/connectors/`, `mcp_server/`, `app/voice.py`, `gilia_sdk/` | GitHub, Slack, and Zendesk v2 connectors (sticky dry-run), token-authenticated FastMCP server, `$0` Whisper/WAV voice pipeline, typed `httpx` Python SDK |
| Evaluation & CI | `evals/`, `.github/workflows/ci.yml` | 40-question golden set, `recall@5 >= 0.90` and `MRR >= 0.70` CI gate, opposing-engine LLM judge, DeepEval runner, persistent run store + HTML review dashboard |
