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

---

## Tool Scoping (`app/tools.py`, `GET /tools`)

**What it does:** Every tool in Gilia (`kb.search`, `github.create_issue`, `github.post_comment`, `slack.list_channels`, `slack.post_message`, and domain-pack tools) is registered in a central `ToolRegistry` with a `mutating` flag, and every agent runs behind a `ScopedToolRunner` paired with an explicit `AgentToolPolicy` allowlist. Before a tool handler executes, `ScopedToolRunner.invoke()` enforces two checks in Python code: (1) is this tool in this specific agent's `allowed_tools` set, and (2) if the tool mutates external state (`mutating=True`), was explicit human approval (`approved=True`) passed? Failing either check raises `ToolPermissionError` (`403` over HTTP), prevents the connector from running, and appends a `tool_denied` event to the audit log. Read-only agents (`research`, `triage_readonly`, `compliance_reviewer`) only receive `kb.search`; `support_ops` can also be narrowed at runtime via `AGENT_ALLOWED_TOOLS`.

**Why it is there:** Prompt instructions like "do not call write tools" are suggestions, not security boundaries. Enforcing per-agent tool allowlists and approval checks inside the tool runner guarantees a read-only research or triage agent physically cannot file tickets or post to Slack even under prompt injection or buggy orchestration code.

**Honest scope:** Tool scoping governs calls routed through Gilia's `ScopedToolRunner` in-process; it is an application-level capability guard, not OS-level sandboxing of arbitrary third-party Python code.

---

## MCP Authentication (`mcp_server/auth.py`, `mcp_server/server.py`)

**What it does:** Authenticates and scopes clients calling Gilia's Model Context Protocol (MCP) server across both stdio and HTTP/SSE transports. When `GILIA_MCP_API_KEY` (shared read+write secret) or `GILIA_MCP_TOKENS` (`client_id:secret:scope1+scope2`, such as `ide:tok_ro:read,ops:tok_rw:read+write`) is set, every MCP tool invocation verifies the caller's secret using constant-time `hmac.compare_digest` and checks whether the caller's scopes allow that tool (`read` covers `search_kb`, `get_ticket_draft`, and `list_slack_channels`; `write` is required for `post_support_update`). Over HTTP/SSE, `MCPAuthMiddleware` validates `Authorization: Bearer <token>` or `X-MCP-Token` headers at the ASGI boundary and rejects bad requests with `401`; over stdio, tokens come from `GILIA_MCP_CLIENT_TOKEN` or `auth_token`. Every rejected token, scope violation, and write-tool call is recorded in the audit log with the MCP client's identity.

**Why it is there:** MCP turns internal knowledge bases and Slack connectors into callable tools for IDEs and external agents. Without authentication and read/write scopes, any connected MCP client could post messages or impersonate an operator without attribution.

**Honest scope:** Tokens are static pre-shared secrets configured via environment variables (like `GILIA_API_KEY`), not a full OAuth 2.1 dynamic client registration server.

---

## Domain Packs: Hospital, Banking, and Music (`app/packs/`, `GET /packs`)

**What it does:** Runs three high-stakes domain verticals — **Hospital Operations** (`data/packs/hospital/`), **Retail Banking & Disputes** (`data/packs/banking/`), and **Music Catalog & Rights** (`data/packs/music/`) — alongside **Support Ops** on the exact same platform core (`GET /packs`, `POST /packs/{pack}/ask`, `POST /packs/{pack}/tickets`). Each pack supplies only its approved markdown policies, domain refusal threshold (`min_cosine`), system prompt, ticket categories, and dry-run handoff tool (`hospital.page_care_coordinator`, `banking.open_dispute_case`, `music.create_clearance_request`). Retrieval, `[n]` citations, evidence-based refusal, human approval gates, cross-domain tool isolation (`ScopedToolRunner` blocks the hospital agent from calling banking or music tools), end-to-end tracing, and SHA-256 audit logging all come from the shared platform without duplicating code.

**Why it is there:** A real governed agent platform proves its architecture when switching from SaaS support to hospital intake, Reg E banking disputes, or music sync licensing requires swapping a policy corpus and a tool policy — not rewriting the RAG pipeline, approval gate, or audit ledger.

**Honest scope:** The domain corpora are concise reference SOPs written for realistic portfolio demonstration (HIPAA release windows, Reg E liability tiers, 24-bit/48 kHz stem and split-sheet rules), not legal or medical advice, and pack action tools stay in dry-run mode by default.

---

## Research Agent Mode (`app/agent/research.py`, `POST /agent/research`)

**What it does:** Answers complex, multi-part questions by decomposing them into standalone sub-questions (`rules` splitter by default, or structured `llm` planner), running an independent hybrid search per sub-question through a strictly read-only `ScopedToolRunner` (`kb.search` only), pooling deduplicated evidence across distinct articles, synthesizing a cited brief (`[1]`, `[2]`), and explicitly listing any sub-questions that lacked sufficient evidence (`gaps`, `status="partial"` or `"refused"`). Works over both the default support KB and any domain pack (`"pack": "banking"` / `"hospital"` / `"music"`).

**Why it is there:** Single-shot RAG embeds a three-part question into one blended query vector, where one long document can crowd out the second topic and missing evidence on the third topic gets glossed over. Research mode retrieves per sub-question so every covered topic gets its own citation and every uncovered topic is called out transparently instead of guessed.

**Honest scope:** Research mode searches only the approved knowledge base loaded into Gilia — it never browses the open web, by design, so every citation stays traceable to a vetted internal document.

---

## Multi-Agent Mode (`app/agent/multi.py`, `POST /agent/multi`)

**What it does:** Coordinates four single-purpose specialists, each bound to its own least-privilege `ScopedToolRunner`: (1) `triage_specialist` (`kb.search` only) classifies intent and urgency; (2) `evidence_researcher` (`kb.search` only) decomposes the request and gathers cited evidence across documents; (3) `compliance_reviewer` (`kb.search` only) verifies that `[n]` citations exist, stay within retrieved source bounds, satisfy optional completeness rules (`strict_complete`), and contain no prohibited policy promises (such as waiving wire callback checks or prescribing medication); and (4) `action_executor` (scoped solely to the target domain's action tool) executes only when **both** `compliance_reviewer` passes **and** `approve=true`. Every handoff and veto is captured in `/traces` and `/audit`.

**Why it is there:** Letting one agent retrieve, draft, grade itself, and fire external tools concentrates every failure mode in one step. Separating read-only research and deterministic compliance verification from the write-capable executor means an uncited or out-of-policy draft is vetoed (`blocked_by_compliance`) even if someone clicks approve.

**Honest scope:** Specialists run sequentially in-process for deterministic governance and `$0` token overhead rather than spawning asynchronous peer chat loops that multiply latency and cost without adding safety.

---

## Voice Mode (`app/voice.py`, `POST /voice/ask`)

**What it does:** Exposes Gilia's governed RAG and domain-pack pipeline over spoken audio and transcripts (`POST /voice/ask`) at `$0`. Server-side speech-to-text supports Groq's free-tier Whisper endpoint (`whisper-large-v3-turbo` via plain `httpx` when `GROQ_API_KEY` is set) plus an offline RIFF/WAV inspector for deterministic local testing or browser Web Speech transcripts. Every spoken query still passes through the exact same hybrid search, `min_cosine` refusal gate, `[n]` citation extractor, tracing, and audit log; `format_for_speech()` then strips raw markdown and bracket numbers into natural verbal attribution (*"According to refunds: ..."*) while returning a playable 16-bit 16 kHz mono WAV audio clip (`audio_wav_base64`) alongside the structured citations.

**Why it is there:** Voice bots fail high-stakes governance when they bypass retrieval thresholds for lower latency or read out unattributed prose. Routing voice turns through the same evidence gate and converting `[n]` markers into spoken document names preserves citation accountability in audio interfaces.

**Honest scope:** The built-in zero-dependency WAV synthesizer generates a cadence-modulated tone waveform (`wave` stdlib) so audio framing, base64 streaming, and end-to-end tests work offline with zero downloads; natural neural speech in a browser UI pairs `spoken_answer` with native Web Speech `speechSynthesis` at `$0`.

---

## Media Pack & Timecoded Ingestion (`app/ingestion/loaders.py`, `data/packs/media/`)

**What it does:** Extends Gilia's document ingestion layer beyond plain prose to parse timecoded WebVTT (`.vtt`) and SubRip (`.srt`) caption files plus structured JSON production manifests / cue sheets (`.json`), preserving `(start-end)` broadcast timecodes directly inside indexed chunks without colliding with `[n]` citation markers. On top of that loader, the `media` domain pack (`GET /packs`, `POST /packs/media/ask`, `POST /packs/media/tickets`) governs broadcast QC standards (EBU R128 / ATSC A/85 loudness, PSE flash limits), archival footage territorial windows, keynote captions, and Episode 104's cue-sheet manifest behind the scoped dry-run tool `media.publish_clearance_memo`.

**Why it is there:** Media, post-production, and broadcast teams make high-stakes clearance decisions from timecoded transcripts and rights manifests rather than markdown wikis. Preserving exact timecode windows and clip IDs during ingestion lets answers cite *where in the timeline* an embargo, lower-third disclosure, or territorial clip restriction applies.

**Honest scope:** Ingestion indexes text sidecars (`.vtt`, `.srt`, `.json`, `.md`, `.html`) rather than running heavy video-frame decoding models, keeping ingestion instant and `$0` on CPU.

---

## Python SDK (`gilia_sdk/`)

**What it does:** Wraps Gilia's HTTP surface in a small, typed Python client (`GiliaClient`) built on `httpx` with zero additional dependencies. Callers get dataclass results (`AskResult`, `TicketResult`, `ResearchReply`, `MultiAgentReply`) carrying structured citations, refusal flags, and `trace_id` headers, automatic `X-API-Key` / `X-Actor` / `X-Trace-Id` header propagation, safe `approve=False` defaults on every ticket method, and typed exceptions (`GiliaAuthError`, `GiliaPermissionError`, `GiliaNotFoundError`, `GiliaAPIError`) across RAG, domain packs, research, multi-agent, voice, traces, and audit verification.

**Why it is there:** Internal services, notebooks, and orchestrators calling a governed platform shouldn't hand-assemble raw headers or forget to check `refused` and `X-Trace-Id` on every dict. A thin SDK gives callers autocomplete, safe defaults, and typed failure handling.

**Honest scope:** Synchronous `httpx.Client` wrapper focused on clarity and zero extra dependencies; high-concurrency async callers can pass custom `httpx` transports or call the REST endpoints directly.

---

## Zendesk-Shaped Adapter (`app/connectors/zendesk.py`, `POST /adapters/zendesk/webhook`)

**What it does:** Accepts standard Zendesk Support v2 ticket and webhook payloads (`{"ticket": {"id", "subject", "description", "priority", "tags", "requester"}}`), routes them through Gilia's governed support or domain-pack pipeline, and formats the response back as a Zendesk v2 ticket update (`status`, mapped `priority`, `gilia_*` tags, and `comment` with a cited source footer). Enforces three safety rules: (1) optional HMAC-SHA256 webhook signature verification (`ZENDESK_WEBHOOK_SECRET` over `timestamp + raw_body`); (2) **internal notes by default** (`comment.public = false`), allowing a customer-visible `public = true` reply only when `approve=true`, `public_reply=true`, and KB evidence cleared the refusal floor; and (3) **sticky dry-run** (`ZENDESK_DRY_RUN=true` unless subdomain, email, and API token are all set and dry-run is explicitly turned off).

**Why it is there:** Real enterprise support teams live inside ticketing desks like Zendesk rather than custom chat windows, and posting an unreviewed AI draft directly as a public customer reply is the #1 operational risk. Staging cited drafts as private internal notes first fits human-in-the-loop operations naturally.

**Honest scope:** Implements the Zendesk REST v2 ticket-comment update and webhook HMAC contract via `httpx` (proven offline against mocked HTTP and deterministic dry-run) rather than bundling a full Marketplace OAuth Zendesk sidebar app.
