# Gilia — Governed Agent Platform for High-Stakes Operations

Gilia is a **$0 governed AI agent platform** for workflows where hallucinating policies or firing unscoped tools is unacceptable: **every agent answers strictly from approved documents with `[n]` citations, refuses when evidence falls below threshold, executes only per-agent scoped tools behind explicit human approval, leaves an end-to-end runtime trace plus a SHA-256 hash-chained audit trail, and ships through automated evaluation regression gates.**

Built as one platform core powering five domain packs (**SaaS Support Ops**, **Hospital Operations**, **Retail Banking & Reg E Disputes**, **Music Rights & Sync**, and **Media & Broadcast Production**) with zero paid services or credit cards required.

---

## Architecture at a Glance

```
  React UI · Python SDK · Voice (Whisper/WAV) · Zendesk v2 Webhook · Auth'd MCP
                                        │
                                        ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ FastAPI Governance Boundary: X-API-Key · Rate Limit · X-Trace-Id · Caches │
  └─────────────────────────────────────┬─────────────────────────────────────┘
                                        │
        ┌───────────────────┬───────────┴───────────┬───────────────────┐
        ▼                   ▼                       ▼                   ▼
  Citation RAG      Support-Ops Agent       Research Agent       Multi-Agent Mode
  (app/rag.py)     Loop + LangGraph Twin   Sub-Query + Gaps    Triage→Research→
                    (app/agent/)          (kb.search only)    Compliance→Execute
        │                   │                       │                   │
        └───────────────────┴───────────┬───────────┴───────────────────┘
                                        ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ Platform Core + 5 Domain Packs (Support · Hospital · Banking · Music · Media) │
  │  • Multi-format ingest (.md .txt .html .vtt .srt .json) + pgvector + BM25 │
  │  • Circuit-breaking Model Router + Token Budget:                          │
  │      Ollama (local) ──► Gemini (free) ──► Groq (free) ──► Claude/Bedrock  │
  │  • ScopedToolRunner (allowlist + mutation approval check in Python code)  │
  │  • End-to-End Span Store (/traces) + SHA-256 Audit Ledger (/audit/verify) │
  │  • 40-Item Golden Eval Harness + CI Gate (recall@5 >= 0.90, MRR >= 0.70)  │
  └───────────────────────────────────────────────────────────────────────────┘
```

Full Mermaid system & sequence diagrams: [docs/architecture.md](docs/architecture.md).

---

## Capabilities in Plain Words (What Each One Does & Why It Exists)

Detailed reference with honest scope boundaries: [docs/capabilities.md](docs/capabilities.md).

- **Hybrid Knowledge Core & Timecoded Ingestion (`app/ingestion/`, `app/retrieval/`):** Chunks `.md`, `.txt`, `.html`, timecoded `.vtt`/`.srt` captions, and `.json` production cue sheets; embeds with lazy-loaded `sentence-transformers` (`all-MiniLM-L6-v2`) into Postgres + `pgvector`; fuses cosine similarity with BM25 via Reciprocal Rank Fusion (plus optional cross-encoder reranking) so both paraphrases and exact codes (`429`, `ARC-882`, `$50`) rank accurately.
- **Citation-First RAG & Evidence Refusal (`app/rag.py`):** Generates answers exclusively from retrieved chunks with `[1]`, `[2]` citations and refuses when best cosine similarity falls below `ASK_MIN_COSINE`. Saying *"I don't know"* beats inventing a hospital discharge rule or refund window.
- **Circuit-Breaking Model Router & Usage Ledger (`app/routing.py`, `app/usage.py`):** Walks a configurable provider chain (`Ollama`, `Gemini`, `Groq`, `Claude`, `AWS Bedrock`, plus offline `Fake`), cooling down `429` or failing lanes automatically and enforcing optional `ROUTER_TOKEN_BUDGET` caps while tracking exact reported tokens at `GET /usage` and `GET /routing`.
- **Structured Outputs & Map-Reduce Summarization (`app/structured.py`, `app/summarize.py`):** Validates LLM JSON against Pydantic schemas with error-feedback retry (`AGENT_CLASSIFIER=llm`, research planning) and condenses long policy docs or multi-message threads via map-reduce (`POST /summarize`).
- **Support-Ops Agent — Loop & LangGraph Twins (`app/agent/`):** Runs `classify -> retrieve -> draft -> human approval gate -> act` in both a hand-rolled loop and a parity-tested LangGraph `StateGraph` (`AGENT_ENGINE=loop|graph`). Without `approve=true`, no external tool can run; connectors stay **dry-run by default**.
- **End-to-End Tracing (`app/tracing.py`, `GET /traces`):** Propagates `X-Trace-Id` and nested `contextvars` spans across retrieval, reranking, router fallbacks, and agent stages into a built-in `$0` ring buffer (`GET /traces/{trace_id}`), plus opt-in Langfuse export when keys are set.
- **Tamper-Evident Agent Audit Log (`app/audit.py`, `GET /audit`, `GET /audit/verify`):** Appends every agent decision, actor identity (`X-Actor`), evidence source list, approval verdict, and tool call/denial to a disk JSONL ledger chained with SHA-256 (`prev_hash -> entry_hash`) so post-hoc edits or deletions fail `GET /audit/verify`.
- **Code-Enforced Tool Scoping (`app/tools.py`, `GET /tools`):** Wraps tools in `ScopedToolRunner` paired with per-agent `AgentToolPolicy` allowlists. Out-of-scope calls and unapproved mutating calls raise `ToolPermissionError` (`403`) in Python code before touching any connector and log `tool_denied` to the audit trail.
- **Authenticated MCP Server (`mcp_server/`):** Exposes `search_kb`, `get_ticket_draft`, `list_slack_channels`, and `post_support_update` over FastMCP (stdio and ASGI SSE) guarded by constant-time `hmac.compare_digest` secrets and per-client `read`/`write` scopes (`GILIA_MCP_API_KEY`, `GILIA_MCP_TOKENS`).
- **Five Governed Domain Packs (`app/packs/`, `GET /packs`):** Runs **Support**, **Hospital** (intake, discharge, HIPAA ROI, PPE), **Banking** (Reg E disputes, Fedwire cutoffs/callbacks, card freeze, overdraft grace), **Music** (sync licensing, split sheets/royalties, 24-bit/48 kHz stems, sample/AI voice rules), and **Media** (EBU R128/ATSC loudness, archival rights, `.vtt` keynote captions, `.json` cue sheets) on the exact same platform core with cross-pack tool isolation.
- **Research Agent Mode (`app/agent/research.py`, `POST /agent/research`):** Splits multi-part questions into standalone sub-questions under a read-only `kb.search` scope, retrieves per sub-question across documents, cites covered findings, and explicitly lists uncovered sub-questions (`gaps`) instead of guessing.
- **Multi-Agent Mode (`app/agent/multi.py`, `POST /agent/multi`):** Enforces separation of duties across four scoped specialists (`triage_specialist`, `evidence_researcher`, `compliance_reviewer`, `action_executor`). `compliance_reviewer` verifies citation bounds and policy rules and can veto execution (`blocked_by_compliance`) even when `approve=true`.
- **Voice Mode (`app/voice.py`, `POST /voice/ask`):** `$0` audio/transcript interface pairing Groq's free-tier Whisper STT (plus offline RIFF/WAV inspection) with governed RAG, natural spoken citation attribution (`"According to refunds: ..."`), and zero-dependency 16 kHz PCM WAV synthesis.
- **Python SDK (`gilia_sdk/`) & Zendesk v2 Adapter (`app/connectors/zendesk.py`):** Typed zero-extra-dependency `GiliaClient` over `httpx`, plus `POST /adapters/zendesk/webhook` (HMAC signature verification, private internal notes by default, customer-public replies only when approved + backed by KB evidence).
- **Eval Harness, Storage & Dashboard (`evals/`):** 40-question golden dataset gating CI at `recall@5 >= 0.90` and `MRR >= 0.70`, persistent run history (`--save`), and an HTML review page (`GET /evals/dashboard`).

---

## Two First-Class Execution Paths (Both `$0`, Both Proven)

Gilia is **local-first** when you have a local model, and **zero-local-setup** when you don't. Provider selection is purely environment configuration (`LLM_PROVIDER` + `LLM_FALLBACKS`).

*(Note: stock `docker-compose.yml` maps `:8000`/`:5432`; with `docker-compose.override.yml` present alongside sibling local apps, Gilia maps to **`http://localhost:8001`** and Postgres to **`:5433`**.)*

### Path 1 — Local-First Lane (Ollama on Host, Zero Data Leaves Machine)

```bash
ollama pull gpt-oss:120b          # or any local Ollama model via OLLAMA_MODEL
docker compose up -d --build

curl -s -X POST http://localhost:8001/ingest \
  -H 'Content-Type: application/json' -d '{"directory": "data/sample_kb"}'

curl -s -X POST http://localhost:8001/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How do I reset my password?"}'
# -> {"provider": "ollama", "refused": false, "citations": [{"source": "password-reset.md", ...}]}
```

### Path 2 — No Local Model at All (Automatic Free Hosted Fallback)

No GPU or local Ollama install? Leave `LLM_PROVIDER=ollama` with `LLM_FALLBACKS=gemini,groq` (or set `LLM_PROVIDER=gemini`) and paste a free key from [Google AI Studio](https://aistudio.google.com/apikey) or [Groq Console](https://console.groq.com/keys) (both `$0`, no credit card):

```bash
cp .env.example .env              # set GEMINI_API_KEY=... (and GEMINI_MODEL=gemini-3.1-flash-lite)
OLLAMA_HOST=http://127.0.0.1:9 docker compose up -d --build

curl -s -X POST http://localhost:8001/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How many days do I have to request a monthly refund?"}'
# -> {"provider": "gemini", "refused": false, "citations": [{"source": "refunds.md", ...}]}
```

Inspecting `GET /traces/{X-Trace-Id}` on that call shows `provider.ollama` failing cleanly and `provider.gemini` answering within milliseconds — without changing a line of code. Full operational commands: [docs/runbook.md](docs/runbook.md).

*(Claude (`app/providers/anthropic.py`) has no free live API tier, so per project rules it is implemented against the real Messages REST contract and verified offline against mocked HTTP in `tests/test_anthropic.py`.)*

---

## Python SDK Quick Example

```python
from gilia_sdk import GiliaClient

with GiliaClient("http://localhost:8001", actor="ops-cli") as gilia:
    ans = gilia.ask("What is my Regulation E debit dispute liability?", pack="banking")
    print(ans.answer, [c.source for c in ans.citations], ans.trace_id)

    ticket = gilia.submit_ticket(
        "Unauthorized $420 debit charge",
        "Card still in possession, noticed on statement today.",
        pack="banking",
        approve=False,  # stages cited draft; never executes mutating tool without True
    )
    assert ticket.status == "awaiting_approval"
    assert gilia.verify_audit()["valid"] is True
```

---

## API Surface

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Liveness, chunk count, active provider, cache & tracing state |
| `/usage` / `/routing` | `GET` | Per-provider token counts, router chain, circuit-breaker cooldowns, token cap |
| `/traces` / `/traces/{id}` | `GET` | Recent end-to-end span traces and full nested span waterfall |
| `/audit` / `/audit/verify` | `GET` | Durable governance ledger entries and SHA-256 hash-chain verification |
| `/tools` | `GET` | Registered platform tools (`mutating` flags) and active per-agent allowlists |
| `/packs` | `GET` | Domain packs (`support`, `hospital`, `banking`, `music`, `media`) & tool scopes |
| `/ingest` | `POST` | Ingest a directory or inline documents (invalidates caches automatically) |
| `/search` | `GET` | Hybrid pgvector + BM25 search with RRF and `X-Cache` headers |
| `/ask` | `POST` | Citation-first RAG answer or evidence-threshold refusal |
| `/summarize` | `POST` | Single-pass or map-reduce summarization of text, ticket threads, or KB sources |
| `/agent/classify` | `POST` | Rules baseline or schema-validated structured LLM ticket classification |
| `/agent/tickets` | `POST` | Support-ops agent (`loop` or `graph`); mutating tools gated by `approve=true` |
| `/agent/research` | `POST` | Multi-subquestion read-only decomposition, synthesis, and explicit gap list |
| `/agent/multi` | `POST` | 4-specialist separation-of-duties workflow with independent compliance veto |
| `/packs/{pack}/ask` | `POST` | Domain-isolated RAG over `hospital`, `banking`, `music`, `media`, or `support` |
| `/packs/{pack}/tickets` | `POST` | Domain-isolated governed ticket workflow with cross-pack tool scoping |
| `/voice/ask` | `POST` | Whisper/offline WAV STT -> governed RAG -> spoken citations + 16 kHz WAV TTS |
| `/adapters/zendesk/webhook` | `POST` | Zendesk v2 webhook intake (HMAC check, private internal notes by default) |
| `/evals` / `/evals/dashboard` | `GET` | Stored evaluation runs (JSON) and HTML review + failure dashboard |

---

## Published Evaluation Summary

Full methodology, model/settings table, and unfiltered failure analysis: [docs/eval-report.md](docs/eval-report.md).

| Run | Store & Embedder | Answer Engine | `recall@5` | `MRR` | Keyword Faithfulness | Avg Latency | Gate (`>=0.90` / `>=0.70`) |
|---|---|---|---:|---:|---:|---:|---|
| Local 120B (`evals/results-local.json`) | `PostgresStore` + `all-MiniLM-L6-v2` (384d) | `ollama` (`gpt-oss:120b`) | **1.000** | **0.988** | 0.437* | 5,644 ms | **PASS** |
| Hosted Burst (`evals/results-hosted.json`) | `PostgresStore` + `all-MiniLM-L6-v2` (384d) | `gemini` (`gemini-3.8-flash`, no fallback) | **1.000** | **0.988** | 0.000† | — | **PASS** *(retrieval)* |
| Offline CI (`python -m evals.run`) | `InMemoryStore` + `FakeEmbedder` (1024d) | `fake` (extractive MMR) | **1.000** | **0.988** | 0.568 | < 1 ms | **PASS** |

*\* `gpt-oss:120b` formatted durations with Unicode narrow no-break spaces (`60\u202fminutes`, `14\u202fdays`), missing exact ASCII substring checks while stating accurate cited numbers — documented in [docs/eval-report.md](docs/eval-report.md).*  
*† Unthrottled 40-call burst against `gemini-3.8-flash` hit preview `503`/`429` errors, which directly drove the circuit-breaking multi-provider router in `app/routing.py`.*

---

## Tests & Additional Documentation

```bash
# Offline suite (no API keys, no model downloads, no database required)
./.venv/bin/python -m pytest -q    # 164 passed, 5 skipped

# Full suite including live Postgres + pgvector integration tests
GILIA_TEST_DATABASE_URL="postgresql+psycopg://gilia:gilia@localhost:5433/gilia" \
  ./.venv/bin/python -m pytest -q  # 169 passed
```

- [docs/capabilities.md](docs/capabilities.md) — Plain-words guide to every capability and its boundaries
- [docs/architecture.md](docs/architecture.md) — System & sequence Mermaid diagrams + module map
- [docs/eval-report.md](docs/eval-report.md) — 40-question dataset, recorded metrics, and failure breakdown
- [docs/runbook.md](docs/runbook.md) — Operations, both provider lanes, SDK/CLI recipes, and troubleshooting
- [docs/deploy-aws.md](docs/deploy-aws.md) — Free-tier EC2 + IAM-role AWS Bedrock deployment & teardown
- `frontend/` — TypeScript + React console (`cd frontend && npm install && npm run dev`)
- `k8s/` — Namespaced Kubernetes manifests (`kubectl apply -k k8s`)

---

## Honest Limitations

- Hybrid ranking fuses vector + BM25 over chunks loaded from the store in Python, which is fast and exact at knowledge-base scale (tens to low thousands of chunks); `db/init.sql` documents moving the cosine leg to a `pgvector` HNSW index for large corpora.
- Rate limiting, response caching, usage counters, router cooldowns, and the built-in trace ring buffer are per-process in-memory structures; horizontally scaled deployments move those to Redis and external Langfuse while anchoring the JSONL audit chain head in write-once storage.
- Domain pack policies (`hospital`, `banking`, `music`, `media`) are realistic reference SOPs for demonstrating governed retrieval and scoped tool execution, not legal, clinical, or financial compliance advice.
