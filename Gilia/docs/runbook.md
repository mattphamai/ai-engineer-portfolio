# Gilia Operations & Demo Runbook

Step-by-step operational guide for starting, verifying, operating, and troubleshooting Gilia locally or in Docker at `$0`.

---

## 1. Port Map (Coexisting Cleanly on Host Machines)

Stock `docker-compose.yml` exposes `:8000` (API) and `:5432` (Postgres + `pgvector`). When `docker-compose.override.yml` is present (so Gilia never collides with another service on `:8000` / `:5432`):
- **Gilia API:** `http://localhost:8001` (OpenAPI docs at `http://localhost:8001/docs`)
- **Gilia Postgres + pgvector:** `localhost:5433` (`postgresql+psycopg://gilia:gilia@localhost:5433/gilia`)
- Inside the Compose network, `app` talks to `db:5432` unchanged.

Set `API=http://localhost:8001` (or `http://localhost:8000` without the override file) for all commands below.

---

## 2. One-Command Docker Bring-Up & Both Provider Paths

### Path A — Local-First Mode (Ollama Primary, Zero Cloud Calls)
1. Ensure Ollama is running on the host and pull a local model:
   ```bash
   ollama pull gpt-oss:120b
   ```
2. Start Gilia:
   ```bash
   docker compose up -d --build
   ```
3. Ingest the approved corpus and verify `"provider": "ollama"`:
   ```bash
   curl -s -X POST http://localhost:8001/ingest \
     -H 'Content-Type: application/json' \
     -d '{"directory": "data/sample_kb"}'

   curl -s -X POST http://localhost:8001/ask \
     -H 'Content-Type: application/json' \
     -d '{"question": "How long are password reset links valid?"}'
   ```

### Path B — No-Local-Model Mode (Automatic Hosted Free-Tier Fallback)
Gilia runs and demos cleanly on a laptop or cloud VM **with no local LLM installed at all**. When Ollama is unreachable or has no model loaded, `app/routing.py` automatically falls through `LLM_FALLBACKS` (`gemini,groq`) at `$0`:
1. Put a free AI Studio or Groq key (no credit card required) in `.env`:
   ```bash
   GEMINI_API_KEY=your_free_key
   GEMINI_MODEL=gemini-3.1-flash-lite
   ```
2. Start or recreate the app with Ollama absent or pointed at an unused port:
   ```bash
   OLLAMA_HOST=http://127.0.0.1:9 GEMINI_MODEL=gemini-3.1-flash-lite docker compose up -d --build
   ```
3. Ask a question and inspect the trace — `/ask` returns `"provider": "gemini"` with `[n]` citations, and `/traces/{X-Trace-Id}` shows `provider.ollama` (`status: "error"`) followed by `provider.gemini` (`status: "ok"`).

---

## 3. Exercising Every Governed Capability

```bash
export API=http://localhost:8001

# 1. Health, live router state, and per-provider token accounting
curl -s $API/health
curl -s $API/routing
curl -s $API/usage

# 2. Domain packs (support, hospital, banking, music, media)
curl -s $API/packs
curl -s -X POST $API/packs/banking/ask -H 'Content-Type: application/json' \
  -d '{"question": "What is my Regulation E liability if my debit card is stolen?"}'
curl -s -X POST $API/packs/media/ask -H 'Content-Type: application/json' \
  -d '{"question": "Until what date are Episode 104 press screeners under embargo?"}'

# 3. Research agent (multi-subquestion decomposition + explicit gap reporting)
curl -s -X POST $API/agent/research -H 'Content-Type: application/json' \
  -d '{"question": "How do I reset my password? How many days for a monthly refund?"}'

# 4. Multi-agent separation of duties (triage -> research -> compliance -> gate -> act)
curl -s -X POST $API/agent/multi -H 'Content-Type: application/json' \
  -d '{"title": "Refund monthly plan", "body": "Bought 3 days ago.", "approve": false, "actor": "ops-1"}'

# 5. Voice mode (spoken-citation formatting + 16 kHz RIFF/WAV synthesis)
curl -s -X POST $API/voice/ask -H 'Content-Type: application/json' \
  -d '{"transcript": "How do refunds work?", "synthesize_audio": true}'

# 6. Zendesk v2 webhook adapter (stages private internal note unless approved + public_reply)
curl -s -X POST $API/adapters/zendesk/webhook -H 'Content-Type: application/json' \
  -d '{"ticket": {"id": 4821, "subject": "Charged twice on invoice", "description": "Two charges today."}, "approve": false}'

# 7. Inspect end-to-end span traces & verify SHA-256 governance audit ledger
curl -s "$API/traces?limit=5"
curl -s "$API/audit?limit=10"
curl -s "$API/audit/verify"
```

---

## 4. Verification & CI Gates

```bash
# Offline test suite (164 passed, 5 skipped — zero keys, zero network, < 4s)
./.venv/bin/python -m pytest -q

# Full test suite including live Postgres + pgvector integration tests (169 passed)
GILIA_TEST_DATABASE_URL="postgresql+psycopg://gilia:gilia@localhost:5433/gilia" \
  ./.venv/bin/python -m pytest -q

# Offline 40-question eval regression gate (must keep recall@5 >= 0.90, MRR >= 0.70)
./.venv/bin/python -m evals.run --save
```

---

## 5. Operational Troubleshooting

- **Provider stuck in cooldown (`GET /routing` shows `cooldown_seconds_remaining > 0`):**
  The circuit breaker tripped after a `429` or two consecutive `5xx`/connection errors so Gilia stops hammering an unhealthy API and routes immediately to the next fallback. Cooldown expires automatically (`ROUTER_COOLDOWN_SECONDS`, default `30s`), or restart the container to clear in-memory health state.
- **`Token budget reached` (`503`):**
  `ROUTER_TOKEN_BUDGET` cap was hit for the running process. Inspect `GET /usage`, raise `ROUTER_TOKEN_BUDGET` (or set `0` for unlimited), and restart.
- **`GET /audit/verify` reports `"valid": false`:**
  A line in `data/audit/audit.jsonl` (or `GILIA_AUDIT_LOG`) was edited, deleted, or truncated at `broken_at_seq`. Quarantine the file for incident review before rotating to a fresh ledger path.
- **`pgvector` dimension mismatch in custom tests:**
  `FakeEmbedder()` defaults to `dim=1024` for higher offline hashing resolution in `InMemoryStore`, while `PostgresStore` uses `vector(384)` to match `all-MiniLM-L6-v2`. Always pass `FakeEmbedder(dim=384)` when testing `FakeEmbedder` directly against `PostgresStore` (see `tests/test_pgvector_integration.py`).
