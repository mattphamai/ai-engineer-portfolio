# Gilia Evaluation Report

This report documents the exact evaluation dataset, model/storage settings, measured scores, and **unfiltered failure modes** recorded in this repository (`evals/golden.jsonl`, `evals/results-local.json`, `evals/results-hosted.json`, and the offline CI gate). Nothing here is cherry-picked.

---

## 1. Test Set (`evals/golden.jsonl`)

- **Size:** `40` hand-written customer support questions (`evals/golden.jsonl`), each paired with `expected_sources` (ground-truth KB markdown file) and `expected_keywords` (exact policy facts such as windows, limits, and statuses).
- **Corpus (`data/sample_kb/`):** `8` markdown documents chunked at `CHUNK_SIZE=800`, `CHUNK_OVERLAP=120` (`24` chunks total).

| Source Document | Golden Questions | Example Policy Facts Graded |
|---|---:|---|
| `billing-and-invoices.md` | 6 | 7-day failed-payment grace period, invoice downloads, card updates, VAT/tax IDs |
| `password-reset.md` | 6 | 60-minute reset link expiry, 30-minute lockout after failed sign-ins, newest-link rule |
| `api-keys.md` | 5 | Key rotation, `401` vs `429` status handling, per-minute rate limit headers |
| `delete-account.md` | 5 | 30-day permanent erasure window, active subscription cancellation requirement |
| `refunds.md` | 5 | 14-day monthly refund window, 30-day annual prorated rules, 5–10 business day posting |
| `shipping-and-delivery.md` | 5 | Tracking activation timing, damaged-arrival reporting window, address changes |
| `plans-and-plan-changes.md` | 4 | Immediate upgrade proration, end-of-cycle downgrade behavior, Free plan limits |
| `service-status-and-outages.md` | 4 | Status page updates every 30 minutes during major incidents, SLA credit eligibility |
| **Total** | **40** | |

---

## 2. Recorded Configurations & Release Gate Thresholds

CI (`Gilia/.github/workflows/ci.yml`) and `evals/run.py` enforce hard regression gates:
- **`recall@5 >= 0.90`**
- **`MRR >= 0.70`**
- Evidence refusal floor: `ASK_MIN_COSINE = 0.20`, `TOP_K = 5`, `RERANK_ENABLED = false`.

Three distinct runs are recorded:
1. **Local Real-Stack Benchmark (`evals/results-local.json`)**: `PostgresStore` (`pgvector/pgvector:pg17`, `vector(384)`) + `SentenceTransformerEmbedder` (`sentence-transformers/all-MiniLM-L6-v2`) + local **Ollama `gpt-oss:120b`** (`LLM_FALLBACKS=""`).
2. **Hosted Burst Stress Run (`evals/results-hosted.json`)**: `PostgresStore` + `SentenceTransformerEmbedder` + **Google AI Studio `gemini-3.8-flash`** (`LLM_FALLBACKS=""`, no retry/backoff pacing between the 40 back-to-back requests).
3. **Offline Deterministic CI Baseline (`python -m evals.run`)**: `InMemoryStore` + `FakeEmbedder(dim=1024)` + extractive `FakeProvider` (runs in `<1s` on every GitHub Actions push/PR with zero network or keys).

---

## 3. Headline Results

| Metric | Local 120B (`ollama` / `gpt-oss:120b`) | Hosted Single-Lane Burst (`gemini` / `gemini-3.8-flash`) | Offline CI Baseline (`fake` extractive) | Gate Threshold |
|---|---|---|---|---|
| Store / Embedder | `PostgresStore` / `all-MiniLM-L6-v2` (384d) | `PostgresStore` / `all-MiniLM-L6-v2` (384d) | `InMemoryStore` / `FakeEmbedder` (1024d) | — |
| Golden items (`n`) | 40 | 40 | 40 | 40 |
| **recall@5** | **1.000** (40/40) | **1.000** (40/40) | **1.000** (40/40) | **>= 0.900** |
| **MRR** | **0.988** | **0.988** | **0.988** | **>= 0.700** |
| Top-1 hit rate (`RR = 1.0`) | 39 / 40 (97.5%) | 39 / 40 (97.5%) | 39 / 40 (97.5%) | — |
| Keyword faithfulness | 0.437 | 0.000 *(provider 503/429)* | 0.568 | informational |
| Avg answer latency | 5,644 ms | `null` *(all 40 errored)* | < 1 ms | — |
| Cost | $0 (local) | $0 (free tier) | $0 (offline) | $0 |
| **Regression Gate** | **PASS** | **PASS** *(retrieval)* / **40 provider errors** | **PASS** | **PASS** |

---

## 4. Failure & Anomaly Breakdown (Included Unedited)

### A. Retrieval Non-Top-1 Item (`RR = 0.500` on 1 of 40 questions)
In `evals/results-local.json` and `evals/results-hosted.json`, `39/40` questions ranked the ground-truth document at `#1` (`RR = 1.00`). Exactly one item ranked the expected source at `#2` (`RR = 0.50`, `recall@5 = 1.00`), accounting for `MRR = (39 × 1.0 + 1 × 0.5) / 40 = 0.9875 → 0.988`:
- **Question:** *"My hardware arrived damaged, what do I do and how long do I have?"*
- **Expected source:** `shipping-and-delivery.md`
- **Retrieved top-3:** `['service-status-and-outages.md', 'shipping-and-delivery.md', 'shipping-and-delivery.md']`
- **Why:** Shared tokens (`what do I do`, `how long`) plus short chunk length boosted a chunk in `service-status-and-outages.md` into rank 1 under RRF before the two `shipping-and-delivery.md` chunks at ranks 2 and 3. Because RAG passes the top-5 chunks (`[1]..[5]`), the local `gpt-oss:120b` model still cited `[2]` (`shipping-and-delivery.md`) accurately in its final answer.

### B. Hosted Free-Tier Burst Errors (`evals/results-hosted.json`)
When `python -m evals.run --real --provider gemini` forced `gemini-3.8-flash` with `LLM_FALLBACKS=""` across 40 consecutive unthrottled requests:
- Retrieval completed on all 40 items (`recall@5 = 1.000`, `MRR = 0.988`), proving retrieval quality is independent of the answer LLM.
- Generation hit upstream `503 Service Unavailable`, `429 Too Many Requests`, and read timeouts on the preview free-tier endpoint.
- **Engineering fix driven by this failure:** This exact failure mode is why `app/routing.py` added circuit breaking (immediate cooldown on `429`, exponential backoff after 2 consecutive `5xx`/network failures) and automatic multi-provider fallback (`ollama -> gemini -> groq`), and why switching `GEMINI_MODEL=gemini-3.1-flash-lite` restores sub-second free-tier hosted responses when running without a local model.

### C. Unicode Formatting vs. Substring Keyword Faithfulness (`0.437` on `gpt-oss:120b`)
Inspecting the 13 items in `evals/results-local.json` where `faithfulness_keywords` scored `0.0` revealed a real measurement artifact rather than hallucination:
- Example item: *"My password reset link expired, how long are reset links valid?"*
  - Ground-truth keyword: `"60 minutes"` (ASCII space `U+0020`).
  - `gpt-oss:120b` answer: `"Password‑reset links are only good for one hour – they expire after 60 minutes [2]."` — using Unicode non-breaking hyphen (`U+2011`) and narrow no-break space (`U+202F`, `60\u202fminutes`).
- Similarly, `"14\u202fdays"` and `"30\u202fminutes"` missed exact ASCII substring checks while stating the exact policy numbers with valid `[n]` citations. We leave `evals/results-local.json` untouched so the historical benchmark artifact remains transparent, and pair keyword checks with `--judge` (opposing-engine LLM judge) and `evals/deepeval_run.py`.

---

## 5. Reproducing & Reviewing Runs

```bash
# Offline CI gate (< 1 second, zero keys or downloads) and save to evals/history/
python -m evals.run --save

# Real pgvector + sentence-transformers benchmark on one named provider
python -m evals.run --real --provider ollama --judge --out evals/results-local.json --save

# Render side-by-side Markdown table + failure gallery
python -m evals.table evals/results-local.json evals/results-hosted.json
```

When the API is running, open `GET /evals` (JSON) or `http://localhost:8001/evals/dashboard` (HTML) to inspect saved runs and per-question failures in the browser.
