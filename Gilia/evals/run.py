"""Eval harness runner — Layer 3.

    python -m evals.run                # offline: retrieval metrics for all
                                       # golden items + answer checks with
                                       # keyword faithfulness (fake provider)
    python -m evals.run --judge        # also run LLM-as-judge faithfulness
                                       # via whichever provider is configured
                                       # (Gemini/Groq free tiers, or Ollama)

    python -m evals.run --real --provider ollama --judge --out local.json
                                       # BENCHMARK mode: the REAL embedding
                                       # model + the REAL Postgres/pgvector
                                       # store, answers from one named engine,
                                       # per-answer latency recorded, results
                                       # written as JSON for the score table.
                                       # Run once per engine and compare.

The harness ingests the sample KB, runs every golden question through the
real search pipeline, and reports per-item and average recall@k, MRR, and
answer faithfulness. Wire the averages into CI as a regression gate: fail
the build if recall@5 or MRR drops below the thresholds in THRESHOLDS.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import rag  # noqa: E402
from app.config import Settings  # noqa: E402
from app.ingestion.pipeline import ingest_directory  # noqa: E402
from app.providers.base import ProviderError  # noqa: E402
from app.providers.factory import generate_with_fallback  # noqa: E402
from app.retrieval.embeddings import FakeEmbedder, get_embedder  # noqa: E402
from app.retrieval.search import HybridSearcher  # noqa: E402
from app.retrieval.store import InMemoryStore, PostgresStore  # noqa: E402
from evals.metrics import keyword_faithfulness, recall_at_k, reciprocal_rank  # noqa: E402
from evals.storage import EvalRunStore  # noqa: E402

THRESHOLDS = {"recall@5": 0.90, "mrr": 0.70}
TOP_K = 5

_JUDGE_PROMPT = """You are grading a support answer for faithfulness.
Answer ONLY "FAITHFUL" if every factual claim in the answer is supported by
the source excerpt, or "UNFAITHFUL" if it invents anything.

Source excerpt:
{source}

Answer:
{answer}"""


def load_golden(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Gilia eval harness")
    parser.add_argument("--judge", action="store_true",
                        help="Also run LLM-as-judge faithfulness (needs a "
                             "configured provider; skipped gracefully without)")
    parser.add_argument("--golden", default=str(Path(__file__).parent / "golden.jsonl"))
    parser.add_argument("--kb", default=str(PROJECT_ROOT / "data" / "sample_kb"))
    parser.add_argument("--real", action="store_true",
                        help="Benchmark mode: real embedding model + real "
                             "Postgres/pgvector store (needs the db running)")
    parser.add_argument("--provider", default="",
                        help="Force ONE answer engine for this run "
                             "(ollama | gemini | groq | fake), no fallbacks")
    parser.add_argument("--out", default="",
                        help="Write the run's results as JSON to this path")
    parser.add_argument("--save", action="store_true",
                        help="Also save the run into the eval store "
                             "(evals/history/, or GILIA_EVAL_DIR) so it "
                             "can be reviewed later via GET /evals")
    args = parser.parse_args()

    settings = Settings.from_env()
    # Answers in the offline harness come from the deterministic fake
    # provider unless keys are configured; force fake for reproducibility
    # when no real provider is available.
    eval_settings = Settings.from_env()
    if args.provider:
        eval_settings.llm_provider = args.provider.strip().lower()
        eval_settings.llm_fallbacks = ""
    elif not (eval_settings.gemini_api_key or eval_settings.groq_api_key):
        eval_settings.llm_provider = "fake"
        eval_settings.llm_fallbacks = ""

    # The judge is the OPPOSING engine when one is available, so no
    # engine grades its own answers: local answers are judged by the
    # hosted engine (when a key exists), hosted answers by the local one.
    judge_settings = Settings.from_env()
    if args.provider == "ollama" and judge_settings.gemini_api_key:
        judge_settings.llm_provider = "gemini"
    elif args.provider in ("gemini", "groq"):
        judge_settings.llm_provider = "ollama"
    judge_settings.llm_fallbacks = ""

    if args.real:
        embedder = get_embedder(settings)
        store = PostgresStore(settings.database_url)
        store.init_schema()
    else:
        store = InMemoryStore()
        embedder = FakeEmbedder()
    stats = ingest_directory(args.kb, store, embedder,
                             settings.chunk_size, settings.chunk_overlap)
    print(f"KB: {stats['documents']} documents, {stats['chunks']} chunks")
    print(f"Config: store={type(store).__name__} embedder={type(embedder).__name__} "
          f"answers={eval_settings.llm_provider} judge={judge_settings.llm_provider}\n")
    searcher = HybridSearcher(store=store, embedder=embedder)

    golden = load_golden(Path(args.golden))
    rows = []
    items_out = []
    latencies: list[int] = []
    totals = {"recall": 0.0, "rr": 0.0, "faith": 0.0, "judge": 0.0}
    judge_count = 0

    header = f"{'#':>2}  {'recall@5':>8}  {'RR':>5}  {'faith':>5}  {'judge':>5}  question"
    print(header)
    print("-" * len(header))
    for i, item in enumerate(golden, start=1):
        results = searcher.search(item["question"], top_k=TOP_K)
        retrieved_sources = [r.chunk.source for r in results]
        rec = recall_at_k(retrieved_sources, item["expected_sources"], TOP_K)
        rr = reciprocal_rank(retrieved_sources, item["expected_sources"])

        answer = None
        ask_error = ""
        try:
            answer = rag.ask(item["question"], searcher, eval_settings,
                             top_k=TOP_K)
        except ProviderError as exc:
            # Error text lands in result files and the README failure
            # gallery — scrub anything that looks like a credential
            # before it is written anywhere.
            ask_error = re.sub(r"(key=|api[-_]?key[=:]\s*)[^\s'&]+",
                               r"\1REDACTED", str(exc))[:200]
        faith = 0.0
        if answer is not None and not answer.refused:
            faith = keyword_faithfulness(
                answer.answer, item.get("expected_keywords", []))
            if answer.latency_ms is not None:
                latencies.append(answer.latency_ms)

        judge_score = None
        if args.judge and answer is not None and not answer.refused and results:
            try:
                verdict, *_ = generate_with_fallback(
                    judge_settings,
                    _JUDGE_PROMPT.format(source=results[0].chunk.text,
                                         answer=answer.answer),
                )
                judge_score = 1.0 if verdict.strip().upper().startswith("FAITHFUL") else 0.0
                totals["judge"] += judge_score
                judge_count += 1
            except Exception as exc:  # no provider configured — skip quietly
                print(f"    (judge skipped: {exc})")
                args.judge = False

        totals["recall"] += rec
        totals["rr"] += rr
        totals["faith"] += faith
        rows.append((rec, rr, faith))
        items_out.append({
            "question": item["question"],
            "expected_sources": item["expected_sources"],
            "retrieved_sources": retrieved_sources,
            "recall@5": rec,
            "rr": rr,
            "faithfulness_keywords": faith,
            "judge": judge_score,
            "refused": True if answer is None else answer.refused,
            "latency_ms": None if answer is None else answer.latency_ms,
            "answer": "" if answer is None else answer.answer,
            "error": ask_error,
        })
        judge_cell = "-" if judge_score is None else f"{judge_score:.0f}"
        print(f"{i:>2}  {rec:>8.2f}  {rr:>5.2f}  {faith:>5.2f}  {judge_cell:>5}  "
              f"{item['question'][:64]}")

    n = len(golden)
    avg_recall = totals["recall"] / n
    avg_rr = totals["rr"] / n
    avg_faith = totals["faith"] / n
    avg_latency = round(sum(latencies) / len(latencies)) if latencies else None
    print("-" * len(header))
    print(f"AVERAGES over {n} golden items:  recall@{TOP_K}={avg_recall:.3f}  "
          f"MRR={avg_rr:.3f}  faithfulness(keywords)={avg_faith:.3f}")
    if judge_count:
        print(f"LLM judge faithfulness: {totals['judge'] / judge_count:.3f} "
              f"over {judge_count} judged answers")
    if avg_latency is not None:
        print(f"Answer latency ({eval_settings.llm_provider}): "
              f"avg {avg_latency} ms over {len(latencies)} answers")

    ok = avg_recall >= THRESHOLDS["recall@5"] and avg_rr >= THRESHOLDS["mrr"]
    payload = {
        "provider": eval_settings.llm_provider,
        "judge_provider": judge_settings.llm_provider,
        "real_store": bool(args.real),
        "store": type(store).__name__,
        "embedder": type(embedder).__name__,
        "golden": Path(args.golden).name,
        "kb": Path(args.kb).name,
        "n": n,
        "recall@5": round(avg_recall, 3),
        "mrr": round(avg_rr, 3),
        "faithfulness_keywords": round(avg_faith, 3),
        "judge_faithfulness": (round(totals["judge"] / judge_count, 3)
                               if judge_count else None),
        "avg_latency_ms": avg_latency,
        "gate_pass": ok,
        "items": items_out,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2),
                                  encoding="utf-8")
        print(f"Results written to {args.out}")
    if args.save:
        run_id = EvalRunStore.from_env().save(payload)
        print(f"Run saved to the eval store as {run_id} "
              f"(review it at GET /evals or /evals/dashboard)")
    print(f"Regression gate (recall@5 >= {THRESHOLDS['recall@5']}, "
          f"MRR >= {THRESHOLDS['mrr']}): {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
