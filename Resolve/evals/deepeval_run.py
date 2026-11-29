"""DeepEval faithfulness grading — the named-framework pass (Piece 3).

    python -m evals.deepeval_run --real --provider ollama
    python -m evals.deepeval_run --real --provider gemini --limit 10

Runs the golden questions through the same pipeline as evals.run,
then grades each answer with DeepEval's FaithfulnessMetric: does every
claim in the answer trace back to the retrieved context? The judge is
Resolve's OWN provider chain wrapped as a DeepEval model, so grading
runs on the opposing engine by default (local answers judged by the
hosted engine when a key exists, hosted answers judged locally) and
costs $0. Prints the average score and writes JSON next to the
homegrown harness results for the README score table.

DeepEval is a heavy dependency tree, so it lives in its own venv
(.venv-deepeval) and is NOT in requirements.txt; the rest of Resolve
never imports it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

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
from evals.run import load_golden  # noqa: E402

from deepeval.metrics import FaithfulnessMetric  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402


class ResolveJudge(DeepEvalBaseLLM):
    """DeepEval model backed by a Resolve provider (single engine)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        super().__init__(model_name=settings.llm_provider)

    def load_model(self):
        return self

    def generate(self, prompt: str, **kwargs) -> str:
        text, _provider, _latency = generate_with_fallback(
            self.settings, prompt)
        return text

    async def a_generate(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)

    def get_model_name(self) -> str:
        return self.settings.llm_provider


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepEval faithfulness pass")
    parser.add_argument("--real", action="store_true",
                        help="Real embedding model + Postgres/pgvector store")
    parser.add_argument("--provider", default="ollama",
                        help="Answer engine to grade (ollama | gemini | groq)")
    parser.add_argument("--judge-provider", default="",
                        help="Grading engine (default: the opposing engine)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Grade only the first N golden questions")
    parser.add_argument("--golden",
                        default=str(Path(__file__).parent / "golden.jsonl"))
    parser.add_argument("--kb", default=str(PROJECT_ROOT / "data" / "sample_kb"))
    parser.add_argument("--out", default="",
                        help="Write results JSON to this path")
    args = parser.parse_args()

    settings = Settings.from_env()
    eval_settings = Settings.from_env()
    eval_settings.llm_provider = args.provider.strip().lower()
    eval_settings.llm_fallbacks = ""

    judge_settings = Settings.from_env()
    judge_name = args.judge_provider.strip().lower()
    if not judge_name:
        if args.provider == "ollama" and judge_settings.gemini_api_key:
            judge_name = "gemini"
        elif args.provider in ("gemini", "groq"):
            judge_name = "ollama"
        else:
            judge_name = args.provider
    judge_settings.llm_provider = judge_name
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
    print(f"DeepEval: answers={eval_settings.llm_provider} "
          f"judge={judge_settings.llm_provider} "
          f"store={type(store).__name__}\n")
    searcher = HybridSearcher(store=store, embedder=embedder)

    golden = load_golden(Path(args.golden))
    if args.limit:
        golden = golden[: args.limit]

    metric = FaithfulnessMetric(threshold=0.5,
                                model=ResolveJudge(judge_settings))
    scores: list[float] = []
    failures: list[str] = []
    for i, item in enumerate(golden, start=1):
        results = searcher.search(item["question"], top_k=5)
        try:
            answer = rag.ask(item["question"], searcher, eval_settings,
                             top_k=5)
        except ProviderError:
            print(f"{i:>2}  ERROR    {item['question'][:64]}  "
                  "(answer provider unavailable)")
            failures.append(item["question"])
            continue
        if answer.refused:
            print(f"{i:>2}  REFUSED  {item['question'][:64]}")
            failures.append(item["question"])
            continue
        case = LLMTestCase(
            input=item["question"],
            actual_output=answer.answer,
            retrieval_context=[r.chunk.text for r in results],
        )
        try:
            metric.measure(case)
            score = float(metric.score or 0.0)
        except Exception as exc:  # judge unreachable etc. — report, don't fake
            print(f"{i:>2}  ERROR    {item['question'][:64]}  ({exc})")
            failures.append(item["question"])
            continue
        scores.append(score)
        print(f"{i:>2}  {score:>5.2f}  {item['question'][:64]}")

    avg = round(sum(scores) / len(scores), 3) if scores else None
    print(f"\nDeepEval faithfulness ({eval_settings.llm_provider} answers, "
          f"{judge_settings.llm_provider} judge): {avg} "
          f"over {len(scores)} graded answers, {len(failures)} ungraded")
    if args.out:
        Path(args.out).write_text(json.dumps({
            "framework": "deepeval",
            "provider": eval_settings.llm_provider,
            "judge_provider": judge_settings.llm_provider,
            "faithfulness": avg,
            "graded": len(scores),
            "ungraded": len(failures),
        }, indent=2), encoding="utf-8")
        print(f"Results written to {args.out}")
    return 0 if scores else 1


if __name__ == "__main__":
    raise SystemExit(main())
