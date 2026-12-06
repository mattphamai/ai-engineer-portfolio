"""Build the benchmark score table from two eval result JSONs.

    python -m evals.table evals/results-local.json evals/results-hosted.json

Reads two files written by `evals.run --out ...` (one per engine, both
from `--real` runs) and prints a Markdown score table plus a failure
gallery: the questions each engine's pipeline got wrong, and how. The
output is meant to be pasted into the README benchmark section.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def _fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def failure_lines(run: dict) -> list[str]:
    lines = []
    for item in run["items"]:
        problems = []
        if item["recall@5"] < 1.0:
            problems.append(
                f"retrieval missed: expected {item['expected_sources']}, "
                f"got {item['retrieved_sources']}")
        if item["judge"] == 0:
            problems.append("judge marked the answer UNFAITHFUL")
        if item["refused"]:
            problems.append("the assistant refused to answer")
        if item["error"]:
            # Defense in depth: never print a raw provider error into
            # the README — scrub credential-shaped text and cap length.
            safe = re.sub(r"(key=|api[-_]?key[=:]\s*)[^\s'&]+",
                          r"\1REDACTED", item["error"])[:160]
            problems.append(f"provider error: {safe}")
        if problems:
            lines.append(f"- **{item['question']}** — " + "; ".join(problems))
    return lines


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    runs = [json.loads(Path(p).read_text(encoding="utf-8"))
            for p in sys.argv[1:3]]
    a, b = runs
    la, lb = f"{a['provider']} (local)" if a["provider"] == "ollama" else a["provider"], \
             f"{b['provider']} (local)" if b["provider"] == "ollama" else b["provider"]

    print(f"| Metric | {la} | {lb} |")
    print("|---|---|---|")
    print(f"| Store / embedder | {a['store']} / {a['embedder']} | "
          f"{b['store']} / {b['embedder']} |")
    print(f"| recall@5 | {_fmt(a['recall@5'])} | {_fmt(b['recall@5'])} |")
    print(f"| MRR | {_fmt(a['mrr'])} | {_fmt(b['mrr'])} |")
    print(f"| Faithfulness (keywords) | {_fmt(a['faithfulness_keywords'])} | "
          f"{_fmt(b['faithfulness_keywords'])} |")
    print(f"| Faithfulness (LLM judge, opposing engine) | "
          f"{_fmt(a['judge_faithfulness'])} | {_fmt(b['judge_faithfulness'])} |")
    print(f"| Avg answer latency | {a['avg_latency_ms']} ms | "
          f"{b['avg_latency_ms']} ms |")
    print(f"| Cost per query | $0 | $0 (free tier) |")
    print()
    for run, label in ((a, la), (b, lb)):
        lines = failure_lines(run)
        print(f"### Failure gallery — {label}")
        if lines:
            print("\n".join(lines[:8]))
        else:
            print("No failures recorded in this run.")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
