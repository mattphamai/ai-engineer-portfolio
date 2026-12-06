"""Eval results storage — every harness run, kept and reviewable.

`python -m evals.run --save` drops the run's full payload (averages +
per-item rows) here: one JSON file per run under `evals/history/`
(override with GILIA_EVAL_DIR). The API reads the same store back:

    GET /evals             run summaries, newest first
    GET /evals/{run_id}    one run's full payload, items included
    GET /evals/dashboard   a small HTML review page over the store

So an eval run stops being terminal scrollback: what ran, when, with
which provider and golden set, whether it passed the regression gate,
and exactly which questions failed — all of it stays on disk where a
human (or a hiring manager) can look at it later.
"""
from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent / "history"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "run").lower()).strip("-") or "run"


def gate_for(payload: dict) -> bool:
    """The regression gate from evals.run, applied to a stored payload.
    Imported lazily: evals.run imports this module, not the reverse."""
    from evals.run import THRESHOLDS

    recall = payload.get("recall@5")
    mrr = payload.get("mrr")
    if recall is None or mrr is None:
        return False
    return recall >= THRESHOLDS["recall@5"] and mrr >= THRESHOLDS["mrr"]


def summary_of(payload: dict) -> dict:
    """The dashboard/list view of one run: headline numbers, gate
    verdict, and how many items need a human's attention."""
    items = payload.get("items") or []
    return {
        "run_id": payload.get("run_id"),
        "saved_at": payload.get("saved_at"),
        "provider": payload.get("provider"),
        "judge_provider": payload.get("judge_provider"),
        "golden": payload.get("golden"),
        "kb": payload.get("kb"),
        "n": payload.get("n"),
        "recall@5": payload.get("recall@5"),
        "mrr": payload.get("mrr"),
        "faithfulness_keywords": payload.get("faithfulness_keywords"),
        "judge_faithfulness": payload.get("judge_faithfulness"),
        "avg_latency_ms": payload.get("avg_latency_ms"),
        "gate_pass": payload.get("gate_pass", gate_for(payload)),
        "failures": sum(
            1 for item in items
            if (item.get("recall@5") or 0) < 1 or item.get("error")
        ),
    }


class EvalRunStore:
    """One JSON file per run. Deliberately boring storage: eval runs
    are small, append-only, and worth more greppable than clever."""

    def __init__(self, directory) -> None:
        self.directory = Path(directory)

    @classmethod
    def from_env(cls) -> "EvalRunStore":
        return cls(os.environ.get("GILIA_EVAL_DIR") or DEFAULT_DIR)

    def save(self, payload: dict) -> str:
        self.directory.mkdir(parents=True, exist_ok=True)
        saved_at = datetime.now(timezone.utc)
        base = f"{saved_at:%Y%m%dT%H%M%S}-{_slug(payload.get('provider', 'run'))}"
        run_id, n = base, 2
        while (self.directory / f"{run_id}.json").exists():
            run_id, n = f"{base}-{n}", n + 1
        record = {**payload, "run_id": run_id,
                  "saved_at": saved_at.isoformat()}
        (self.directory / f"{run_id}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8")
        return run_id

    def list(self) -> list[dict]:
        if not self.directory.exists():
            return []
        summaries = []
        for path in sorted(self.directory.glob("*.json"), reverse=True):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue  # a half-written file must not break the review
            summaries.append(summary_of(payload))
        return summaries

    def get(self, run_id: str) -> dict | None:
        if not run_id or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
            return None  # never let an id become a path
        path = self.directory / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None


def _failures_of(payload: dict) -> list[dict]:
    return [item for item in (payload.get("items") or [])
            if (item.get("recall@5") or 0) < 1 or item.get("error")]


def render_dashboard(summaries: list[dict],
                     latest: dict | None) -> str:
    """The review page: every stored run in one table (newest first),
    then the newest run's failing questions spelled out — the two
    things a reviewer actually opens this page for."""
    def esc(value) -> str:
        return html.escape("" if value is None else str(value))

    def num(value, digits=3) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    rows = "".join(
        "<tr>"
        f"<td>{esc(s['saved_at'])}</td>"
        f"<td>{esc(s['provider'])}</td>"
        f"<td>{esc(s['golden'])}</td>"
        f"<td>{esc(s['n'])}</td>"
        f"<td>{num(s['recall@5'])}</td>"
        f"<td>{num(s['mrr'])}</td>"
        f"<td>{num(s['faithfulness_keywords'])}</td>"
        f"<td>{num(s['judge_faithfulness'])}</td>"
        f"<td>{esc(s['avg_latency_ms'])}</td>"
        f"<td>{'PASS' if s['gate_pass'] else 'FAIL'}</td>"
        f"<td>{esc(s['failures'])}</td>"
        f"<td><a href=\"/evals/{esc(s['run_id'])}\">full run</a></td>"
        "</tr>"
        for s in summaries
    ) or "<tr><td colspan=\"12\">No eval runs saved yet — " \
         "run `python -m evals.run --save`.</td></tr>"

    failures_html = ""
    if latest is not None:
        failures = _failures_of(latest)
        if failures:
            items = "".join(
                "<li>"
                f"<strong>{esc(item.get('question'))}</strong><br>"
                f"expected: {esc(', '.join(item.get('expected_sources') or []))}<br>"
                f"retrieved: {esc(', '.join(item.get('retrieved_sources') or []))}<br>"
                f"recall@5: {num(item.get('recall@5'), 2)}"
                + (f"<br>error: {esc(item.get('error'))}"
                   if item.get("error") else "")
                + "</li>"
                for item in failures
            )
            failures_html = (f"<h2>Newest run — {len(failures)} item(s) "
                             f"needing attention</h2><ul>{items}</ul>")
        else:
            failures_html = ("<h2>Newest run — every item passed</h2>")

    return f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8">
<title>Gilia — eval review</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 2rem; }}
 table {{ border-collapse: collapse; }}
 th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: left; }}
 li {{ margin-bottom: 0.8rem; }}
</style></head>
<body>
<h1>Gilia — eval review</h1>
<p>Every saved run of the eval harness, newest first. The gate is the
CI regression gate: recall@5 and MRR must stay at or above the
thresholds in evals/run.py.</p>
<table>
<tr><th>saved</th><th>provider</th><th>golden set</th><th>items</th>
<th>recall@5</th><th>MRR</th><th>faithfulness (keywords)</th>
<th>judge</th><th>avg latency ms</th><th>gate</th><th>failures</th>
<th></th></tr>
{rows}
</table>
{failures_html}
</body></html>"""
