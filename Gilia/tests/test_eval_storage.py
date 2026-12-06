"""Eval results storage + review: a harness run saved with --save is
kept on disk, listed by GET /evals with its gate verdict and failure
count, readable in full at GET /evals/{id}, and rendered by the
/evals/dashboard review page — including which questions failed."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from evals.storage import EvalRunStore, gate_for, summary_of

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _payload(**overrides):
    payload = {
        "provider": "fake",
        "judge_provider": "ollama",
        "golden": "golden.jsonl",
        "kb": "sample_kb",
        "n": 2,
        "recall@5": 1.0,
        "mrr": 0.9,
        "faithfulness_keywords": 0.95,
        "judge_faithfulness": None,
        "avg_latency_ms": 12,
        "items": [
            {"question": "How do I reset my password?",
             "expected_sources": ["password-reset.md"],
             "retrieved_sources": ["password-reset.md"],
             "recall@5": 1.0, "error": ""},
            {"question": "Where is my invoice?",
             "expected_sources": ["billing-and-invoices.md"],
             "retrieved_sources": ["refunds.md"],
             "recall@5": 0.0, "error": ""},
        ],
    }
    payload.update(overrides)
    return payload


def test_store_round_trip_and_summary(tmp_path):
    store = EvalRunStore(tmp_path)
    run_id = store.save(_payload())
    assert run_id.endswith("-fake")
    summaries = store.list()
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["run_id"] == run_id
    assert summary["provider"] == "fake"
    assert summary["gate_pass"] is True
    assert summary["failures"] == 1  # the invoice item retrieved nothing right
    full = store.get(run_id)
    assert full["items"][1]["question"] == "Where is my invoice?"
    assert full["saved_at"]


def test_store_ids_never_collide_and_bad_ids_are_refused(tmp_path):
    store = EvalRunStore(tmp_path)
    first = store.save(_payload())
    second = store.save(_payload())
    assert first != second
    assert len(store.list()) == 2
    assert store.get("../secret") is None
    assert store.get("no-such-run") is None


def test_gate_uses_the_harness_thresholds():
    assert gate_for(_payload()) is True
    assert gate_for(_payload(**{"recall@5": 0.5})) is False
    assert gate_for(_payload(mrr=0.1)) is False
    assert gate_for({}) is False
    # A payload that recorded its own verdict keeps it.
    assert summary_of(_payload(gate_pass=False))["gate_pass"] is False


@pytest.fixture()
def eval_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GILIA_EVAL_DIR", str(tmp_path))
    return tmp_path


def test_evals_endpoints_empty_then_filled(client, eval_dir):
    assert client.get("/evals").json() == {"runs": []}
    run_id = EvalRunStore(eval_dir).save(_payload())
    body = client.get("/evals").json()
    assert [r["run_id"] for r in body["runs"]] == [run_id]
    full = client.get(f"/evals/{run_id}")
    assert full.status_code == 200
    assert full.json()["n"] == 2
    assert client.get("/evals/nope").status_code == 404


def test_dashboard_renders_runs_and_failures(client, eval_dir):
    EvalRunStore(eval_dir).save(_payload())
    resp = client.get("/evals/dashboard")
    assert resp.status_code == 200
    page = resp.text
    assert "eval review" in page
    assert "PASS" in page  # gate verdict for the stored run
    assert "Where is my invoice?" in page  # the failing item, spelled out
    assert "billing-and-invoices.md" in page


def test_cli_save_end_to_end(tmp_path):
    """The real harness, offline: `python -m evals.run --save` must
    exit 0 (gate green on the support golden set) and land one run in
    the store the API reads."""
    env = {**os.environ, "GILIA_EVAL_DIR": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-m", "evals.run", "--save"],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Run saved to the eval store" in proc.stdout
    summaries = EvalRunStore(tmp_path).list()
    assert len(summaries) == 1
    assert summaries[0]["golden"] == "golden.jsonl"
    assert summaries[0]["gate_pass"] is True
