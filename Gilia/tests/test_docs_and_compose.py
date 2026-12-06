"""Verification tests for documentation, published eval report, architecture
diagrams, and Docker configuration."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_required_docs_and_architecture_diagrams_exist():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    caps = (PROJECT_ROOT / "docs" / "capabilities.md").read_text(encoding="utf-8")
    arch = (PROJECT_ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    eval_rep = (PROJECT_ROOT / "docs" / "eval-report.md").read_text(encoding="utf-8")
    runbook = (PROJECT_ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")

    # Both local Ollama and no-local-model hosted fallback paths documented
    assert "Path 1" in readme and "Path 2" in readme
    assert "OLLAMA_HOST" in readme and "GEMINI_API_KEY" in readme

    # Architecture diagrams present
    assert "```mermaid" in arch
    assert "flowchart TB" in arch
    assert "sequenceDiagram" in arch

    # Published eval report includes dataset, metrics, and honest failures
    assert "evals/golden.jsonl" in eval_rep
    assert "0.988" in eval_rep
    assert "Failure & Anomaly Breakdown" in eval_rep

    # Runbook documents port map, verification gates, and FakeEmbedder(dim=384) note
    assert "8001" in runbook and "5433" in runbook
    assert "FakeEmbedder(dim=384)" in runbook

    # Capabilities guide covers every built capability in plain words
    for heading in (
        "End-to-End Tracing",
        "Agent Audit Log",
        "Tool Scoping",
        "MCP Authentication",
        "Domain Packs",
        "Research Agent Mode",
        "Multi-Agent Mode",
        "Voice Mode",
        "Media Pack",
        "Python SDK",
        "Zendesk-Shaped Adapter",
    ):
        assert heading in caps


def test_golden_set_and_docker_compose_integrity():
    golden_lines = [
        json.loads(line)
        for line in (PROJECT_ROOT / "evals" / "golden.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(golden_lines) == 40

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY gilia_sdk ./gilia_sdk" in dockerfile

    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for var in (
        "LLM_PROVIDER",
        "LLM_FALLBACKS",
        "GEMINI_MODEL",
        "TRACE_ENABLED",
        "ZENDESK_DRY_RUN",
        "GILIA_MCP_API_KEY",
    ):
        assert var in compose
