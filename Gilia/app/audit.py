"""Append-only, hash-chained governance audit log for agent decisions and tools.

How this differs from `app/tracing.py`:
- Tracing is ephemeral runtime telemetry (stage latencies, cosine scores,
  provider fallbacks) kept in a small ring buffer that evicts old entries.
- The audit log is the durable governance record: *which* agent ran, *who*
  triggered or approved it, *which* approved KB documents grounded it,
  *what* the human approval gate decided, and *every* tool action attempted
  or denied — persisted to an append-only JSONL file on disk.

Every entry carries a SHA-256 `entry_hash` computed over its canonical JSON
payload plus the previous entry's `entry_hash` (`prev_hash`, starting from
64 zeroes at `seq=1`). Editing, deleting, or reordering any historical line
breaks the chain, which `AuditLog.verify()` (`GET /audit/verify`) catches.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.tracing import current_trace_id

GENESIS_HASH = "0" * 64
DEFAULT_AUDIT_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "audit" / "audit.jsonl"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def compute_entry_hash(entry_without_hash: dict[str, Any]) -> str:
    body = {k: v for k, v in entry_without_hash.items() if k != "entry_hash"}
    return sha256_text(_canonical_json(body))


@dataclass
class AuditEntry:
    entry_id: str
    seq: int
    timestamp: str
    trace_id: str | None
    agent: str
    event_type: str        # agent_run | tool_call | tool_denied
    actor: str
    decision: str          # acted | awaiting_approval | no_evidence | allowed | denied | refused
    approved: bool
    input_sha256: str
    input_preview: str
    sources: list[str]
    tool: str | None
    dry_run: bool | None
    details: dict[str, Any]
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "trace_id": self.trace_id,
            "agent": self.agent,
            "event_type": self.event_type,
            "actor": self.actor,
            "decision": self.decision,
            "approved": self.approved,
            "input_sha256": self.input_sha256,
            "input_preview": self.input_preview,
            "sources": list(self.sources),
            "tool": self.tool,
            "dry_run": self.dry_run,
            "details": dict(self.details),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


class AuditLog:
    """Append-only JSONL audit ledger with SHA-256 hash chaining."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self.path = Path(path) if path else DEFAULT_AUDIT_PATH

    @classmethod
    def from_settings(cls, settings=None) -> "AuditLog":
        configured = getattr(settings, "audit_log_path", "") if settings else ""
        env_path = os.environ.get("GILIA_AUDIT_LOG", "").strip()
        return cls(configured or env_path or DEFAULT_AUDIT_PATH)

    def _tail_state_unlocked(self) -> tuple[int, str]:
        """Return (last_seq, last_hash) from existing ledger on disk."""
        if not self.path.exists():
            return 0, GENESIS_HASH
        last_line = ""
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return 0, GENESIS_HASH
        data = json.loads(last_line)
        return int(data["seq"]), str(data["entry_hash"])

    def record(
        self,
        *,
        agent: str,
        event_type: str,
        decision: str,
        raw_input: str = "",
        actor: str = "api",
        approved: bool = False,
        sources: list[str] | None = None,
        tool: str | None = None,
        dry_run: bool | None = None,
        details: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> AuditEntry:
        """Append one signed governance event to the JSONL ledger."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            last_seq, prev_hash = self._tail_state_unlocked()
            seq = last_seq + 1
            tid = trace_id if trace_id is not None else current_trace_id()
            body: dict[str, Any] = {
                "entry_id": uuid.uuid4().hex[:16],
                "seq": seq,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trace_id": tid,
                "agent": agent,
                "event_type": event_type,
                "actor": (actor or "api").strip()[:120],
                "decision": decision,
                "approved": bool(approved),
                "input_sha256": sha256_text(raw_input),
                "input_preview": raw_input.strip()[:200],
                "sources": list(sources or []),
                "tool": tool,
                "dry_run": dry_run,
                "details": dict(details or {}),
                "prev_hash": prev_hash,
            }
            digest = compute_entry_hash(body)
            full = {**body, "entry_hash": digest}
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical_json(full) + "\n")
            return AuditEntry(**full)

    def list(
        self,
        *,
        limit: int = 100,
        agent: str | None = None,
        event_type: str | None = None,
        decision: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read audit entries newest-first, optionally filtered."""
        with self._lock:
            if not self.path.exists():
                return []
            rows: list[dict[str, Any]] = []
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        rows.append(json.loads(stripped))
                    except json.JSONDecodeError:
                        continue
        out: list[dict[str, Any]] = []
        for row in reversed(rows):
            if agent and row.get("agent") != agent:
                continue
            if event_type and row.get("event_type") != event_type:
                continue
            if decision and row.get("decision") != decision:
                continue
            out.append(row)
            if len(out) >= max(1, limit):
                break
        return out

    def count(self) -> int:
        with self._lock:
            if not self.path.exists():
                return 0
            with self.path.open("r", encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())

    def verify(self) -> dict[str, Any]:
        """Verify sequence continuity and every SHA-256 link in the ledger."""
        with self._lock:
            if not self.path.exists():
                return {
                    "valid": True,
                    "entries": 0,
                    "head_hash": GENESIS_HASH,
                }
            expected_seq = 1
            expected_prev = GENESIS_HASH
            count = 0
            with self.path.open("r", encoding="utf-8") as fh:
                for line_no, raw in enumerate(fh, start=1):
                    stripped = raw.strip()
                    if not stripped:
                        continue
                    try:
                        row = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        return {
                            "valid": False,
                            "entries": count,
                            "broken_at_seq": expected_seq,
                            "reason": f"corrupt JSON at line {line_no}: {exc}",
                        }
                    if row.get("seq") != expected_seq:
                        return {
                            "valid": False,
                            "entries": count,
                            "broken_at_seq": expected_seq,
                            "reason": (
                                f"sequence gap: expected seq={expected_seq}, "
                                f"found seq={row.get('seq')}"
                            ),
                        }
                    if row.get("prev_hash") != expected_prev:
                        return {
                            "valid": False,
                            "entries": count,
                            "broken_at_seq": expected_seq,
                            "reason": "prev_hash mismatch (prior entry altered or deleted)",
                        }
                    recomputed = compute_entry_hash(row)
                    if row.get("entry_hash") != recomputed:
                        return {
                            "valid": False,
                            "entries": count,
                            "broken_at_seq": expected_seq,
                            "reason": "entry_hash mismatch (entry payload tampered)",
                        }
                    expected_prev = recomputed
                    expected_seq += 1
                    count += 1
            return {
                "valid": True,
                "entries": count,
                "head_hash": expected_prev,
            }
