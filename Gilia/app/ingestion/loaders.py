"""Document loaders for .md / .txt / .html files.

Real-world KBs are messy, so loading includes a cleaning pass: HTML is
reduced to text, markdown control characters are normalized, whitespace is
collapsed, and exact-duplicate documents are dropped by content hash.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt", ".html", ".htm", ".vtt", ".srt", ".json"}


@dataclass
class LoadedDocument:
    source: str          # e.g. "password-reset.md" — used as the citation id
    title: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class _TextExtractor(HTMLParser):
    """Minimal HTML -> text: keep text nodes, break lines on block tags."""

    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self._skip = True
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self._skip = False
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def clean_text(raw: str) -> str:
    """Normalize whitespace and strip markdown noise without losing meaning."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip zero-width and BOM characters that sneak in from exports.
    text = text.replace("﻿", "").replace("​", "")
    return text.strip()


def html_to_text(raw: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw)
    return clean_text("".join(parser.parts))


def _title_from(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return fallback


_TIMECODE_LINE_RE = re.compile(
    r"^\s*(\d{2}:\d{2}:\d{2}|\d{2}:\d{2})[.,]\d{3}\s*-->\s*"
    r"(\d{2}:\d{2}:\d{2}|\d{2}:\d{2})[.,]\d{3}.*$"
)


def captions_to_text(raw: str) -> str:
    """Convert WebVTT (.vtt) or SubRip (.srt) captions into clean timecoded
    prose. Timecodes use parentheses `(start-end)` so they never collide with
    RAG `[1]` citation markers."""
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    cues: list[str] = []
    current_tc: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf, current_tc
        if buf:
            spoken = re.sub(r"<[^>]+>", "", " ".join(buf))
            spoken = re.sub(r"\s+", " ", spoken).strip()
            if spoken:
                prefix = f"({current_tc}) " if current_tc else ""
                cues.append(f"{prefix}{spoken}")
        buf = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            _flush()
            current_tc = None
            continue
        if stripped.upper().startswith("WEBVTT") or stripped.startswith("NOTE"):
            continue
        if stripped.isdigit() and current_tc is None:
            continue
        m = _TIMECODE_LINE_RE.match(stripped)
        if m:
            _flush()
            current_tc = f"{m.group(1)}-{m.group(2)}"
            continue
        buf.append(stripped)
    _flush()
    return clean_text("\n\n".join(cues))


def media_manifest_to_text(raw: str, fallback_title: str) -> tuple[str, str]:
    """Render a JSON media asset / broadcast cue-sheet manifest into clean
    searchable text while preserving timecodes, rights windows, and IDs."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        cleaned = clean_text(raw)
        return _title_from(cleaned, fallback_title), cleaned

    if not isinstance(data, dict):
        cleaned = clean_text(json.dumps(data, ensure_ascii=False))
        return fallback_title, cleaned

    title = str(data.get("title") or data.get("asset_id") or fallback_title)
    parts: list[str] = [title]
    scalar_fields = (
        ("asset_id", "Asset ID"),
        ("format", "Format"),
        ("rights_window", "Rights window"),
        ("territories", "Territories"),
        ("restrictions", "Restrictions"),
        ("summary", "Summary"),
    )
    meta_lines: list[str] = []
    for key, label in scalar_fields:
        if key in data and data[key]:
            val = data[key]
            rendered = ", ".join(str(x) for x in val) if isinstance(val, list) else str(val)
            meta_lines.append(f"{label}: {rendered}.")
    if meta_lines:
        parts.append(" ".join(meta_lines))

    for seg in data.get("segments") or data.get("cues") or []:
        if not isinstance(seg, dict):
            continue
        tc = seg.get("timecode") or seg.get("start") or ""
        prefix = f"({tc}) " if tc else ""
        pieces = [
            f"{k}: {v}"
            for k, v in seg.items()
            if k not in {"timecode", "start"} and v not in (None, "")
        ]
        if pieces:
            parts.append(f"{prefix}{'; '.join(pieces)}.")

    return title[:120], clean_text("\n\n".join(parts))


def load_file(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    title_override: str | None = None
    if suffix in {".html", ".htm"}:
        text = html_to_text(raw)
    elif suffix in {".vtt", ".srt"}:
        text = captions_to_text(raw)
    elif suffix == ".json":
        title_override, text = media_manifest_to_text(raw, path.stem)
    else:
        text = clean_text(raw)
    return LoadedDocument(
        source=path.name,
        title=title_override or _title_from(text, path.stem),
        text=text,
        metadata={"path": str(path), "format": suffix.lstrip(".")},
    )


def load_directory(directory: str | Path) -> list[LoadedDocument]:
    """Load every supported file in a directory, de-duplicated by content."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Ingest directory not found: {root}")
    docs: list[LoadedDocument] = []
    seen_hashes: set[str] = set()
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            doc = load_file(path)
            if doc.text and doc.content_hash not in seen_hashes:
                seen_hashes.add(doc.content_hash)
                docs.append(doc)
    return docs
