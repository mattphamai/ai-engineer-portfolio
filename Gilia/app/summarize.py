"""Summarization: long documents and ticket threads, condensed by the
same provider chain as everything else in Gilia.

Short input is summarized in one call. Long input is split into
sections, each section summarized, and the section summaries combined
and summarized once more (map-reduce) — so a 40-message ticket thread
or a long policy doc fits the same path as a paragraph.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.providers.factory import generate_with_fallback
from app.retrieval.store import ChunkStore
from app.tracing import start_span

_SYSTEM = (
    "You summarize support material. Keep facts, policies, numbers, and "
    "timeframes exact. Drop greetings, repetition, and anything the text "
    "does not support."
)
_SECTION_CHARS = 6000


@dataclass
class SummaryResult:
    summary: str
    provider: str | None
    sections: int  # how many sections the input was split into
    latency_ms: int


def _split(text: str, limit: int = _SECTION_CHARS) -> list[str]:
    """Split on paragraph boundaries, keeping sections under `limit`."""
    sections: list[str] = []
    current = ""
    for para in text.split("\n\n"):
        if current and len(current) + len(para) + 2 > limit:
            sections.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
        while len(current) > limit:  # one huge paragraph: hard-split it
            sections.append(current[:limit])
            current = current[limit:]
    if current:
        sections.append(current)
    return sections or [text]


def _summarize_once(settings: Settings, text: str,
                    subject: str) -> tuple[str, str, int]:
    prompt = (f"Summarize this {subject} in a short paragraph or a few "
              f"bullet points:\n\n{text}")
    return generate_with_fallback(settings, prompt, system=_SYSTEM)


def summarize_text(settings: Settings, text: str,
                   subject: str = "document") -> SummaryResult:
    with start_span("summarize",
                    {"subject": subject, "chars": len(text)},
                    settings=settings) as span:
        sections = _split(text)
        if len(sections) == 1:
            summary, provider, latency = _summarize_once(
                settings, text, subject)
            span.set_output(provider=provider, sections=1, latency_ms=latency)
            return SummaryResult(summary, provider, 1, latency)
        partials: list[str] = []
        provider: str | None = None
        latency_total = 0
        for section in sections:
            part, provider, latency = _summarize_once(
                settings, section, subject)
            partials.append(part)
            latency_total += latency
        summary, provider, latency = _summarize_once(
            settings, "\n\n".join(partials), subject)
        total_ms = latency_total + latency
        span.set_output(provider=provider, sections=len(sections),
                        latency_ms=total_ms)
        return SummaryResult(summary, provider, len(sections), total_ms)


def summarize_thread(settings: Settings,
                     messages: list[str]) -> SummaryResult:
    """Summarize an issue/ticket thread given as a list of messages."""
    joined = "\n\n".join(
        f"Message {i}:\n{m}" for i, m in enumerate(messages, start=1))
    return summarize_text(settings, joined,
                          subject="support ticket thread")


def summarize_source(settings: Settings, store: ChunkStore,
                     source: str) -> SummaryResult | None:
    """Summarize one knowledge-base article by its source name.

    Returns None when the source is not in the store."""
    chunks = sorted((c for c in store.all_chunks() if c.source == source),
                    key=lambda c: c.chunk_id)
    if not chunks:
        return None
    text = "\n\n".join(c.text for c in chunks)
    return summarize_text(settings, text,
                          subject=f"knowledge-base article '{source}'")
