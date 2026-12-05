"""LLM ticket classification, through structured outputs.

The rules baseline (app/agent/classify.py) stays the default: it is
deterministic and costs nothing. This is the alternative that baseline
exists to be graded against. The model answers through
app.structured.generate_structured, so its category is validated
against the known set before anything trusts it. If the model can't
produce valid output — or no provider is configured — classification
falls back to the rules and the result says so.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, field_validator

from app.agent.classify import CATEGORIES, classify_ticket
from app.config import Settings
from app.logging_config import get_logger
from app.providers.base import ProviderError
from app.structured import generate_structured

log = get_logger(__name__)


class TicketClassification(BaseModel):
    """The schema the model must answer in."""
    category: str
    priority: Literal["low", "medium", "high"]
    rationale: str = ""
    needs_human: bool = False

    @field_validator("category")
    @classmethod
    def _known_category(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in CATEGORIES:
            raise ValueError(
                f"unknown category {value!r}; must be one of {CATEGORIES}")
        return value


@dataclass
class ClassificationResult:
    category: str
    priority: str
    source: str  # "llm" | "rules" | "rules-fallback"
    rationale: str = ""


def classify_ticket_llm(title: str, body: str,
                        settings: Settings) -> ClassificationResult:
    prompt = (
        "Classify this support ticket.\n"
        f"Categories: {', '.join(CATEGORIES)}.\n"
        "priority is low, medium, or high (high = money lost, a security "
        "issue, or a customer locked out).\n"
        "needs_human is true when a person should handle it personally.\n\n"
        f"Title: {title}\nBody: {body}"
    )
    try:
        result, provider = generate_structured(
            settings, prompt, TicketClassification,
            system="You classify support tickets for a support-ops agent.")
        log.info("llm classification by %s: %s/%s", provider,
                 result.category, result.priority)
        return ClassificationResult(result.category, result.priority,
                                    source="llm", rationale=result.rationale)
    except ProviderError as exc:
        log.warning("llm classification unavailable (%s); rules fallback", exc)
        category, priority = classify_ticket(title, body)
        return ClassificationResult(category, priority,
                                    source="rules-fallback")
