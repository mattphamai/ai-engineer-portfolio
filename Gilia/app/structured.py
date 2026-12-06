"""Structured outputs: model answers validated against a pydantic schema.

Free-form text is fine for chat. Anything the code has to act on — a
classification, an extraction, a routing decision — needs a shape the
program can trust. generate_structured() asks the provider chain for
JSON, validates it against the caller's schema, and on a validation
failure logs it, feeds the error back, and retries once. If the model
still can't produce valid output, StructuredOutputError is raised so
the caller picks the fallback — never a silent guess.
"""
from __future__ import annotations

import json

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.logging_config import get_logger
from app.providers.base import ProviderError
from app.providers.factory import generate_with_fallback
from app.tracing import start_span

log = get_logger(__name__)


class StructuredOutputError(ProviderError):
    """The model could not produce schema-valid output after retries."""


def _extract_json(text: str) -> str:
    """Pull the JSON object out of a model response (fences/prose tolerant)."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object found in the response")
    return text[start:end + 1]


def generate_structured(settings: Settings, prompt: str,
                        schema: type[BaseModel],
                        system: str | None = None,
                        max_attempts: int = 2) -> tuple[BaseModel, str]:
    """Return (validated_instance, provider_name) for `schema`.

    The prompt is augmented with the schema's JSON Schema. Validation
    failures are logged and retried with the error fed back to the
    model; after `max_attempts` the last error is raised as a
    StructuredOutputError.
    """
    with start_span("structured.generate", {
        "schema": schema.__name__,
        "max_attempts": max_attempts,
    }, settings=settings) as span:
        schema_json = json.dumps(schema.model_json_schema())
        full_prompt = (
            f"{prompt}\n\nRespond with a single JSON object matching this "
            f"JSON schema — no prose, no markdown fences:\n{schema_json}"
        )
        attempt_prompt = full_prompt
        last_error: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            text, provider, _latency = generate_with_fallback(
                settings, attempt_prompt, system=system)
            try:
                data = json.loads(_extract_json(text))
                validated = schema.model_validate(data)
                span.set_output(provider=provider, attempts=attempt)
                return validated, provider
            except (ValueError, ValidationError) as exc:
                last_error = exc
                log.warning(
                    "structured output failed validation (attempt %d/%d, "
                    "provider=%s): %s", attempt, max_attempts, provider, exc)
                attempt_prompt = (
                    f"{full_prompt}\n\nYour previous answer was not valid: "
                    f"{exc}\nReturn ONLY the JSON object."
                )
        raise StructuredOutputError(
            f"Model did not produce valid {schema.__name__} output after "
            f"{max_attempts} attempts: {last_error}")
