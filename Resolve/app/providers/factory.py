"""Provider selection by name + ordered fallback generation."""
from __future__ import annotations

import time

from app.config import Settings
from app.logging_config import get_logger
from app.providers.anthropic import AnthropicProvider
from app.providers.base import LLMProvider, ProviderError, ProviderNotConfigured
from app.providers.bedrock import BedrockProvider
from app.providers.fake import FakeProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.ollama import OllamaProvider
from app.usage import tracker as usage_tracker

log = get_logger(__name__)


def get_provider(name: str, settings: Settings) -> LLMProvider:
    """Build the provider adapter for `name`. Unknown names raise ValueError."""
    key = name.strip().lower()
    if key == "gemini":
        return GeminiProvider(settings.gemini_api_key, settings.gemini_model)
    if key == "groq":
        return GroqProvider(settings.groq_api_key, settings.groq_model)
    if key in ("anthropic", "claude"):
        return AnthropicProvider(settings.anthropic_api_key,
                                 settings.anthropic_model)
    if key == "ollama":
        return OllamaProvider(settings.ollama_host, settings.ollama_model)
    if key == "bedrock":
        return BedrockProvider(
            settings.aws_access_key_id, settings.aws_secret_access_key,
            region=settings.aws_region, model=settings.bedrock_model,
            session_token=settings.aws_session_token)
    if key == "fake":
        return FakeProvider()
    raise ValueError(
        f"Unknown LLM provider '{name}'. "
        "Valid: gemini, groq, ollama, anthropic (or claude), bedrock, fake."
    )


def provider_chain(settings: Settings) -> list[LLMProvider]:
    """Primary provider followed by the configured fallbacks, de-duplicated."""
    names = [settings.llm_provider]
    names += [n for n in settings.llm_fallbacks.split(",") if n.strip()]
    chain: list[LLMProvider] = []
    seen: set[str] = set()
    for name in names:
        provider = get_provider(name, settings)
        if provider.name not in seen:
            seen.add(provider.name)
            chain.append(provider)
    return chain


def generate_with_fallback(settings: Settings, prompt: str,
                           system: str | None = None) -> tuple[str, str, int]:
    """Try each provider in the chain; return (text, provider_name, latency_ms).

    Latency is the wall-clock time of the successful provider call, so
    callers can record what each engine actually costs per query (the
    local engine vs the hosted fallbacks). Unconfigured providers are
    skipped with a clear log line. If every provider fails, raise
    ProviderNotConfigured/ProviderError explaining exactly what to
    set — never an unhandled crash.
    """
    errors: list[str] = []
    for provider in provider_chain(settings):
        if not provider.is_configured():
            msg = f"{provider.name}: not configured (missing key/config)"
            log.warning("provider skipped: %s", msg)
            errors.append(msg)
            continue
        try:
            started = time.perf_counter()
            text = provider.generate(prompt, system=system)
            latency_ms = round((time.perf_counter() - started) * 1000)
            log.info("provider %s answered in %d ms", provider.name, latency_ms)
            usage_tracker.record(provider.name,
                                 getattr(provider, "model", ""),
                                 provider.last_usage)
            return text, provider.name, latency_ms
        except ProviderError as exc:
            log.warning("provider %s failed: %s", provider.name, exc)
            errors.append(f"{provider.name}: {exc}")
        except Exception as exc:  # a provider bug must degrade, never crash
            log.warning("provider %s raised unexpectedly: %r", provider.name, exc)
            errors.append(f"{provider.name}: unexpected error: {exc}")
    raise ProviderNotConfigured(
        "No LLM provider is available. Tried: " + "; ".join(errors) +
        ". Set GEMINI_API_KEY or GROQ_API_KEY (both free, no credit card), "
        "ANTHROPIC_API_KEY for Claude, or run Ollama locally "
        "— see .env.example."
    )
