"""Provider selection by name; generation itself lives in the
routing layer (app/routing.py)."""
from __future__ import annotations

from app.config import Settings
from app.providers.anthropic import AnthropicProvider
from app.providers.base import LLMProvider
from app.providers.bedrock import BedrockProvider
from app.providers.fake import FakeProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.ollama import OllamaProvider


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
    """Generate through the routing layer (app/routing.py).

    Kept as the entry point callers already use; the router walks the
    same chain this function used to walk itself, and adds circuit
    breaking, rate-limit cooldowns, and the token budget. Same return
    contract: (text, provider_name, latency_ms). Unconfigured providers
    are skipped; if every provider fails, ProviderNotConfigured
    explains exactly what to set — never an unhandled crash.
    """
    from app.routing import Router

    return Router(settings).generate(prompt, system=system)
