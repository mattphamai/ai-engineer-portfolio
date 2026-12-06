"""Environment-driven configuration. Everything Gilia needs is read from
environment variables (see .env.example). No paid services anywhere: the LLM
providers are free tiers, the database is Postgres, and all models run
locally.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


@dataclass
class Settings:
    # Data
    database_url: str = "postgresql+psycopg://gilia:gilia@localhost:5432/gilia"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # Retrieval
    chunk_size: int = 800
    chunk_overlap: int = 120
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ask_min_cosine: float = 0.20  # evidence gate for /ask (below -> refusal)

    # LLM providers (local-first; hosted free tiers are fallbacks)
    llm_provider: str = "ollama"  # ollama | gemini | groq | anthropic | bedrock | fake
    llm_fallbacks: str = "gemini,groq"  # comma-separated, tried in order
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-5"
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "gpt-oss:120b"

    # App security / limits
    api_key: str = ""  # GILIA_API_KEY; empty = auth disabled (dev mode)
    mcp_api_key: str = ""  # GILIA_MCP_API_KEY; shared secret for MCP tools
    mcp_tokens: str = ""  # GILIA_MCP_TOKENS; "client:secret:scope1+scope2,..."
    rate_limit_per_min: int = 120

    # Caching (M5) — /ask answers, exact + semantic; cleared on ingest
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 256
    semantic_cache_threshold: float = 0.95

    # Tracing — built-in ring buffer (on by default) + optional Langfuse sink
    trace_enabled: bool = True
    trace_max_entries: int = 200
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # Audit log — append-only hash-chained JSONL (empty = data/audit/audit.jsonl)
    audit_log_path: str = ""
    voice_stt_provider: str = "auto"  # auto | groq | offline

    # Agent / GitHub
    github_token: str = ""
    github_repo: str = ""  # "owner/repo" the agent files tickets into
    slack_bot_token: str = ""
    slack_channel: str = "#support"
    slack_dry_run: bool = True
    zendesk_subdomain: str = ""
    zendesk_email: str = ""
    zendesk_api_token: str = ""
    zendesk_webhook_secret: str = ""
    zendesk_dry_run: bool = True
    agent_dry_run: bool = True
    agent_engine: str = "loop"  # loop (hand-rolled) | graph (LangGraph)
    agent_classifier: str = "rules"
    agent_allowed_tools: str = ""  # comma-separated override; empty = default scope
    router_cooldown_seconds: int = 30
    router_max_cooldown_seconds: int = 300
    router_token_budget: int = 0  # 0 = no budget cap  # rules (deterministic) | llm (structured)
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    aws_region: str = "us-east-1"
    bedrock_model: str = "amazon.nova-lite-v1:0"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=_env(
                "DATABASE_URL",
                "postgresql+psycopg://gilia:gilia@localhost:5432/gilia",
            ),
            embedding_model=_env(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            embedding_dim=_env_int("EMBEDDING_DIM", 384),
            chunk_size=_env_int("CHUNK_SIZE", 800),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 120),
            rerank_enabled=_env_bool("RERANK_ENABLED", False),
            rerank_model=_env(
                "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ),
            ask_min_cosine=_env_float("ASK_MIN_COSINE", 0.20),
            llm_provider=_env("LLM_PROVIDER", "ollama").lower(),
            llm_fallbacks=_env("LLM_FALLBACKS", "gemini,groq"),
            gemini_api_key=_env("GEMINI_API_KEY"),
            gemini_model=_env("GEMINI_MODEL", "gemini-3.8-flash"),
            groq_api_key=_env("GROQ_API_KEY"),
            groq_model=_env("GROQ_MODEL", "llama-3.3-70b-versatile"),
            anthropic_api_key=_env("ANTHROPIC_API_KEY"),
            anthropic_model=_env("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
            ollama_host=_env("OLLAMA_HOST", "http://localhost:11434"),
            ollama_model=_env("OLLAMA_MODEL", "gpt-oss:120b"),
            api_key=_env("GILIA_API_KEY"),
            mcp_api_key=_env("GILIA_MCP_API_KEY"),
            mcp_tokens=_env("GILIA_MCP_TOKENS"),
            rate_limit_per_min=_env_int("RATE_LIMIT_PER_MIN", 120),
            cache_enabled=_env_bool("CACHE_ENABLED", True),
            cache_ttl_seconds=_env_int("CACHE_TTL_SECONDS", 300),
            cache_max_entries=_env_int("CACHE_MAX_ENTRIES", 256),
            semantic_cache_threshold=_env_float(
                "SEMANTIC_CACHE_THRESHOLD", 0.95
            ),
            trace_enabled=_env_bool("TRACE_ENABLED", True),
            trace_max_entries=_env_int("TRACE_MAX_ENTRIES", 200),
            langfuse_public_key=_env("LANGFUSE_PUBLIC_KEY"),
            langfuse_secret_key=_env("LANGFUSE_SECRET_KEY"),
            langfuse_host=_env("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            audit_log_path=_env("GILIA_AUDIT_LOG"),
            voice_stt_provider=_env("VOICE_STT_PROVIDER", "auto").lower(),
            github_token=_env("GITHUB_TOKEN"),
            github_repo=_env("GITHUB_REPO"),
            slack_bot_token=_env("SLACK_BOT_TOKEN"),
            slack_channel=_env("SLACK_CHANNEL", "#support"),
            slack_dry_run=_env_bool("SLACK_DRY_RUN", True),
            zendesk_subdomain=_env("ZENDESK_SUBDOMAIN"),
            zendesk_email=_env("ZENDESK_EMAIL"),
            zendesk_api_token=_env("ZENDESK_API_TOKEN"),
            zendesk_webhook_secret=_env("ZENDESK_WEBHOOK_SECRET"),
            zendesk_dry_run=_env_bool("ZENDESK_DRY_RUN", True),
            agent_dry_run=_env_bool("AGENT_DRY_RUN", True),
            agent_engine=_env("AGENT_ENGINE", "loop").strip().lower(),
            agent_classifier=_env("AGENT_CLASSIFIER", "rules").strip().lower(),
            agent_allowed_tools=_env("AGENT_ALLOWED_TOOLS"),
            router_cooldown_seconds=_env_int("ROUTER_COOLDOWN_SECONDS", 30),
            router_max_cooldown_seconds=_env_int(
                "ROUTER_MAX_COOLDOWN_SECONDS", 300),
            router_token_budget=_env_int("ROUTER_TOKEN_BUDGET", 0),
            aws_access_key_id=_env("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=_env("AWS_SECRET_ACCESS_KEY"),
            aws_session_token=_env("AWS_SESSION_TOKEN"),
            aws_region=_env("AWS_REGION", "us-east-1"),
            bedrock_model=_env("BEDROCK_MODEL", "amazon.nova-lite-v1:0"),
        )
