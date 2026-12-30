"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the DocsPilot service."""

    model_config = SettingsConfigDict(
        env_prefix="DOCSPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    repository_root: Path | None = None
    qdrant_url: str | None = None
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    retrieval_fusion_strategy: Literal["hierarchical_rrf", "unified_global_rrf"] = (
        "unified_global_rrf"
    )
    retrieval_strategy: str = "heading"
    retrieval_dense_enabled: bool = True
    retrieval_bm25_enabled: bool = True
    retrieval_hybrid_enabled: bool = True
    retrieval_rerank_enabled: bool = False
    retrieval_query_rewrite_enabled: bool = False
    retrieval_top_k: int = 5
    retrieval_candidate_k: int = 20
    generation_provider: str = "gemini"
    generation_groq_fallback_enabled: bool = False
    generation_gemini_model: str = "gemini-3.8-flash"
    generation_gemini_endpoint: str = "https://generativelanguage.googleapis.com/v1beta"
    generation_gemini_thinking_level: str = "minimal"
    generation_gemini_thinking_budget: int | None = None
    generation_gemini_rpm: int = 5
    generation_gemini_input_usd_per_million: float = 0.75
    generation_gemini_output_usd_per_million: float = 3.75
    generation_exclusion_max_questions: int = 40
    generation_exclusion_token_budget: int = 2000
    generation_duplicate_rate_threshold: float = 0.5
    generation_groq_model: str = "openai/gpt-oss-20b"
    generation_groq_endpoint: str = "https://api.groq.com/openai/v1"
    generation_groq_rpm: int = 5
    generation_groq_input_usd_per_million: float = 0.075
    generation_groq_output_usd_per_million: float = 0.30
    generation_temperature: float = 0.0
    generation_max_output_tokens: int = 1024
    generation_timeout_seconds: float = 30.0
    generation_max_retries: int = 3
    generation_max_query_chars: int = 2000
    generation_context_token_budget: int = 6000
    generation_cache_path: str = ".data/generation.sqlite3"
    api_url: str = "http://127.0.0.1:8000"
    generation_gemini_api_key: SecretStr | None = None
    generation_groq_api_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
