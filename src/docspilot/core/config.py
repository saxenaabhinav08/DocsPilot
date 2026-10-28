"""Application settings loaded from environment variables and .env."""

from functools import lru_cache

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
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "docspilot_fastapi"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    retrieval_dense_enabled: bool = True
    retrieval_bm25_enabled: bool = True
    retrieval_hybrid_enabled: bool = True
    retrieval_rerank_enabled: bool = False
    retrieval_query_rewrite_enabled: bool = False
    retrieval_top_k: int = 5
    retrieval_candidate_k: int = 20


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
