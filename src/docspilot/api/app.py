"""FastAPI application and health route."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from docspilot.core.config import get_settings
from docspilot.core.logging import configure_logging
from docspilot.core.qdrant import create_qdrant_client
from docspilot.retrieval.components import (
    BasicQueryRewriter,
    CrossEncoderReranker,
    SentenceTransformerEmbedder,
)
from docspilot.retrieval.multisource import MultiSourceRetrievalService


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Configure logging and load reusable retrieval indexes at process startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    root = Path(__file__).resolve().parents[3]
    client = create_qdrant_client(settings, root / ".data" / "qdrant")
    embedder_factory = (
        (lambda: SentenceTransformerEmbedder(settings.embedding_model))
        if settings.retrieval_dense_enabled
        else None
    )
    reranker = (
        CrossEncoderReranker(settings.reranker_model) if settings.retrieval_rerank_enabled else None
    )
    try:
        app.state.retrieval_service = MultiSourceRetrievalService(
            client,
            root / "sources.yaml",
            strategy=settings.retrieval_strategy,
            embedding_model=settings.embedding_model,
            embedder_factory=embedder_factory,
            reranker=reranker,
            rewriter=BasicQueryRewriter(),
            dense_enabled=settings.retrieval_dense_enabled,
            bm25_enabled=settings.retrieval_bm25_enabled,
            hybrid_enabled=settings.retrieval_hybrid_enabled,
            rerank_enabled=settings.retrieval_rerank_enabled,
            rewrite_enabled=settings.retrieval_query_rewrite_enabled,
            candidate_k=settings.retrieval_candidate_k,
            rrf_k=60,
        )
        yield
    finally:
        client.close()


app = FastAPI(title="DocsPilot", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the API process is responding."""
    return {"status": "ok"}
