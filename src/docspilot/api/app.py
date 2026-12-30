"""FastAPI application and health route."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from docspilot.api.schemas import AskRequest
from docspilot.core.config import get_settings
from docspilot.core.logging import configure_logging
from docspilot.core.qdrant import create_qdrant_client
from docspilot.generation.providers import (
    GenerationCache,
    HttpGenerator,
    RateLimiter,
    gemini_thinking_config,
)
from docspilot.generation.service import answer_events
from docspilot.retrieval.components import (
    BasicQueryRewriter,
    CrossEncoderReranker,
    SentenceTransformerEmbedder,
)
from docspilot.retrieval.multisource import MultiSourceRetrievalService


def _resolve_application_root(module_file: Path, configured_root: Path | None) -> Path:
    """Resolve repository resources for a checkout or an explicitly configured package root."""
    if configured_root is not None:
        root = configured_root.resolve()
        if not (root / "sources.yaml").is_file():
            raise FileNotFoundError(f"Configured application root has no sources.yaml: {root}")
        return root

    module_path = module_file.resolve()
    for parent in module_path.parents:
        if (parent / "sources.yaml").is_file():
            return parent
    raise FileNotFoundError(
        "Could not locate sources.yaml from the installed application; "
        "set DOCSPILOT_REPOSITORY_ROOT"
    )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Configure logging and load reusable retrieval indexes at process startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    root = _resolve_application_root(Path(__file__), getattr(settings, "repository_root", None))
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
            fusion_strategy=settings.retrieval_fusion_strategy,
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
        app.state.generation_cache = GenerationCache(root / settings.generation_cache_path)
        app.state.settings = settings
        app.state.generation_limiters = {
            "gemini": RateLimiter(settings.generation_gemini_rpm),
            "groq": RateLimiter(settings.generation_groq_rpm),
        }
        yield
    finally:
        client.close()


app = FastAPI(title="DocsPilot", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the API process is responding."""
    return {"status": "ok"}


@app.post("/v1/ask")
async def ask(payload: AskRequest, request: Request) -> StreamingResponse:
    """Retrieve documentation and stream a validated grounded answer as SSE."""
    settings = request.app.state.settings
    if len(payload.query) > settings.generation_max_query_chars:
        raise HTTPException(
            status_code=422,
            detail=f"query exceeds the {settings.generation_max_query_chars}-character limit",
        )
    provider = settings.generation_provider.lower()
    request_started = time.perf_counter()
    if provider == "gemini":
        credential = settings.generation_gemini_api_key
        model = settings.generation_gemini_model
        endpoint = settings.generation_gemini_endpoint
        rpm = settings.generation_gemini_rpm
    elif provider == "groq":
        credential = settings.generation_groq_api_key
        model = settings.generation_groq_model
        endpoint = settings.generation_groq_endpoint
        rpm = settings.generation_groq_rpm
    else:
        raise HTTPException(status_code=500, detail="Configured generator is unsupported")
    if credential is None or not credential.get_secret_value():
        raise HTTPException(
            status_code=503, detail=f"Missing credentials for selected generator {provider}"
        )
    generator = HttpGenerator(
        provider=provider,
        model=model,
        endpoint=endpoint,
        api_key=credential.get_secret_value(),
        rpm=rpm,
        timeout=settings.generation_timeout_seconds,
        max_retries=settings.generation_max_retries,
        limiter=request.app.state.generation_limiters[provider],
        thinking_config=(
            gemini_thinking_config(
                model,
                thinking_level=settings.generation_gemini_thinking_level,
                thinking_budget=settings.generation_gemini_thinking_budget,
            )
            if provider == "gemini"
            else None
        ),
    )
    fallback_generators = []
    fallback_provider = "groq" if provider == "gemini" else "gemini"
    if settings.generation_groq_fallback_enabled:
        fallback_credential = (
            settings.generation_groq_api_key
            if fallback_provider == "groq"
            else settings.generation_gemini_api_key
        )
        if fallback_credential is not None and fallback_credential.get_secret_value():
            fallback_model = (
                settings.generation_groq_model
                if fallback_provider == "groq"
                else settings.generation_gemini_model
            )
            fallback_endpoint = (
                settings.generation_groq_endpoint
                if fallback_provider == "groq"
                else settings.generation_gemini_endpoint
            )
            fallback_rpm = (
                settings.generation_groq_rpm
                if fallback_provider == "groq"
                else settings.generation_gemini_rpm
            )
            fallback_generators.append(
                HttpGenerator(
                    provider=fallback_provider,
                    model=fallback_model,
                    endpoint=fallback_endpoint,
                    api_key=fallback_credential.get_secret_value(),
                    rpm=fallback_rpm,
                    timeout=settings.generation_timeout_seconds,
                    max_retries=settings.generation_max_retries,
                    limiter=request.app.state.generation_limiters[fallback_provider],
                    thinking_config=(
                        gemini_thinking_config(
                            fallback_model,
                            thinking_level=settings.generation_gemini_thinking_level,
                            thinking_budget=settings.generation_gemini_thinking_budget,
                        )
                        if fallback_provider == "gemini"
                        else None
                    ),
                )
            )
    try:
        retrieval = await run_in_threadpool(
            request.app.state.retrieval_service.search,
            payload.query,
            sources=payload.sources,
            top_k=settings.retrieval_top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return StreamingResponse(
        answer_events(
            payload.query,
            retrieval,
            generator=generator,
            fallback_generators=fallback_generators,
            cache=request.app.state.generation_cache,
            temperature=settings.generation_temperature,
            max_output_tokens=settings.generation_max_output_tokens,
            context_token_budget=settings.generation_context_token_budget,
            request_started=request_started,
            token_prices={
                "gemini": (
                    settings.generation_gemini_input_usd_per_million,
                    settings.generation_gemini_output_usd_per_million,
                ),
                "groq": (
                    settings.generation_groq_input_usd_per_million,
                    settings.generation_groq_output_usd_per_million,
                ),
            },
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
