"""Cached streaming orchestration for retrieval-grounded answers."""

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

from docspilot.generation.grounding import (
    INSUFFICIENT_CONTEXT_SENTINEL,
    BuiltContext,
    build_context,
    build_prompt,
    filter_citation_markers,
    validate_answer,
)
from docspilot.generation.providers import (
    GenerationCache,
    GenerationRequest,
    GenerationTruncationError,
    Generator,
    ProviderBudgetExhausted,
    ProviderChunk,
)
from docspilot.retrieval.models import RetrievalResult

logger = logging.getLogger(__name__)


def sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize one SSE event with a JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def answer_events(
    question: str,
    retrieval: RetrievalResult,
    *,
    generator: Generator,
    fallback_generators: Sequence[Generator] = (),
    cache: GenerationCache,
    temperature: float,
    max_output_tokens: int,
    context_token_budget: int,
    request_started: float | None = None,
    token_prices: dict[str, tuple[float, float]] | None = None,
) -> AsyncIterator[str]:
    """Yield sources, sanitized text, authoritative validation and terminal usage events."""
    retrieval_started = time.perf_counter()
    context = build_context(retrieval, context_token_budget)
    retrieval_seconds = retrieval.timings.get("retrieve", time.perf_counter() - retrieval_started)
    yield sse_event("sources", _sources_payload(context, retrieval))
    budget = getattr(generator, "attempt_budget", None)
    if budget is not None:
        await budget.record_logical_request()
    if not context.citations:
        yield sse_event("refusal", {"message": "I couldn't find this in the docs."})
        yield sse_event(
            "usage",
            _usage_payload(
                generator, 0, 0, retrieval_seconds, 0.0, None, retrieval, token_prices=token_prices
            ),
        )
        yield sse_event("done", {})
        return

    system, prompt = build_prompt(question, context)
    started = time.perf_counter()
    request_clock = started if request_started is None else request_started
    first_token_at: float | None = None
    response_parts: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    thoughts_tokens = 0
    total_tokens = 0
    pending = ""
    unvalidated_prefix = ""
    sentinel_seen = False
    generated_any = False
    valid_numbers = {citation.number for citation in context.citations}
    citation_seen = False
    attempts = [generator, *fallback_generators]
    cached_attempt: tuple[Generator, str, tuple[str, dict[str, int]]] | None = None
    for candidate in attempts:
        candidate_request = GenerationRequest(
            prompt,
            system,
            candidate.model,
            temperature,
            max_output_tokens,
            candidate.thinking_config,
        )
        candidate_key = cache.key(candidate.provider, candidate_request)
        candidate_response = cache.get(candidate_key)
        if candidate_response is not None:
            cached_attempt = (candidate, candidate_key, candidate_response)
            break
    if cached_attempt is not None:
        attempts = [cached_attempt[0]]
    cache_hit = cached_attempt is not None
    if cache_hit and budget is not None:
        await budget.record_cache_hit()
    cache_key = ""
    for attempt_index, candidate in enumerate(attempts):
        generator = candidate
        request = GenerationRequest(
            prompt,
            system,
            candidate.model,
            temperature,
            max_output_tokens,
            candidate.thinking_config,
        )
        cache_key = cache.key(candidate.provider, request)
        cached = (
            cached_attempt[2]
            if cached_attempt is not None and candidate is cached_attempt[0]
            else None
        )
        if cached:
            response, cached_usage = cached
            chunks: AsyncIterator[ProviderChunk] = _replay(response, cached_usage)
        else:
            chunks = candidate.stream(request)
        try:
            async for chunk in chunks:
                prompt_tokens = max(prompt_tokens, chunk.prompt_tokens)
                completion_tokens = max(completion_tokens, chunk.completion_tokens)
                thoughts_tokens = max(thoughts_tokens, chunk.thoughts_tokens)
                total_tokens = max(total_tokens, chunk.total_tokens)
                if not chunk.text:
                    continue
                generated_any = True
                response_parts.append(chunk.text)
                if sentinel_seen:
                    continue
                pending += chunk.text
                if INSUFFICIENT_CONTEXT_SENTINEL.startswith(pending):
                    if pending == INSUFFICIENT_CONTEXT_SENTINEL:
                        sentinel_seen = True
                        pending = ""
                    continue
                safe_cut = _safe_cut(pending)
                safe = filter_citation_markers(pending[:safe_cut], valid_numbers)
                pending = pending[safe_cut:]
                if safe:
                    unvalidated_prefix += safe
                    citation_seen = citation_seen or _contains_valid_citation(
                        unvalidated_prefix, valid_numbers
                    )
                    if citation_seen:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        yield sse_event("token", {"text": unvalidated_prefix})
                        unvalidated_prefix = ""
            if not sentinel_seen and pending:
                safe = filter_citation_markers(pending, valid_numbers)
                if safe:
                    unvalidated_prefix += safe
                    citation_seen = citation_seen or _contains_valid_citation(
                        unvalidated_prefix, valid_numbers
                    )
                    if citation_seen:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        yield sse_event("token", {"text": unvalidated_prefix})
            break
        except Exception as error:
            if isinstance(error, ProviderBudgetExhausted):
                yield sse_event(
                    "budget_exhausted",
                    {
                        "message": (
                            "Generation evaluation stopped: provider attempt budget exhausted."
                        )
                    },
                )
                return
            if isinstance(error, GenerationTruncationError):
                logger.warning(
                    "generation_truncated",
                    extra={
                        "provider": candidate.provider,
                        "model": candidate.model,
                        "finish_reason": error.finish_reason,
                        "text_chars": error.text_chars,
                        "prompt_tokens": error.prompt_tokens,
                        "completion_tokens": error.completion_tokens,
                        "thoughts_tokens": error.thoughts_tokens,
                        "total_tokens": error.total_tokens,
                    },
                )
                yield sse_event("error", {"message": str(error)})
                return
            if not generated_any and attempt_index + 1 < len(attempts):
                logger.warning(
                    "generation_provider_failed_before_output",
                    extra={"provider": candidate.provider, "error_type": type(error).__name__},
                )
                continue
            logger.warning(
                "generation_stream_failed",
                extra={
                    "provider": candidate.provider,
                    "model": candidate.model,
                    "error_type": type(error).__name__,
                    "retrieval_ms": retrieval_seconds * 1000,
                    "generate_ms": (time.perf_counter() - started) * 1000,
                    "top_dense_cosine": retrieval.chunks[0].stage_scores.get("dense")
                    if retrieval.chunks
                    else None,
                    "top_reranker_score": retrieval.chunks[0].stage_scores.get("rerank")
                    if retrieval.chunks
                    else None,
                },
            )
            yield sse_event("error", {"message": "Generation failed. Please try again."})
            return

    generate_seconds = time.perf_counter() - started
    full_text = "".join(response_parts)
    if sentinel_seen or full_text.strip() == INSUFFICIENT_CONTEXT_SENTINEL:
        logger.info(
            "generation_sentinel_refusal",
            extra={
                "sentinel_seen": sentinel_seen,
                "generated_chars": len(full_text),
                "response_is_sentinel": (full_text.strip() == INSUFFICIENT_CONTEXT_SENTINEL),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        )
        yield sse_event("refusal", {"message": "I couldn't find this in the docs."})
        yield sse_event(
            "usage",
            _usage_payload(
                generator,
                prompt_tokens,
                completion_tokens,
                retrieval_seconds,
                generate_seconds,
                None if first_token_at is None else first_token_at - request_clock,
                retrieval,
                cache_hit,
                token_prices,
                thoughts_tokens,
                total_tokens,
            ),
        )
        yield sse_event("done", {})
        return

    validated = validate_answer(full_text, context)
    if validated.refused:
        if cache_hit:
            cache.delete(cache_key)
        logger.info(
            "generation_answer_refused flags=%s generated_chars=%s "
            "valid_context_citations=%s generated_citation_numbers=%s",
            list(validated.flags),
            len(full_text),
            len(context.citations),
            re.findall(r"\[(\d+)\]", full_text),
        )
        yield sse_event("refusal", {"message": "I couldn't find this in the docs."})
    else:
        yield sse_event("final", _final_payload(validated))
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "thoughts_tokens": thoughts_tokens,
        "total_tokens": total_tokens,
    }
    if not cache_hit and generated_any and not validated.refused:
        cache.put(cache_key, full_text, usage)
    yield sse_event(
        "usage",
        _usage_payload(
            generator,
            prompt_tokens,
            completion_tokens,
            retrieval_seconds,
            generate_seconds,
            None if first_token_at is None else first_token_at - request_clock,
            retrieval,
            cache_hit,
            token_prices,
            thoughts_tokens,
            total_tokens,
        ),
    )
    yield sse_event("done", {})


def _safe_cut(text: str) -> int:
    """Retain a possibly partial citation marker for the next provider fragment."""
    start = text.rfind("[")
    if start >= 0 and "]" not in text[start:] and len(text) - start <= 16:
        return start
    return len(text)


def _contains_valid_citation(text: str, valid_numbers: set[int]) -> bool:
    """Detect a valid citation marker before releasing text to the client."""
    return any(int(number) in valid_numbers for number in re.findall(r"\[(\d+)\]", text))


def _sources_payload(context: BuiltContext, retrieval: RetrievalResult) -> dict[str, Any]:
    """Return searched/skipped status and citation metadata from retrieved chunks."""
    return {
        "searched": retrieval.source_counts,
        "skipped": retrieval.skipped_sources,
        "items": [_citation_payload(item.number, item.chunk) for item in context.citations],
    }


def _citation_payload(number: int, chunk: Any) -> dict[str, Any]:
    """Map a chunk's trusted provenance to the public citation schema."""
    return {
        "id": number,
        "source": chunk.source,
        "url": chunk.url,
        "heading_path": list(chunk.heading_path),
        "version": chunk.version,
        "license": chunk.license,
    }


def _final_payload(validated: Any) -> dict[str, Any]:
    """Build the authoritative final answer and citation list."""
    return {
        "answer": validated.answer,
        "citations": [_citation_payload(item.number, item.chunk) for item in validated.citations],
        "flags": list(validated.flags),
    }


def _usage_payload(
    generator: Generator,
    prompt_tokens: int,
    completion_tokens: int,
    retrieval_seconds: float,
    generate_seconds: float,
    ttft_seconds: float | None,
    retrieval: RetrievalResult,
    cache_hit: bool = False,
    token_prices: dict[str, tuple[float, float]] | None = None,
    thoughts_tokens: int = 0,
    total_tokens: int = 0,
) -> dict[str, Any]:
    """Include provider usage, measured latency, and uncalibrated score telemetry."""
    top = retrieval.chunks[0].stage_scores if retrieval.chunks else {}
    usage: dict[str, Any] = {
        "provider": generator.provider,
        "model": generator.model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "thoughts_tokens": thoughts_tokens,
        "total_tokens": total_tokens,
        "retrieval_ms": retrieval_seconds * 1000,
        "generate_ms": generate_seconds * 1000,
        "ttft_ms": None if ttft_seconds is None else ttft_seconds * 1000,
        "cache_hit": cache_hit,
        "top_dense_cosine": top.get("dense"),
        "top_reranker_score": top.get("rerank"),
    }
    if token_prices is not None and generator.provider in token_prices:
        input_price, output_price = token_prices[generator.provider]
        usage["notional_cost_usd"] = (
            prompt_tokens * input_price + (completion_tokens + thoughts_tokens) * output_price
        ) / 1_000_000
    logger.info(
        "ask_complete",
        extra={key: value for key, value in usage.items() if value is not None},
    )
    return usage


async def _replay(response: str, usage: dict[str, int]) -> AsyncIterator[ProviderChunk]:
    """Replay cached answer in bounded fragments through the regular sanitization path."""
    for offset in range(0, len(response), 24):
        yield ProviderChunk(
            response[offset : offset + 24],
            int(usage.get("prompt_tokens", 0)) if offset == 0 else 0,
            int(usage.get("completion_tokens", 0)) if offset == 0 else 0,
            int(usage.get("thoughts_tokens", 0)) if offset == 0 else 0,
            int(usage.get("total_tokens", 0)) if offset == 0 else 0,
        )
        await asyncio.sleep(0)
