"""Provider adapters, local rate limiting, and persistent generation cache."""

import asyncio
import hashlib
import json
import sqlite3
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx


@dataclass(frozen=True)
class GenerationRequest:
    """A provider-neutral request and its cache-relevant parameters."""

    prompt: str
    system: str
    model: str
    temperature: float | None
    max_output_tokens: int
    thinking_config: dict[str, str | int] | None = None


@dataclass(frozen=True)
class ProviderChunk:
    """A generated text fragment and optional provider token usage."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0


class GenerationTruncationError(RuntimeError):
    """Provider stopped at its output cap before finishing the answer."""

    def __init__(
        self,
        *,
        finish_reason: str,
        prompt_tokens: int,
        completion_tokens: int,
        thoughts_tokens: int,
        total_tokens: int,
        text_chars: int,
    ) -> None:
        """Preserve safe completion diagnostics without retaining response text."""
        self.finish_reason = finish_reason
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.thoughts_tokens = thoughts_tokens
        self.total_tokens = total_tokens
        self.text_chars = text_chars
        super().__init__(
            f"Gemini generation truncated (finishReason={finish_reason}, "
            f"text_chars={text_chars}, thoughtsTokenCount={thoughts_tokens}, "
            "maxOutputTokens was reached); increase output capacity or lower thinking."
        )


class ProviderBudgetExhausted(RuntimeError):
    """Raised before transport dispatch when a shared provider-attempt budget is exhausted."""


@dataclass
class ProviderAttemptBudget:
    """Concurrency-safe lifetime budget for outbound provider transport attempts.

    Reservation happens immediately before ``httpx`` dispatch. Reserved attempts are never
    refunded, including cancellation between reservation and transport dispatch. This is
    conservative local accounting and does not prove remote receipt or billing.
    """

    maximum: int
    consumed: int = 0
    dispatched: int = 0
    successful: int = 0
    failed: int = 0
    blocked: int = 0
    cache_hits: int = 0
    logical_requests: int = 0
    outcomes: list[dict[str, object]] = field(default_factory=list)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.maximum < 0:
            raise ValueError("provider attempt budget must be non-negative")

    async def reserve(self, provider: str, model: str, classification: str) -> int:
        """Atomically reserve one attempt, or fail before any outbound request."""
        async with self._lock:
            if self.consumed >= self.maximum:
                self.blocked += 1
                raise ProviderBudgetExhausted(
                    f"Provider attempt budget exhausted ({self.consumed}/{self.maximum})"
                )
            self.consumed += 1
            attempt = self.consumed
            self.outcomes.append(
                {
                    "provider": provider,
                    "model": model,
                    "attempt": attempt,
                    "classification": classification,
                    "outcome": "reserved",
                }
            )
            return attempt

    async def mark_dispatched(self, attempt: int) -> None:
        """Record that local code entered the HTTP dispatch call."""
        async with self._lock:
            self.dispatched += 1
            self._update(attempt, "dispatched")

    async def finish(self, attempt: int, outcome: str) -> None:
        """Record a local transport outcome without implying provider-side receipt."""
        async with self._lock:
            if outcome == "success":
                self.successful += 1
            else:
                self.failed += 1
            self._update(attempt, outcome)

    async def record_logical_request(self) -> None:
        """Count one logical generation request using this shared budget."""
        async with self._lock:
            self.logical_requests += 1

    async def record_cache_hit(self) -> None:
        """Record a cache response that bypassed provider transport."""
        async with self._lock:
            self.cache_hits += 1

    def snapshot(self) -> dict[str, object]:
        """Return secret-free accounting suitable for an evaluation report."""
        return {
            "configured_budget": self.maximum,
            "consumed_attempts": self.consumed,
            "remaining_attempts": self.maximum - self.consumed,
            "dispatched_attempts": self.dispatched,
            "successful_responses": self.successful,
            "failed_responses": self.failed,
            "cache_hits": self.cache_hits,
            "logical_requests": self.logical_requests,
            "budget_blocked_attempts": self.blocked,
            "attempts": [dict(item) for item in self.outcomes],
        }

    def _update(self, attempt: int, outcome: str) -> None:
        for record in self.outcomes:
            if record["attempt"] == attempt:
                record["outcome"] = outcome
                return


class Generator(Protocol):
    """Provider interface consumed by the grounding pipeline."""

    provider: str
    model: str
    thinking_config: dict[str, str | int] | None

    def stream(self, request: GenerationRequest) -> AsyncIterator[ProviderChunk]:
        """Stream completion fragments for one request."""


class RateLimiter:
    """Process-local sliding-window request limiter."""

    def __init__(self, requests_per_minute: int) -> None:
        """Initialize with a positive request limit."""
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be positive")
        self.requests_per_minute = requests_per_minute
        self._request_times: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request slot is available."""
        async with self._lock:
            now = time.monotonic()
            self._request_times = [t for t in self._request_times if now - t < 60.0]
            if len(self._request_times) >= self.requests_per_minute:
                await asyncio.sleep(max(0.0, 60.0 - (now - self._request_times[0])))
                now = time.monotonic()
                self._request_times = [t for t in self._request_times if now - t < 60.0]
            self._request_times.append(time.monotonic())


class GenerationCache:
    """SQLite cache storing complete generated text and usage, never plaintext keys."""

    def __init__(self, path: Path) -> None:
        """Create the cache table at the configured local path."""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS generations "
                "(cache_key TEXT PRIMARY KEY, response TEXT NOT NULL, usage TEXT NOT NULL)"
            )

    @staticmethod
    def key(provider: str, request: GenerationRequest) -> str:
        """Return a stable hash over provider, model, parameters, and prompt."""
        material = json.dumps(
            {
                "provider": provider,
                "model": request.model,
                "temperature": request.temperature,
                "max_output_tokens": request.max_output_tokens,
                "thinking_config": request.thinking_config,
                "system": request.system,
                "prompt": request.prompt,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def get(self, key: str) -> tuple[str, dict[str, int]] | None:
        """Return cached response and usage, if present."""
        with sqlite3.connect(self.path) as connection:
            row = connection.execute(
                "SELECT response, usage FROM generations WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        usage = json.loads(row[1])
        return str(row[0]), {str(name): int(value) for name, value in usage.items()}

    def put(self, key: str, response: str, usage: Mapping[str, int]) -> None:
        """Store a complete provider response and token usage."""
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO generations(cache_key, response, usage) VALUES (?, ?, ?)",
                (key, response, json.dumps(dict(usage), sort_keys=True)),
            )

    def delete(self, key: str) -> None:
        """Remove a cached response that fails current grounding validation."""
        with sqlite3.connect(self.path) as connection:
            connection.execute("DELETE FROM generations WHERE cache_key = ?", (key,))


class HttpGenerator:
    """OpenAI-compatible or Gemini REST streaming adapter using httpx."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        endpoint: str,
        api_key: str,
        rpm: int,
        timeout: float,
        max_retries: int,
        limiter: RateLimiter | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        thinking_config: dict[str, str | int] | None = None,
        attempt_budget: ProviderAttemptBudget | None = None,
    ) -> None:
        """Configure an HTTP provider without making a network request."""
        if not api_key:
            raise ValueError(f"Missing credentials for selected generator {provider}")
        self.provider = provider
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.limiter = limiter or RateLimiter(rpm)
        self.timeout = timeout
        self.max_retries = max_retries
        self.transport = transport
        self.thinking_config = thinking_config
        self.attempt_budget = attempt_budget

    async def stream(self, request: GenerationRequest) -> AsyncIterator[ProviderChunk]:
        """Stream provider text and usage, retrying rate limits before output begins."""
        if self.provider == "gemini":
            url = f"{self.endpoint}/models/{self.model}:streamGenerateContent?alt=sse"
            headers = {"x-goog-api-key": self.api_key}
            generation_config: dict[str, object] = {
                "maxOutputTokens": request.max_output_tokens,
            }
            if request.temperature is not None:
                generation_config["temperature"] = request.temperature
            if request.thinking_config is not None:
                generation_config["thinkingConfig"] = dict(request.thinking_config)
            body: dict[str, object] = {
                "systemInstruction": {"parts": [{"text": request.system}]},
                "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
                "generationConfig": generation_config,
            }
        else:
            url = f"{self.endpoint}/chat/completions"
            headers = {"Authorization": f"Bearer {self.api_key}"}
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": request.system},
                    {"role": "user", "content": request.prompt},
                ],
                "max_tokens": request.max_output_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if request.temperature is not None:
                body["temperature"] = request.temperature
        last_finish_reason: str | None = None
        last_usage: dict[str, object] = {}
        total_text_chars = 0
        for attempt in range(self.max_retries + 1):
            await self.limiter.acquire()
            reservation = (
                await self.attempt_budget.reserve(
                    self.provider,
                    self.model,
                    "retry" if attempt else "initial",
                )
                if self.attempt_budget is not None
                else None
            )
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, transport=self.transport
                ) as client:
                    if self.attempt_budget is not None and reservation is not None:
                        await self.attempt_budget.mark_dispatched(reservation)
                    async with client.stream("POST", url, headers=headers, json=body) as response:
                        if (
                            response.status_code in {429, 500, 502, 503, 504}
                            and attempt < self.max_retries
                        ):
                            await asyncio.sleep(min(2**attempt, 8))
                            if self.attempt_budget is not None and reservation is not None:
                                await self.attempt_budget.finish(reservation, "failed")
                            continue
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                break
                            parsed = json.loads(payload)
                            if self.provider == "gemini":
                                candidates = parsed.get("candidates") or []
                                candidate = candidates[-1] if candidates else {}
                                if candidate.get("finishReason") is not None:
                                    last_finish_reason = str(candidate["finishReason"])
                                metadata = parsed.get("usageMetadata")
                                if isinstance(metadata, dict):
                                    last_usage = metadata
                                content = candidate.get("content")
                                parts = content.get("parts") if isinstance(content, dict) else None
                                visible_parts = [
                                    part
                                    for part in (parts if isinstance(parts, list) else [])
                                    if isinstance(part, dict) and not part.get("thought", False)
                                ]
                                text = "".join(
                                    part.get("text", "")
                                    for part in visible_parts
                                    if isinstance(part.get("text", ""), str)
                                )
                                total_text_chars += len(text)
                                metadata = last_usage
                                if candidate.get("finishReason") or not text:
                                    import logging

                                    logging.getLogger(__name__).info(
                                        "gemini_stream_diagnostic finish_reason=%s "
                                        "text_chars=%s prompt_tokens=%s completion_tokens=%s "
                                        "thoughts_tokens=%s total_tokens=%s",
                                        candidate.get("finishReason"),
                                        len(text),
                                        _usage_int(metadata, "promptTokenCount"),
                                        _usage_int(metadata, "candidatesTokenCount"),
                                        _usage_int(metadata, "thoughtsTokenCount"),
                                        _usage_int(metadata, "totalTokenCount"),
                                    )
                                chunk = ProviderChunk(
                                    text,
                                    _usage_int(metadata, "promptTokenCount"),
                                    _usage_int(metadata, "candidatesTokenCount"),
                                    _usage_int(metadata, "thoughtsTokenCount"),
                                    _usage_int(metadata, "totalTokenCount"),
                                )
                            else:
                                choices = parsed.get("choices", [])
                                delta = choices[0].get("delta", {}) if choices else {}
                                usage = parsed.get("usage") or {}
                                chunk = ProviderChunk(
                                    str(delta.get("content") or ""),
                                    int(usage.get("prompt_tokens", 0)),
                                    int(usage.get("completion_tokens", 0)),
                                )
                            if (
                                chunk.text
                                or chunk.prompt_tokens
                                or chunk.completion_tokens
                                or chunk.thoughts_tokens
                                or chunk.total_tokens
                            ):
                                yield chunk
                if self.provider == "gemini" and last_finish_reason == "MAX_TOKENS":
                    raise GenerationTruncationError(
                        finish_reason=last_finish_reason,
                        prompt_tokens=_usage_int(last_usage, "promptTokenCount"),
                        completion_tokens=_usage_int(last_usage, "candidatesTokenCount"),
                        thoughts_tokens=_usage_int(last_usage, "thoughtsTokenCount"),
                        total_tokens=_usage_int(last_usage, "totalTokenCount"),
                        text_chars=total_text_chars,
                    )
                if self.attempt_budget is not None and reservation is not None:
                    await self.attempt_budget.finish(reservation, "success")
                return
            except httpx.HTTPStatusError:
                if self.attempt_budget is not None and reservation is not None:
                    await self.attempt_budget.finish(reservation, "failed")
                raise
            except (httpx.TimeoutException, httpx.TransportError) as error:
                if self.attempt_budget is not None and reservation is not None:
                    await self.attempt_budget.finish(
                        reservation,
                        "timeout" if isinstance(error, httpx.TimeoutException) else "failed",
                    )
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(min(2**attempt, 8))


def _usage_int(metadata: dict[str, object], key: str) -> int:
    """Read a non-negative integer usage field defensively from provider JSON."""
    value = metadata.get(key)
    return value if isinstance(value, int) and value >= 0 else 0


def gemini_thinking_config(
    model: str, *, thinking_level: str, thinking_budget: int | None
) -> dict[str, str | int]:
    """Choose exactly one model-supported Gemini thinking control."""
    normalized_model = model.lower()
    if normalized_model.startswith("gemini-2.5-"):
        if thinking_budget is None:
            thinking_budget = 128 if "-pro" in normalized_model else 0
        if "-pro" in normalized_model:
            if thinking_budget != -1 and not 128 <= thinking_budget <= 32768:
                raise ValueError(
                    "Gemini 2.5 Pro thinking budget must be -1 or between 128 and 32768"
                )
        elif "flash-lite" in normalized_model:
            if thinking_budget not in {-1, 0} and thinking_budget < 512:
                raise ValueError("Gemini 2.5 Flash-Lite budget must be 0, -1, or at least 512")
        elif thinking_budget != -1 and not 0 <= thinking_budget <= 24576:
            raise ValueError("Gemini 2.5 Flash thinking budget must be -1 or between 0 and 24576")
        return {"thinkingBudget": thinking_budget}

    allowed_levels = {"low", "medium", "high"}
    if normalized_model.startswith(("gemini-3.6-", "gemini-3.5-", "gemini-3-flash")):
        allowed_levels.add("minimal")
    selected_level = thinking_level
    if selected_level == "minimal" and selected_level not in allowed_levels:
        selected_level = "low"
    if selected_level not in allowed_levels:
        choices = ", ".join(sorted(allowed_levels))
        raise ValueError(f"Model {model!r} supports Gemini thinking levels: {choices}")
    return {"thinkingLevel": selected_level}
