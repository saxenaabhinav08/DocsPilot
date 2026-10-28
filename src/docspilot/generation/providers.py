"""Provider adapters, local rate limiting, and persistent generation cache."""

import asyncio
import hashlib
import json
import sqlite3
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx


@dataclass(frozen=True)
class GenerationRequest:
    """A provider-neutral request and its cache-relevant parameters."""

    prompt: str
    system: str
    model: str
    temperature: float
    max_output_tokens: int


@dataclass(frozen=True)
class ProviderChunk:
    """A generated text fragment and optional provider token usage."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Generator(Protocol):
    """Provider interface consumed by the grounding pipeline."""

    provider: str
    model: str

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

    async def stream(self, request: GenerationRequest) -> AsyncIterator[ProviderChunk]:
        """Stream provider text and usage, retrying rate limits before output begins."""
        if self.provider == "gemini":
            url = f"{self.endpoint}/models/{self.model}:streamGenerateContent?alt=sse"
            headers = {"x-goog-api-key": self.api_key}
            body: dict[str, object] = {
                "systemInstruction": {"parts": [{"text": request.system}]},
                "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
                "generationConfig": {
                    "temperature": request.temperature,
                    "max_output_tokens": request.max_output_tokens,
                },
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
                "temperature": request.temperature,
                "max_tokens": request.max_output_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        for attempt in range(self.max_retries + 1):
            await self.limiter.acquire()
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, transport=self.transport
                ) as client:
                    async with client.stream("POST", url, headers=headers, json=body) as response:
                        if (
                            response.status_code in {429, 500, 502, 503, 504}
                            and attempt < self.max_retries
                        ):
                            await asyncio.sleep(min(2**attempt, 8))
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
                                candidates = parsed.get("candidates", [])
                                text = (
                                    "".join(
                                        part.get("text", "")
                                        for part in candidates[0]
                                        .get("content", {})
                                        .get("parts", [])
                                    )
                                    if candidates
                                    else ""
                                )
                                metadata = parsed.get("usageMetadata", {})
                                chunk = ProviderChunk(
                                    text,
                                    int(metadata.get("promptTokenCount", 0)),
                                    int(metadata.get("candidatesTokenCount", 0)),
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
                            if chunk.text or chunk.prompt_tokens or chunk.completion_tokens:
                                yield chunk
                        return
            except httpx.HTTPStatusError:
                raise
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(min(2**attempt, 8))
