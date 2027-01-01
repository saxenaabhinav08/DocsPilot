"""Controlled, budgeted generation evaluation without implicit live execution."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from docspilot.generation.providers import (
    GenerationCache,
    GenerationRequest,
    Generator,
    ProviderAttemptBudget,
)
from docspilot.generation.service import answer_events
from docspilot.retrieval.models import RetrievalResult

Strategy = Literal["hierarchical_rrf", "unified_global_rrf"]


class ControlledQuestion(BaseModel):
    """Evaluation input; reference material is retained only for report provenance."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str | None = None
    gold_evidence: tuple[str, ...] = ()
    source: str | None = None
    evaluation_status: Literal["exploratory", "finalized"] = "exploratory"


def load_controlled_questions(path: Path) -> list[ControlledQuestion]:
    """Load JSON or JSONL questions, accepting common fresh-question field names."""
    if not path.is_file():
        raise ValueError(f"Evaluation input does not exist: {path}")
    try:
        content = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            values = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            parsed = json.loads(content)
            values = parsed if isinstance(parsed, list) else parsed.get("questions")
        if not isinstance(values, list) or not values:
            raise ValueError("evaluation input must contain a nonempty question list")
        questions: list[ControlledQuestion] = []
        for value in values:
            if not isinstance(value, dict):
                raise ValueError("each input item must be an object")
            normalized = dict(value)
            if "question_id" not in normalized and "id" in normalized:
                normalized["question_id"] = normalized.pop("id")
            if "question" not in normalized and "query" in normalized:
                normalized["question"] = normalized.pop("query")
            questions.append(ControlledQuestion.model_validate(normalized))
    except (json.JSONDecodeError, OSError, TypeError) as error:
        raise ValueError(f"Invalid controlled evaluation input: {path}") from error
    if len({item.question_id for item in questions}) != len(questions):
        raise ValueError("controlled evaluation input has duplicate question IDs")
    return questions


def controlled_dry_run_plan(
    path: Path,
    config: ControlledEvaluationConfig,
    questions: Sequence[ControlledQuestion],
    output_dir: Path,
) -> dict[str, Any]:
    """Build a secret-free plan without constructing retrieval or provider components."""
    logical = len(questions) * len(config.strategies)
    return {
        "evaluation_mode": "exploratory",
        "input": str(path),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "question_count": len(questions),
        "provider": config.provider,
        "model": config.model,
        "retrieval_strategies": list(config.strategies),
        "planned_logical_requests": logical,
        "maximum_provider_attempts": config.max_provider_attempts,
        "request_timeout_seconds": config.timeout_seconds,
        "retries": 0,
        "fallback": "disabled",
        "evaluation_cache": "disabled",
        "output_directory": str(output_dir),
        "external_provider_requests": 0,
        "may_be_incomplete": config.max_provider_attempts < logical,
    }


class ControlledEvaluationConfig(BaseModel):
    """Fail-closed controls for an explicitly authorized evaluation run."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    max_provider_attempts: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    strategies: tuple[Strategy, ...] = ("unified_global_rrf",)
    retries: Literal[0] = 0
    fallback_enabled: Literal[False] = False
    cache_enabled: Literal[False] = False
    live_authorized: bool = False

    @model_validator(mode="after")
    def validate_strategies(self) -> ControlledEvaluationConfig:
        """Reject duplicate/empty arm selections before provider construction."""
        if not self.strategies or len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must contain one or two unique supported arms")
        if len(self.strategies) > 2:
            raise ValueError("at most two retrieval strategies are supported")
        return self


class RetrievalFactory(Protocol):
    """Build one deterministic retrieval result for a supplied question and arm."""

    def __call__(self, question: str, strategy: Strategy) -> RetrievalResult: ...


class GeneratorFactory(Protocol):
    """Construct an HTTP or fake generator with the run-owned budget."""

    def __call__(
        self, config: ControlledEvaluationConfig, budget: ProviderAttemptBudget
    ) -> Generator: ...


class _DisabledCache:
    """No-op cache ensuring controlled arms never share or touch persistent responses."""

    def key(self, provider: str, request: GenerationRequest) -> str:
        del provider, request
        return "controlled-cache-disabled"

    def get(self, key: str) -> None:
        del key
        return None

    def put(self, key: str, response: str, usage: dict[str, int]) -> None:
        del key, response, usage

    def delete(self, key: str) -> None:
        del key


class ResultPersistenceError(RuntimeError):
    """Raised when an incremental result cannot be durably appended."""


def _append_result(path: Path, record: dict[str, Any]) -> None:
    """Append and flush one JSONL result before the next arm can start."""
    try:
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        raise ResultPersistenceError("Could not persist controlled evaluation result") from error


def _event(raw: str) -> tuple[str, dict[str, Any]]:
    """Parse service SSE emitted by the existing answer pipeline."""
    lines = raw.splitlines()
    name = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
    data = json.loads(
        next(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
    )
    return name, data if isinstance(data, dict) else {}


def run_controlled_evaluation(
    questions: Sequence[ControlledQuestion],
    config: ControlledEvaluationConfig,
    *,
    retrieval_factory: RetrievalFactory,
    generator_factory: GeneratorFactory,
    output_dir: Path | None = None,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run question/strategy arms with one shared budget and isolated no-op cache.

    This function is deliberately inert unless ``live_authorized`` is true. Tests should
    inject a mock-transport generator; the function itself never reads credentials.
    """
    if not config.live_authorized:
        raise ValueError("controlled provider evaluation requires explicit live_authorized=true")
    if not questions:
        raise ValueError("controlled evaluation requires at least one question")
    if any(question.evaluation_status != "exploratory" for question in questions):
        raise ValueError("finalized dataset evaluation is not supported by this runner")
    if len({question.question_id for question in questions}) != len(questions):
        raise ValueError("question IDs must be unique")

    result_path: Path | None = None
    if output_dir is not None:
        if output_dir.exists():
            raise FileExistsError(f"Evaluation output already exists: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=False)
        result_path = output_dir / "results.jsonl"
        try:
            with result_path.open("x", encoding="utf-8", newline="\n"):
                pass
        except OSError as error:
            raise ResultPersistenceError("Could not initialize evaluation results") from error

    budget = ProviderAttemptBudget(config.max_provider_attempts)
    generator = generator_factory(config, budget)
    outcomes: list[dict[str, Any]] = []
    exhausted = False
    started = time.perf_counter()
    total_arms = len(questions) * len(config.strategies)
    for question in questions:
        for strategy in config.strategies:
            if exhausted:
                unattempted: dict[str, Any] = {
                    "question_id": question.question_id,
                    "question": question.question,
                    "strategy": strategy,
                    "outcome": "not_attempted",
                    "answer": None,
                    "partial_stream": None,
                    "citations": [],
                    "retrieved_context_ids": [],
                    "error_category": "budget_exhausted_before_dispatch",
                    "elapsed_ms": 0.0,
                    "provider_attempt_accounting": budget.snapshot(),
                }
                outcomes.append(unattempted)
                if result_path is not None:
                    _append_result(result_path, unattempted)
                continue
            retrieval = retrieval_factory(question.question, strategy)
            events: list[tuple[str, dict[str, Any]]] = []
            arm_started = time.perf_counter()

            async def collect(
                current_question: str = question.question,
                current_retrieval: RetrievalResult = retrieval,
                current_started: float = arm_started,
                current_events: list[tuple[str, dict[str, Any]]] = events,
            ) -> None:
                async for value in answer_events(
                    current_question,
                    current_retrieval,
                    generator=generator,
                    fallback_generators=(),
                    cache=cast(GenerationCache, _DisabledCache()),
                    temperature=0.0,
                    max_output_tokens=1024,
                    context_token_budget=6000,
                    request_started=current_started,
                ):
                    current_events.append(_event(value))

            import asyncio

            asyncio.run(collect())
            event_names = [name for name, _ in events]
            final = next((payload for name, payload in events if name == "final"), None)
            sources = next((payload for name, payload in events if name == "sources"), {})
            partial_stream = "".join(
                str(payload.get("text", "")) for name, payload in events if name == "token"
            )
            outcome = (
                "budget_exhausted"
                if "budget_exhausted" in event_names
                else "provider_failure"
                if "error" in event_names
                else "abstention"
                if "refusal" in event_names
                else "valid_answer"
                if final is not None
                else "invalid_response"
            )
            record = {
                "question_id": question.question_id,
                "question": question.question,
                "strategy": strategy,
                "outcome": outcome,
                "answer": final.get("answer") if final else None,
                "partial_stream": partial_stream if final is None else None,
                "citations": final.get("citations", []) if final else [],
                "retrieved_context_ids": [str(item.chunk.id) for item in retrieval.chunks],
                "retrieved_sources": sources.get("items", []),
                "error_category": (
                    "provider_budget_exhausted"
                    if outcome == "budget_exhausted"
                    else "provider_or_stream_error"
                    if outcome == "provider_failure"
                    else None
                ),
                "elapsed_ms": (time.perf_counter() - arm_started) * 1000,
                "provider_attempt_accounting": budget.snapshot(),
            }
            outcomes.append(record)
            if result_path is not None:
                _append_result(result_path, record)
            if outcome == "budget_exhausted":
                exhausted = True
    accounting = budget.snapshot()
    completed = sum(item["outcome"] != "not_attempted" for item in outcomes)
    report = {
        "run_id": str(uuid.uuid4()),
        "run_schema_version": "1.0",
        "provider": config.provider,
        "model": config.model,
        "strategies": list(config.strategies),
        "input_sha256": (run_metadata or {}).get("input_sha256"),
        "timeout_seconds": config.timeout_seconds,
        "retries": 0,
        "fallback_enabled": False,
        "cache_enabled": False,
        "evaluation_status": "exploratory",
        "mocked_provider": bool((run_metadata or {}).get("mocked_provider", False)),
        "status": (
            "incomplete_budget_exhausted"
            if exhausted
            else "incomplete_provider_failure"
            if any(item["outcome"] == "provider_failure" for item in outcomes)
            else "completed"
        ),
        "configured_arms": total_arms,
        "completed_arms": completed,
        "unattempted_arms": total_arms - completed,
        "elapsed_ms": (time.perf_counter() - started) * 1000,
        "budget": accounting,
        "outcomes": outcomes,
    }
    if output_dir is not None:
        summary_path = output_dir / "summary.json"
        temporary_path = output_dir / "summary.json.tmp"
        temporary_path.write_text(
            json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, summary_path)
    return report
