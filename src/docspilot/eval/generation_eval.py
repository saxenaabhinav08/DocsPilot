"""Synthetic-only checks for the grounded generation evaluation path."""

from __future__ import annotations

import asyncio
import json
import math
import re
import statistics
import time
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from docspilot.generation.grounding import INSUFFICIENT_CONTEXT_SENTINEL
from docspilot.generation.providers import GenerationCache, GenerationRequest, ProviderChunk
from docspilot.generation.service import answer_events
from docspilot.ingest.models import Chunk
from docspilot.retrieval.models import RetrievalResult, ScoredChunk

REPORT_LABEL = "SYNTHETIC-ONLY GENERATION EVALUATION"
LIMITATION = (
    "This report evaluates generation evaluation infrastructure using controlled synthetic "
    "responses. It does not measure the answer quality, hallucination rate or faithfulness "
    "of an actual language model."
)


class SemanticExpectations(BaseModel):
    """Optional fixture labels; these are not outputs from an automatic semantic judge."""

    model_config = ConfigDict(extra="forbid")

    answer_correctness: bool | None = None
    evidence_faithfulness: bool | None = None
    claim_level_grounding: bool | None = None
    unsupported_claims: bool | None = None
    answer_completeness: bool | None = None
    citation_entailment: bool | None = None
    abstention_appropriateness: (
        Literal["appropriate", "over_abstention", "answered_without_sufficient_evidence"] | None
    ) = None


class SyntheticCase(BaseModel):
    """One controlled response scenario with an explicit expected observation."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    context_text: str = Field(min_length=1)
    response_text: str | None = None
    failure: Literal["provider_error", "timeout", "malformed_response"] | None = None
    evidence_sufficient: bool | None = None
    expected_outcome: Literal[
        "answered",
        "citation_refused",
        "abstained",
        "empty_response",
        "provider_error",
        "timeout",
        "malformed_response",
    ]
    semantic_expectations: SemanticExpectations | None = None


class _SyntheticGenerator:
    """Test double for the existing Generator interface; it never opens a connection."""

    provider = "synthetic-fixture"
    model = "controlled-response"
    thinking_config: dict[str, str | int] | None = None

    def __init__(self, case: SyntheticCase) -> None:
        self.case = case

    async def stream(self, request: GenerationRequest) -> AsyncIterator[ProviderChunk]:
        del request
        if self.case.failure == "provider_error":
            raise RuntimeError("controlled synthetic provider exception")
        if self.case.failure == "timeout":
            raise TimeoutError("controlled synthetic timeout")
        if self.case.failure == "malformed_response":
            yield ProviderChunk(cast(str, 42))
            return
        if self.case.response_text:
            yield ProviderChunk(self.case.response_text)


class _SyntheticCache:
    """In-memory implementation of the generation cache interface for fixtures."""

    def __init__(self) -> None:
        self.values: dict[str, tuple[str, dict[str, int]]] = {}

    @staticmethod
    def key(provider: str, request: GenerationRequest) -> str:
        return GenerationCache.key(provider, request)

    def get(self, key: str) -> tuple[str, dict[str, int]] | None:
        return self.values.get(key)

    def put(self, key: str, response: str, usage: dict[str, int]) -> None:
        self.values[key] = (response, usage)

    def delete(self, key: str) -> None:
        self.values.pop(key, None)


def synthetic_cases() -> list[SyntheticCase]:
    """Return deterministic cases A–M using fictional documentation evidence."""
    evidence = "The fixture setting `cache_enabled` defaults to false."
    return [
        SyntheticCase(
            case_id="A-supported-answer",
            question="What is the cache default?",
            context_text=evidence,
            response_text="`cache_enabled` defaults to false [1].",
            expected_outcome="answered",
            evidence_sufficient=True,
            semantic_expectations=SemanticExpectations(
                answer_correctness=True, evidence_faithfulness=True
            ),
        ),
        SyntheticCase(
            case_id="B-fabricated-citation",
            question="What is the cache default?",
            context_text=evidence,
            response_text="It defaults to false [9].",
            expected_outcome="citation_refused",
            evidence_sufficient=True,
        ),
        SyntheticCase(
            case_id="C-missing-citation",
            question="What is the cache default?",
            context_text=evidence,
            response_text="It defaults to false.",
            expected_outcome="citation_refused",
            evidence_sufficient=True,
        ),
        SyntheticCase(
            case_id="D-wrong-answer-valid-citation",
            question="What is the cache default?",
            context_text=evidence,
            response_text="It defaults to true [1].",
            expected_outcome="answered",
            evidence_sufficient=True,
            semantic_expectations=SemanticExpectations(
                answer_correctness=False, citation_entailment=False
            ),
        ),
        SyntheticCase(
            case_id="E-unsupported-claim",
            question="What is the cache default?",
            context_text=evidence,
            response_text="It defaults to false and encrypts every file [1].",
            expected_outcome="answered",
            evidence_sufficient=True,
            semantic_expectations=SemanticExpectations(
                unsupported_claims=True, claim_level_grounding=False
            ),
        ),
        SyntheticCase(
            case_id="F-appropriate-abstention",
            question="Which cache backend is used?",
            context_text=evidence,
            response_text=INSUFFICIENT_CONTEXT_SENTINEL,
            expected_outcome="abstained",
            evidence_sufficient=False,
            semantic_expectations=SemanticExpectations(abstention_appropriateness="appropriate"),
        ),
        SyntheticCase(
            case_id="G-over-abstention",
            question="What is the cache default?",
            context_text=evidence,
            response_text=INSUFFICIENT_CONTEXT_SENTINEL,
            expected_outcome="abstained",
            evidence_sufficient=True,
            semantic_expectations=SemanticExpectations(
                abstention_appropriateness="over_abstention"
            ),
        ),
        SyntheticCase(
            case_id="H-answer-insufficient-evidence",
            question="Which cache backend is used?",
            context_text=evidence,
            response_text="The backend is Redis [1].",
            expected_outcome="answered",
            evidence_sufficient=False,
            semantic_expectations=SemanticExpectations(
                abstention_appropriateness="answered_without_sufficient_evidence"
            ),
        ),
        SyntheticCase(
            case_id="I-incomplete-answer",
            question="State the default and its consequence.",
            context_text=evidence,
            response_text="It defaults to false [1], and",
            expected_outcome="answered",
            evidence_sufficient=True,
            semantic_expectations=SemanticExpectations(answer_completeness=False),
        ),
        SyntheticCase(
            case_id="J-empty-response",
            question="What is the cache default?",
            context_text=evidence,
            response_text="",
            expected_outcome="empty_response",
            evidence_sufficient=True,
        ),
        SyntheticCase(
            case_id="K-provider-exception",
            question="What is the cache default?",
            context_text=evidence,
            failure="provider_error",
            expected_outcome="provider_error",
            evidence_sufficient=True,
        ),
        SyntheticCase(
            case_id="L-timeout",
            question="What is the cache default?",
            context_text=evidence,
            failure="timeout",
            expected_outcome="timeout",
            evidence_sufficient=True,
        ),
        SyntheticCase(
            case_id="M-malformed-response-chunk",
            question="What is the cache default?",
            context_text=evidence,
            failure="malformed_response",
            expected_outcome="malformed_response",
            evidence_sufficient=True,
        ),
    ]


def _sse_event(raw: str) -> tuple[str, dict[str, object]]:
    """Parse the stable single-event SSE representation emitted by answer_events."""
    lines = raw.splitlines()
    event = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
    data = next(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("generation service emitted a non-object event payload")
    return event, value


async def _run_case(case: SyntheticCase, cache: GenerationCache) -> dict[str, object]:
    """Exercise the existing generation and citation-validation path with a fake generator."""
    chunk = Chunk(
        id=f"fixture-{case.case_id}",
        text=case.context_text,
        source="fastapi",
        url="https://fixture.invalid/guide",
        heading_path=("Synthetic guide",),
        version="fixture",
        license="CC0",
        content_hash="0" * 64,
    )
    retrieval = RetrievalResult(
        query=case.question,
        rewritten_query=case.question,
        chunks=[ScoredChunk(chunk, 1.0)],
        timings={"retrieve": 0.001},
        source_counts={"fastapi": 1},
    )
    started = time.perf_counter()
    events: list[tuple[str, dict[str, object]]] = []
    async for raw in answer_events(
        case.question,
        retrieval,
        generator=_SyntheticGenerator(case),
        cache=cache,
        temperature=0.0,
        max_output_tokens=64,
        context_token_budget=2000,
        request_started=started,
    ):
        events.append(_sse_event(raw))
    final = next((payload for name, payload in events if name == "final"), None)
    refusal = next((payload for name, payload in events if name == "refusal"), None)
    usage = next((payload for name, payload in events if name == "usage"), {})
    error_event = next((payload for name, payload in events if name == "error"), None)
    if final is not None:
        observed = "answered"
        citations = final.get("citations", [])
        citation_valid = bool(citations)
        source_consistent = (
            all(
                isinstance(citation, dict)
                and citation.get("source") == "fastapi"
                and citation.get("url") == "https://fixture.invalid/guide"
                for citation in citations
            )
            if isinstance(citations, list)
            else False
        )
    elif refusal is not None and case.response_text == INSUFFICIENT_CONTEXT_SENTINEL:
        observed, citation_valid, source_consistent = "abstained", False, None
    elif error_event is not None:
        observed = case.failure or "provider_error"
        citation_valid, source_consistent = False, None
    elif not case.response_text:
        observed, citation_valid, source_consistent = "empty_response", False, None
    else:
        observed, citation_valid, source_consistent = "citation_refused", False, None
    return {
        "case_id": case.case_id,
        "question": case.question,
        "expected_outcome": case.expected_outcome,
        "observed_outcome": observed,
        "mechanical_expectation_met": observed == case.expected_outcome,
        "response_chars": len(case.response_text or ""),
        "citation_reference_valid": citation_valid,
        "citation_source_consistent": source_consistent,
        "evidence_sufficient_expectation": case.evidence_sufficient,
        "semantic_expectations": (
            case.semantic_expectations.model_dump(exclude_none=True)
            if case.semantic_expectations is not None
            else None
        ),
        "semantic_expectation_provenance": (
            "controlled_synthetic_fixture" if case.semantic_expectations is not None else None
        ),
        "retrieval_ms": usage.get("retrieval_ms"),
        "generation_ms": usage.get("generate_ms"),
        "ttft_ms": usage.get("ttft_ms"),
        "service_event_sequence": [name for name, _payload in events],
        "response_boundary": (
            "ProviderChunk.text was a non-string value; answer_events caught the TypeError and "
            "emitted an error event. This exercises the generator-to-answer-processing boundary, "
            "not the HTTP adapter parser."
            if case.failure == "malformed_response"
            else None
        ),
        "error_class": (
            case.failure
            if observed in ("provider_error", "timeout", "malformed_response")
            else None
        ),
    }


async def _execute(cases: list[SyntheticCase]) -> list[dict[str, object]]:
    """Run cases with the production service and disposable in-memory cache only."""
    results: list[dict[str, object]] = []
    for case in cases:
        cache = cast(GenerationCache, _SyntheticCache())
        results.append(await _run_case(case, cache))
    return results


def evaluate_cases(cases: list[SyntheticCase]) -> dict[str, Any]:
    """Validate and evaluate synthetic cases; invalid structure raises before execution."""
    if not cases:
        raise ValueError("synthetic evaluation input must contain at least one case")
    ids = [case.case_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("synthetic evaluation case IDs must be unique")
    for case in cases:
        if (case.failure is None) == (case.response_text is None):
            raise ValueError(f"case {case.case_id} must define exactly one response or failure")
        if case.failure is not None and case.expected_outcome != case.failure:
            raise ValueError(f"case {case.case_id} failure and expected outcome disagree")
    results = asyncio.run(_execute(cases))
    counts = Counter(str(result["observed_outcome"]) for result in results)
    execution_failures = counts["provider_error"] + counts["timeout"] + counts["malformed_response"]
    valid_terminal_responses = sum(
        result["observed_outcome"] in ("answered", "citation_refused", "abstained")
        for result in results
    )
    mechanical_agreement = sum(bool(result["mechanical_expectation_met"]) for result in results)
    unexpected_outcomes = [
        str(result["case_id"]) for result in results if not result["mechanical_expectation_met"]
    ]
    substantive = [
        case
        for case in cases
        if case.response_text and case.response_text != INSUFFICIENT_CONTEXT_SENTINEL
    ]
    citation_valid_count = sum(bool(result["citation_reference_valid"]) for result in results)
    source_consistent_count = sum(
        result["citation_source_consistent"] is True for result in results
    )
    citation_missing_count = sum(
        bool(case.response_text) and not re.search(r"\[\d+\]", case.response_text or "")
        for case in substantive
    )
    citation_unknown_count = sum(
        bool(case.response_text)
        and bool(re.search(r"\[\d+\]", case.response_text or ""))
        and not bool(result["citation_reference_valid"])
        for case, result in zip(cases, results, strict=True)
        if case in substantive
    )
    behavior_eligible = sum(
        case.evidence_sufficient is not None
        and result["observed_outcome"] in ("answered", "abstained")
        for case, result in zip(cases, results, strict=True)
    )
    semantic_coverage: dict[str, int] = {}
    semantic_names = tuple(SemanticExpectations.model_fields)
    for name in semantic_names:
        semantic_coverage[name] = sum(
            case.semantic_expectations is not None
            and getattr(case.semantic_expectations, name) is not None
            for case in cases
        )
    latencies = [
        float(value)
        for result in results
        if isinstance((value := result["generation_ms"]), int | float)
    ]
    return {
        "report_schema_version": "1.0",
        "execution_mode": "synthetic-only",
        "label": REPORT_LABEL,
        "limitations": [
            LIMITATION,
            "No external LLM request was made; synthetic timings are local harness timings.",
        ],
        "configuration": {
            "case_count": len(cases),
            "provider_execution": False,
            "retrieval_execution": False,
        },
        "case_provenance": {
            "kind": "controlled synthetic fixture",
            "context": "fictional local documentation text, not a pinned or indexed source",
            "case_ids": ids,
        },
        "metrics": {
            "total_cases": len(cases),
            "attempted_cases": len(results),
            "completed_executions": len(results) - execution_failures,
            "execution_failures": execution_failures,
            "provider_errors": counts["provider_error"],
            "timeouts": counts["timeout"],
            "empty_responses": counts["empty_response"],
            "malformed_responses": counts["malformed_response"],
            "invalid_responses": counts["empty_response"] + counts["malformed_response"],
            "citation_refusals": counts["citation_refused"],
            "explicit_abstentions": counts["abstained"],
            "valid_response_rate": {
                "numerator": valid_terminal_responses,
                "denominator": len(results),
                "rate": valid_terminal_responses / len(results) if results else None,
            },
            "citation_applicable_answered_cases": len(substantive),
            "citation_reference_valid_cases": citation_valid_count,
            "citation_reference_validity_rate": citation_valid_count / len(substantive)
            if substantive
            else None,
            "citation_source_consistency": {
                "numerator": source_consistent_count,
                "denominator": citation_valid_count,
                "rate": source_consistent_count / citation_valid_count
                if citation_valid_count
                else None,
            },
            "exact_evidence_presence": {
                "available": False,
                "reason": (
                    "the existing answer response contract does not carry exact evidence spans"
                ),
            },
            "missing_citation_cases": citation_missing_count,
            "missing_citation_rate": citation_missing_count / len(substantive)
            if substantive
            else None,
            "unknown_citation_cases": citation_unknown_count,
            "unknown_citation_rate": citation_unknown_count / len(substantive)
            if substantive
            else None,
            "answered_count": counts["answered"],
            "abstained_count": counts["abstained"],
            "behavioral_eligible_cases": behavior_eligible,
            "appropriate_abstention_cases": sum(
                case.semantic_expectations is not None
                and case.semantic_expectations.abstention_appropriateness == "appropriate"
                for case in cases
            ),
            "over_abstention_cases": sum(
                case.semantic_expectations is not None
                and case.semantic_expectations.abstention_appropriateness == "over_abstention"
                for case in cases
            ),
            "answered_insufficient_evidence_cases": sum(
                case.semantic_expectations is not None
                and case.semantic_expectations.abstention_appropriateness
                == "answered_without_sufficient_evidence"
                for case in cases
            ),
            "behavioral_rates": {
                "appropriate_abstention": (
                    sum(
                        case.semantic_expectations is not None
                        and case.semantic_expectations.abstention_appropriateness == "appropriate"
                        for case in cases
                    )
                    / behavior_eligible
                    if behavior_eligible
                    else None
                ),
                "over_abstention": (
                    sum(
                        case.semantic_expectations is not None
                        and case.semantic_expectations.abstention_appropriateness
                        == "over_abstention"
                        for case in cases
                    )
                    / behavior_eligible
                    if behavior_eligible
                    else None
                ),
                "answered_insufficient_evidence": (
                    sum(
                        case.semantic_expectations is not None
                        and case.semantic_expectations.abstention_appropriateness
                        == "answered_without_sufficient_evidence"
                        for case in cases
                    )
                    / behavior_eligible
                    if behavior_eligible
                    else None
                ),
            },
            "mechanical_expectation_agreement": {
                "numerator": mechanical_agreement,
                "denominator": len(results),
            },
            "unexpected_outcome_case_ids": unexpected_outcomes,
            "semantic_assessment_coverage": semantic_coverage,
            "semantic_assessment_coverage_denominator": len(cases),
            "semantic_assessment_provenance": "fixture labels only; no semantic judging performed",
            "external_llm_requests": 0,
            "generation_latency_ms": {
                "count": len(latencies),
                "median": statistics.median(latencies) if latencies else None,
                "p95": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]
                if latencies
                else None,
                "values": latencies,
                "meaning": "local synthetic harness time; not provider latency",
            },
        },
        "per_case": results,
        "exclusions": [],
    }


def markdown_summary(report: dict[str, Any]) -> str:
    """Render a concise summary, keeping fixture labels separate from model metrics."""
    metrics = report["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError("report metrics must be an object")
    valid_rate = metrics["valid_response_rate"]
    citation_rate = metrics["citation_reference_validity_rate"]
    latency = metrics["generation_latency_ms"]
    citation_rate_text = "unavailable" if citation_rate is None else f"{citation_rate:.1%}"
    latency_median = "unavailable" if latency["median"] is None else f"{latency['median']:.3f} ms"
    latency_p95 = "unavailable" if latency["p95"] is None else f"{latency['p95']:.3f} ms"
    semantic_coverage = metrics["semantic_assessment_coverage"]
    coverage_text = ", ".join(
        f"{name} {count}/{metrics['semantic_assessment_coverage_denominator']}"
        for name, count in semantic_coverage.items()
    )
    rows = [
        "# M4C.1 Synthetic Generation Evaluation",
        "",
        f"> {LIMITATION}",
        "",
        "## Method",
        "",
        "Controlled A–M responses were passed through the existing `answer_events` and citation-",
        "validation path. A fake generator yielded fixed text, a controlled exception, or a",
        "malformed `ProviderChunk`; no HTTP adapter, real provider, retrieval service, or dataset",
        "loader was constructed. Case M violates the `ProviderChunk.text: str` contract; the",
        "answer-processing path catches its TypeError and emits an error event. This does not",
        "exercise the HTTP adapter's response parser.",
        "",
        "## Results",
        "",
        f"- Cases: {metrics['total_cases']} attempted; "
        f"{metrics['completed_executions']} completed; {metrics['execution_failures']} failures "
        f"({metrics['provider_errors']} provider exception, {metrics['timeouts']} timeout, "
        f"{metrics['malformed_responses']} malformed response).",
        f"- Valid terminal responses: {valid_rate['numerator']}/{valid_rate['denominator']} "
        f"({valid_rate['rate']:.1%}).",
        f"- Invalid responses: {metrics['invalid_responses']} "
        f"(empty {metrics['empty_responses']}, malformed {metrics['malformed_responses']}); "
        f"citation refusals: {metrics['citation_refusals']}; explicit abstentions: "
        f"{metrics['explicit_abstentions']}.",
        f"- Mechanical expectation agreement: "
        f"{metrics['mechanical_expectation_agreement']['numerator']}/"
        f"{metrics['mechanical_expectation_agreement']['denominator']}",
        f"- Answered: {metrics['answered_count']}; abstained: {metrics['abstained_count']}.",
        f"- Citation reference validity: {metrics['citation_reference_valid_cases']}/"
        f"{metrics['citation_applicable_answered_cases']} "
        f"({citation_rate_text}) applicable answered responses.",
        f"- Citation problems: missing {metrics['missing_citation_cases']}; "
        f"unknown IDs {metrics['unknown_citation_cases']}.",
        f"- Semantic fixture-label coverage (assessed/total): {coverage_text}. These are fixture "
        "labels, not model-accuracy results.",
        f"- Synthetic orchestration latency: median {latency_median}; P95 {latency_p95} "
        "(not provider latency).",
        f"- External LLM requests: {metrics['external_llm_requests']}.",
        "",
        "## Case outcomes",
        "",
        "| Case | Expected | Observed | Mechanical match | Semantic fixture label |",
        "|---|---|---|---:|---|",
    ]
    per_case = report["per_case"]
    if isinstance(per_case, list):
        for case in per_case:
            semantics = case["semantic_expectations"]
            semantic_text = (
                json.dumps(semantics, sort_keys=True) if semantics is not None else "unassessed"
            )
            rows.append(
                f"| {case['case_id']} | {case['expected_outcome']} | {case['observed_outcome']} | "
                f"{'yes' if case['mechanical_expectation_met'] else 'no'} | {semantic_text}|"
            )
    rows.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "Expected negative cases (citation refusal, abstention, provider error, timeout) are",
            "not unexpected evaluator failures. Fixture semantic fields are labels supplied by",
            "this test suite, not measured model quality. Citation ID validity, source consistency",
            "and grounding flags do not establish semantic support or entailment.",
            "",
            "## Next step",
            "",
            "M4C.2 requires separate owner approval. Use an approved request budget and selected",
            "provider configuration; quota and free-tier eligibility remain unverified.",
            "",
        ]
    )
    return "\n".join(rows)


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Write JSON and Markdown artifacts to a new directory without replacing prior reports."""
    if output_dir.exists():
        raise FileExistsError(f"generation evaluation output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    json_path = output_dir / "results.json"
    markdown_path = output_dir / "summary.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(markdown_summary(report), encoding="utf-8")
    return json_path, markdown_path


def run_synthetic_evaluation(output_dir: Path) -> dict[str, Any]:
    """Run deterministic synthetic cases and write a new report directory."""
    report = evaluate_cases(synthetic_cases())
    write_report(report, output_dir)
    return report
