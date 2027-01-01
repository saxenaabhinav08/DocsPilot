"""Offline tests for the synthetic-only generation evaluator."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from docspilot import cli
from docspilot.eval.generation_eval import (
    SyntheticCase,
    evaluate_cases,
    markdown_summary,
    synthetic_cases,
    write_report,
)
from docspilot.generation import providers


def _cases_by_id() -> dict[str, SyntheticCase]:
    return {case.case_id: case for case in synthetic_cases()}


def _block_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("external provider adapter constructed during synthetic evaluation")

    monkeypatch.setattr(providers.HttpGenerator, "__init__", blocked)
    monkeypatch.setattr(httpx, "AsyncClient", blocked)


def test_synthetic_success_and_mechanical_citation_outcomes_are_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_provider(monkeypatch)
    report = evaluate_cases(synthetic_cases())
    metrics = report["metrics"]
    assert report["execution_mode"] == "synthetic-only"
    assert metrics["total_cases"] == metrics["attempted_cases"] == 13
    assert metrics["completed_executions"] == 10
    assert metrics["execution_failures"] == 3
    assert metrics["provider_errors"] == 1
    assert metrics["timeouts"] == 1
    assert metrics["empty_responses"] == 1
    assert metrics["malformed_responses"] == 1
    assert metrics["citation_refusals"] == 2
    assert metrics["explicit_abstentions"] == 2
    assert metrics["external_llm_requests"] == 0
    assert metrics["generation_latency_ms"]["count"] == 10
    assert metrics["generation_latency_ms"]["median"] >= 0
    assert metrics["generation_latency_ms"]["p95"] >= 0
    assert metrics["mechanical_expectation_agreement"] == {"numerator": 13, "denominator": 13}
    assert metrics["valid_response_rate"] == {
        "numerator": 9,
        "denominator": 13,
        "rate": 9 / 13,
    }
    assert metrics["citation_applicable_answered_cases"] == 7
    assert metrics["citation_reference_valid_cases"] == 5
    assert metrics["citation_reference_validity_rate"] == 5 / 7
    results = {case["case_id"]: case for case in report["per_case"]}
    assert results["A-supported-answer"]["observed_outcome"] == "answered"
    assert results["B-fabricated-citation"]["observed_outcome"] == "citation_refused"
    assert results["C-missing-citation"]["observed_outcome"] == "citation_refused"


def test_valid_citation_does_not_mark_synthetic_wrong_answer_as_correct() -> None:
    wrong = _cases_by_id()["D-wrong-answer-valid-citation"]
    report = evaluate_cases([wrong])
    case = report["per_case"][0]
    assert case["observed_outcome"] == "answered"
    assert case["citation_reference_valid"] is True
    assert case["semantic_expectations"]["answer_correctness"] is False
    assert case["semantic_expectation_provenance"] == "controlled_synthetic_fixture"


def test_unsupported_claim_is_a_fixture_label_not_a_mechanical_detection() -> None:
    case = evaluate_cases([_cases_by_id()["E-unsupported-claim"]])["per_case"][0]
    assert case["observed_outcome"] == "answered"
    assert case["citation_reference_valid"] is True
    assert case["semantic_expectations"]["unsupported_claims"] is True
    assert case["semantic_expectation_provenance"] == "controlled_synthetic_fixture"


def test_abstention_and_insufficient_evidence_scenarios_remain_distinct() -> None:
    selected = [
        _cases_by_id()["F-appropriate-abstention"],
        _cases_by_id()["G-over-abstention"],
        _cases_by_id()["H-answer-insufficient-evidence"],
    ]
    report = evaluate_cases(selected)
    results = {case["case_id"]: case for case in report["per_case"]}
    assert results["F-appropriate-abstention"]["observed_outcome"] == "abstained"
    assert results["G-over-abstention"]["observed_outcome"] == "abstained"
    assert results["H-answer-insufficient-evidence"]["observed_outcome"] == "answered"
    metrics = report["metrics"]
    assert metrics["appropriate_abstention_cases"] == 1
    assert metrics["over_abstention_cases"] == 1
    assert metrics["answered_insufficient_evidence_cases"] == 1


def test_incomplete_empty_provider_error_and_timeout_are_visible() -> None:
    selected = [
        _cases_by_id()["I-incomplete-answer"],
        _cases_by_id()["J-empty-response"],
        _cases_by_id()["K-provider-exception"],
        _cases_by_id()["L-timeout"],
    ]
    report = evaluate_cases(selected)
    results = {case["case_id"]: case for case in report["per_case"]}
    assert results["I-incomplete-answer"]["observed_outcome"] == "answered"
    assert results["I-incomplete-answer"]["response_chars"] > 0
    assert results["J-empty-response"]["observed_outcome"] == "empty_response"
    assert results["K-provider-exception"]["error_class"] == "provider_error"
    assert results["L-timeout"]["error_class"] == "timeout"
    assert report["metrics"]["invalid_responses"] == 1
    assert report["metrics"]["execution_failures"] == 2


def test_malformed_provider_response_chunk_is_classified_without_escaping() -> None:
    malformed = _cases_by_id()["M-malformed-response-chunk"]
    report = evaluate_cases([malformed])
    result = report["per_case"][0]
    assert result["expected_outcome"] == "malformed_response"
    assert result["observed_outcome"] == "malformed_response"
    assert result["error_class"] == "malformed_response"
    assert result["mechanical_expectation_met"] is True
    assert result["service_event_sequence"] == ["sources", "error"]
    assert "not the HTTP adapter parser" in result["response_boundary"]
    assert report["metrics"]["execution_failures"] == 1


def test_missing_semantic_assessment_is_unassessed_and_zero_denominator_is_null() -> None:
    only_error = evaluate_cases([_cases_by_id()["K-provider-exception"]])
    assert only_error["per_case"][0]["semantic_expectations"] is None
    assert only_error["metrics"]["semantic_assessment_coverage"]["answer_correctness"] == 0
    assert only_error["metrics"]["citation_reference_validity_rate"] is None
    assert only_error["metrics"]["citation_applicable_answered_cases"] == 0


def test_empty_duplicate_and_invalid_case_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one case"):
        evaluate_cases([])
    case = _cases_by_id()["A-supported-answer"]
    with pytest.raises(ValueError, match="case IDs must be unique"):
        evaluate_cases([case, case])
    with pytest.raises(ValueError, match="exactly one response or failure"):
        evaluate_cases([case.model_copy(update={"response_text": None})])
    with pytest.raises(ValidationError):
        SyntheticCase.model_validate({"case_id": "missing-expectation", "question": "Q?"})


def test_json_and_markdown_reports_are_stable_and_keep_limitations(tmp_path: Path) -> None:
    report = evaluate_cases(synthetic_cases())
    first_json = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    second_json = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    assert first_json == second_json
    first_markdown = markdown_summary(report)
    assert first_markdown == markdown_summary(report)
    assert "does not measure the answer quality" in first_markdown
    assert "Valid terminal responses: 9/13 (69.2%)." in first_markdown
    assert "Invalid responses: 2 (empty 1, malformed 1)" in first_markdown
    assert "citation refusals: 2; explicit abstentions: 2." in first_markdown
    assert "Citation reference validity: 5/7 (71.4%)" in first_markdown
    assert "Citation problems: missing 1; unknown IDs 1." in first_markdown
    assert "Semantic fixture-label coverage" in first_markdown
    json_path, markdown_path = write_report(report, tmp_path / "report")
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    assert markdown_path.read_text(encoding="utf-8") == first_markdown
    with pytest.raises(FileExistsError, match="already exists"):
        write_report(report, json_path.parent)


def test_cli_runs_synthetic_only_without_provider_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _block_provider(monkeypatch)
    output = tmp_path / "cli-report"
    monkeypatch.setattr(
        sys,
        "argv",
        ["docspilot", "eval-generation", "--synthetic-only", "--output-dir", str(output)],
    )
    cli.main()
    assert (output / "results.json").is_file()
    assert (output / "summary.md").is_file()
    assert "SYNTHETIC-ONLY GENERATION EVALUATION" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--provider", "gemini"], ["--final"]])
def test_cli_refuses_provider_or_finalized_modes(
    monkeypatch: pytest.MonkeyPatch, extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["docspilot", "eval-generation", "--synthetic-only", *extra],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "real-provider and finalized modes are refused" in capsys.readouterr().err
