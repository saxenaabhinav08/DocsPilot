"""Offline integration coverage for the controlled evaluation runner."""

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from docspilot import cli
from docspilot.eval.controlled_generation import (
    ControlledEvaluationConfig,
    ControlledQuestion,
    Strategy,
    run_controlled_evaluation,
)
from docspilot.generation.providers import HttpGenerator, ProviderAttemptBudget
from docspilot.ingest.models import Chunk
from docspilot.retrieval.models import RetrievalResult, ScoredChunk


def _question(number: int) -> ControlledQuestion:
    return ControlledQuestion(
        question_id=f"q{number}",
        question=f"What is documented item {number}?",
        reference_answer=f"secret answer {number}",
        gold_evidence=(f"gold quote {number}",),
    )


def _retrieval(question: str, strategy: str) -> RetrievalResult:
    chunk = Chunk(
        id=strategy,
        text="The docs explain the fixture behavior.",
        source="fastapi",
        url="https://fixture.invalid/docs",
        heading_path=("Guide",),
        version="fixture",
        license="CC0",
        content_hash="0" * 64,
    )
    return RetrievalResult(
        query=question,
        rewritten_query=question,
        chunks=[ScoredChunk(chunk, 1.0)],
        timings={"retrieve": 0.1},
        source_counts={"fastapi": 1},
    )


def _config(
    count: int, *, strategies: tuple[Strategy, ...] = ("unified_global_rrf",)
) -> ControlledEvaluationConfig:
    return ControlledEvaluationConfig(
        provider="fixture",
        model="fixture-model",
        max_provider_attempts=count,
        timeout_seconds=1,
        strategies=strategies,
        live_authorized=True,
    )


def test_questions_share_single_budget_and_report_unattempted() -> None:
    calls = 0
    prompts: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        prompts.append(body["messages"][1]["content"])
        payload = {"choices": [{"delta": {"content": "The fixture behavior is documented [1]."}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        return HttpGenerator(
            provider="groq",
            model=config.model,
            endpoint="https://fixture.invalid/v1",
            api_key="fake",
            rpm=1000,
            timeout=config.timeout_seconds,
            max_retries=config.retries,
            transport=httpx.MockTransport(handler),
            attempt_budget=budget,
        )

    report = run_controlled_evaluation(
        [_question(i) for i in range(11)],
        _config(10),
        retrieval_factory=_retrieval,
        generator_factory=factory,
    )
    assert calls == 10
    assert report["budget"]["consumed_attempts"] == 10
    assert report["completed_arms"] == 11
    assert report["unattempted_arms"] == 0
    assert report["status"] == "incomplete_budget_exhausted"
    assert sum(item["outcome"] == "budget_exhausted" for item in report["outcomes"]) == 1
    assert all("secret answer" not in prompt and "gold quote" not in prompt for prompt in prompts)


def test_paired_arms_share_budget_and_no_cache_reuse() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = {"choices": [{"delta": {"content": "The docs describe it [1]."}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        return HttpGenerator(
            provider="groq",
            model=config.model,
            endpoint="https://fixture.invalid/v1",
            api_key="fake",
            rpm=1000,
            timeout=1,
            max_retries=0,
            transport=httpx.MockTransport(handler),
            attempt_budget=budget,
        )

    report = run_controlled_evaluation(
        [_question(1)],
        _config(1, strategies=("hierarchical_rrf", "unified_global_rrf")),
        retrieval_factory=_retrieval,
        generator_factory=factory,
    )
    assert calls == 1
    assert report["budget"]["consumed_attempts"] == 1
    assert report["outcomes"][1]["outcome"] == "budget_exhausted"
    assert report["unattempted_arms"] == 0


def test_live_authorization_refused_before_generator_factory() -> None:
    called = False

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        nonlocal called
        called = True
        raise AssertionError("must not construct without explicit authorization")

    with pytest.raises(ValueError, match="live_authorized"):
        run_controlled_evaluation(
            [_question(1)],
            _config(1).model_copy(update={"live_authorized": False}),
            retrieval_factory=_retrieval,
            generator_factory=factory,
        )
    assert not called


def test_result_records_complete_answer_without_stream_duplication(tmp_path: Path) -> None:
    output = tmp_path / "report"

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = {"choices": [{"delta": {"content": "The fixture behavior is documented [1]."}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        return HttpGenerator(
            provider="groq",
            model=config.model,
            endpoint="https://fixture.invalid/v1",
            api_key="fake",
            rpm=1000,
            timeout=1,
            max_retries=0,
            transport=httpx.MockTransport(handler),
            attempt_budget=budget,
        )

    run_controlled_evaluation(
        [_question(1)],
        _config(1),
        retrieval_factory=_retrieval,
        generator_factory=factory,
        output_dir=output,
    )
    row = json.loads((output / "results.jsonl").read_text(encoding="utf-8"))
    assert row["answer"] == "The fixture behavior is documented [1]."
    assert row["partial_stream"] is None
    assert row["citations"][0]["url"] == "https://fixture.invalid/docs"
    assert row["retrieved_context_ids"] == ["unified_global_rrf"]


def test_budget_exhaustion_preserves_result_and_records_unattempted(tmp_path: Path) -> None:
    output = tmp_path / "report"

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = {"choices": [{"delta": {"content": "The fixture behavior is documented [1]."}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        return HttpGenerator(
            provider="groq",
            model=config.model,
            endpoint="https://fixture.invalid/v1",
            api_key="fake",
            rpm=1000,
            timeout=1,
            max_retries=0,
            transport=httpx.MockTransport(handler),
            attempt_budget=budget,
        )

    run_controlled_evaluation(
        [_question(1), _question(2), _question(3)],
        _config(1),
        retrieval_factory=_retrieval,
        generator_factory=factory,
        output_dir=output,
    )
    rows = [
        json.loads(line)
        for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["outcome"] for row in rows] == ["valid_answer", "budget_exhausted", "not_attempted"]
    assert rows[0]["answer"] is not None
    assert rows[2]["answer"] is None
    assert (
        json.loads((output / "summary.json").read_text(encoding="utf-8"))["status"]
        == "incomplete_budget_exhausted"
    )


@pytest.mark.parametrize("failure_kind", ["http", "timeout"])
def test_later_provider_failure_preserves_success_and_is_not_abstention(
    tmp_path: Path, failure_kind: str
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 2:
            if failure_kind == "timeout":
                raise httpx.ReadTimeout("fixture timeout", request=request)
            return httpx.Response(503, text="provider unavailable", request=request)
        payload = {"choices": [{"delta": {"content": "The fixture behavior is documented [1]."}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    budgets: list[ProviderAttemptBudget] = []

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        budgets.append(budget)
        return HttpGenerator(
            provider="groq",
            model=config.model,
            endpoint="https://fixture.invalid/v1",
            api_key="fake-key",
            rpm=1000,
            timeout=1,
            max_retries=0,
            transport=httpx.MockTransport(handler),
            attempt_budget=budget,
        )

    output = tmp_path / "report"
    report = run_controlled_evaluation(
        [_question(1), _question(2)],
        _config(2),
        retrieval_factory=_retrieval,
        generator_factory=factory,
        output_dir=output,
    )
    rows = [
        json.loads(line)
        for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["answer"] == "The fixture behavior is documented [1]."
    assert rows[0]["citations"]
    assert rows[1]["outcome"] == "provider_failure"
    assert rows[1]["answer"] is None
    assert rows[1]["error_category"] == "provider_or_stream_error"
    assert report["outcomes"][1]["outcome"] == "provider_failure"
    assert report["outcomes"][1]["outcome"] != "abstention"
    assert report["status"] == "incomplete_provider_failure"
    assert budgets[0].snapshot()["consumed_attempts"] == 2
    assert (
        json.loads((output / "summary.json").read_text(encoding="utf-8"))["status"]
        == "incomplete_provider_failure"
    )


def test_write_failure_after_first_result_stops_dispatch_and_does_not_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docspilot.eval.controlled_generation as controlled

    calls = 0
    budget_ref: list[ProviderAttemptBudget] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = {"choices": [{"delta": {"content": "The fixture behavior is documented [1]."}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        budget_ref.append(budget)
        return HttpGenerator(
            provider="groq",
            model=config.model,
            endpoint="https://fixture.invalid/v1",
            api_key="fake",
            rpm=1000,
            timeout=1,
            max_retries=0,
            transport=httpx.MockTransport(handler),
            attempt_budget=budget,
        )

    original_append = controlled._append_result
    writes = 0

    def fail_second_write(path: Path, record: dict[str, object]) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            raise controlled.ResultPersistenceError("simulated disk failure")
        original_append(path, record)

    monkeypatch.setattr(controlled, "_append_result", fail_second_write)
    output = tmp_path / "report"
    with pytest.raises(controlled.ResultPersistenceError, match="simulated disk failure"):
        run_controlled_evaluation(
            [_question(1), _question(2), _question(3)],
            _config(3),
            retrieval_factory=_retrieval,
            generator_factory=factory,
            output_dir=output,
        )
    rows = [
        json.loads(line)
        for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["question_id"] == "q1"
    assert calls == 2
    assert budget_ref[0].snapshot()["consumed_attempts"] == 2
    assert not (output / "summary.json").exists()


def test_fake_provider_key_is_absent_from_results_logs_and_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake_key = "SYNTHETIC-FAKE-SECRET-KEY"

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {fake_key}"
        return httpx.Response(401, text=f"invalid key {fake_key}", request=request)

    def factory(config: ControlledEvaluationConfig, budget: ProviderAttemptBudget) -> HttpGenerator:
        return HttpGenerator(
            provider="groq",
            model=config.model,
            endpoint="https://fixture.invalid/v1",
            api_key=fake_key,
            rpm=1000,
            timeout=1,
            max_retries=0,
            transport=httpx.MockTransport(handler),
            attempt_budget=budget,
        )

    output = tmp_path / "report"
    with caplog.at_level(logging.WARNING):
        run_controlled_evaluation(
            [_question(1)],
            _config(1),
            retrieval_factory=_retrieval,
            generator_factory=factory,
            output_dir=output,
        )
    serialized = (output / "results.jsonl").read_text(encoding="utf-8")
    serialized += (output / "summary.json").read_text(encoding="utf-8")
    captured = serialized + caplog.text
    assert fake_key not in captured
    assert "Authorization" not in captured


def test_controlled_cli_dry_run_uses_no_clients_and_reports_paired_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "questions.jsonl"
    input_path.write_text(
        '{"id":"a","question":"Question A"}\n{"id":"b","question":"Question B"}\n',
        encoding="utf-8",
    )

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "dry-run must not initialize credentials, retrieval, or provider clients"
        )

    monkeypatch.setattr(cli, "get_settings", forbidden)
    monkeypatch.setattr(cli, "create_qdrant_client", forbidden)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docspilot",
            "eval-generation",
            "--controlled-provider",
            "--input",
            str(input_path),
            "--provider",
            "fixture",
            "--model",
            "fixture-model",
            "--attempt-budget",
            "2",
            "--timeout",
            "3",
            "--retrieval-strategy",
            "hierarchical_rrf",
            "--retrieval-strategy",
            "unified_global_rrf",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "never-created"),
        ],
    )
    cli.main()
    output = capsys.readouterr().out
    plan = json.loads(output.split("\nWarning:")[0])
    assert plan["planned_logical_requests"] == 4
    assert plan["maximum_provider_attempts"] == 2
    assert plan["may_be_incomplete"] is True
    assert plan["external_provider_requests"] == 0
    assert not (tmp_path / "never-created").exists()


def test_authorized_cli_uses_actual_budgeted_http_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = {"choices": [{"delta": {"content": "CLI answer from docs [1]."}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n", request=request
        )

    settings = SimpleNamespace(
        generation_gemini_api_key=None,
        generation_groq_api_key=SecretStr("SYNTHETIC-CLI-KEY"),
        generation_groq_rpm=100,
        generation_groq_endpoint="https://fixture.invalid/v1",
        generation_gemini_rpm=100,
        generation_gemini_endpoint="https://fixture.invalid/gemini",
        generation_gemini_thinking_level="minimal",
        generation_gemini_thinking_budget=None,
        generation_cache_path="cache.sqlite3",
        qdrant_url=None,
        retrieval_strategy="heading",
        embedding_model="fixture",
        reranker_model="fixture",
        retrieval_rerank_enabled=False,
        retrieval_dense_enabled=True,
        retrieval_bm25_enabled=True,
        retrieval_hybrid_enabled=True,
        retrieval_query_rewrite_enabled=False,
        retrieval_top_k=5,
        retrieval_candidate_k=10,
    )
    fake_client = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_qdrant_client", lambda *_args: fake_client)
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", lambda *_args: object())
    monkeypatch.setattr(
        cli,
        "search_sources",
        lambda client, question, *args, **kwargs: _retrieval(question, kwargs["fusion_strategy"]),
    )
    original = HttpGenerator

    def mocked_http_generator(**kwargs: object) -> HttpGenerator:
        return original(**kwargs, transport=httpx.MockTransport(handler))  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "HttpGenerator", mocked_http_generator)
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"id":"q1","question":"What is documented?"}\n', encoding="utf-8")
    output = tmp_path / "report"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docspilot",
            "eval-generation",
            "--controlled-provider",
            "--input",
            str(input_path),
            "--provider",
            "groq",
            "--model",
            "fixture-model",
            "--attempt-budget",
            "1",
            "--timeout",
            "2",
            "--retrieval-strategy",
            "unified_global_rrf",
            "--output-dir",
            str(output),
            "--live-authorized",
        ],
    )
    cli.main()
    record = json.loads((output / "results.jsonl").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert len(requests) == 1
    assert record["answer"] == "CLI answer from docs [1]."
    assert record["citations"]
    assert summary["budget"]["dispatched_attempts"] == 1
    assert summary["timeout_seconds"] == 2
    assert summary["input_sha256"]
    assert "SYNTHETIC-CLI-KEY" not in (output / "results.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("provider", "authorized", "make_output"),
    [("unsupported", True, True), ("groq", False, True), ("groq", True, False)],
)
def test_cli_preflight_refusals_do_not_construct_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    authorized: bool,
    make_output: bool,
) -> None:
    calls = 0
    input_path = tmp_path / "input.jsonl"
    input_path.write_text('{"id":"q","question":"Question?"}\n', encoding="utf-8")
    output = tmp_path / "existing"
    if make_output:
        output.mkdir()
    settings = SimpleNamespace(generation_groq_api_key=None)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_qdrant_client", lambda *_args: pytest.fail("Qdrant reached"))
    monkeypatch.setattr(cli, "HttpGenerator", lambda **_kwargs: pytest.fail("provider constructed"))
    argv = [
        "docspilot",
        "eval-generation",
        "--controlled-provider",
        "--input",
        str(input_path),
        "--provider",
        provider,
        "--model",
        "m",
        "--attempt-budget",
        "1",
        "--timeout",
        "1",
        "--output-dir",
        str(output),
    ]
    if authorized:
        argv.append("--live-authorized")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        cli.main()
    assert calls == 0
