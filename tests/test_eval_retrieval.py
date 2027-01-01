"""Offline tests for exploratory retrieval metrics and candidate selection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from docspilot import cli
from docspilot.core.config import Settings
from docspilot.eval import retrieval_eval
from docspilot.eval.corpus import PinnedCorpus
from docspilot.eval.dataset import (
    SUPPORTED_ANSWERABILITY_POLICY_VERSIONS,
    CorpusPin,
    DatasetHeaderV2,
    DatasetItemV2,
    GoldEvidence,
)
from docspilot.eval.retrieval_eval import (
    REPORT_LABEL,
    QuestionFileValidationError,
    _compare_rankings,
    _create_mode_embedder,
    _retrieval_mode_components,
    _retrieval_mode_metadata,
    evaluate_queries,
    load_question_file,
    run_retrieval_evaluation,
    select_evaluation_items,
    strict_evidence_match,
)
from docspilot.ingest.models import Chunk
from docspilot.retrieval.models import RetrievalResult, ScoredChunk
from docspilot.retrieval.multisource import MultiSourceRetrievalService
from test_multisource_retrieval import FakeQdrant, FixtureEmbedder, write_sources


def _evidence(quote: str, *, source: str = "fastapi", url: str = "https://docs/a") -> GoldEvidence:
    return GoldEvidence(source=source, url=url, heading_path=["Evidence"], quote=quote)


def _item(
    item_id: str,
    *,
    source: str = "fastapi",
    evidence: list[GoldEvidence] | None = None,
) -> DatasetItemV2:
    return DatasetItemV2(
        id=item_id,
        question=f"Question {item_id}?",
        category="factual_lookup",
        answerability_class="A",
        expected_behavior="direct_grounded_answer",
        answerable=True,
        legacy_answerable=None,
        source=source,
        gold_evidence=(
            evidence
            if evidence is not None
            else [_evidence("alpha beta gamma delta", source=source)]
        ),
        reference_answer="A fixture answer.",
        split="tuning",
        verified=False,
        verified_by=None,
        verified_at=None,
        generated_with={
            "provider": "human",
            "model": "fixture",
            "prompt_hash": "a" * 64,
            "temperature": None,
        },
        corpus_version="fixture-corpus",
    )


def _chunk(
    text: str,
    *,
    source: str = "fastapi",
    url: str = "https://docs/a",
    chunk_id: str = "chunk",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        source=source,
        url=url,
        heading_path=("Evidence",),
        version="fixture",
        license="MIT",
        content_hash=chunk_id,
    )


def _retrieval(chunks: list[Chunk], query: str = "fixture") -> RetrievalResult:
    return RetrievalResult(
        query=query,
        rewritten_query=query,
        chunks=[ScoredChunk(chunk, 1.0 / rank) for rank, chunk in enumerate(chunks, start=1)],
        timings={"retrieve": 0.001},
    )


def test_strict_match_requires_correct_document_and_full_verbatim_quote() -> None:
    evidence = _evidence("alpha beta gamma delta")

    assert strict_evidence_match(_chunk("prefix alpha beta gamma delta suffix"), evidence)
    assert not strict_evidence_match(_chunk("alpha beta gamma", chunk_id="partial"), evidence)
    assert not strict_evidence_match(
        _chunk("alpha beta gamma delta", url="https://docs/other"), evidence
    )
    assert not strict_evidence_match(_chunk("alpha beta gamma delta", source="pydantic"), evidence)


def test_metrics_separate_strict_and_two_token_heuristic_and_count_unfit_quotes() -> None:
    item = _item("q1", evidence=[_evidence("alpha beta gamma delta")])
    rank_one = _chunk("alpha beta appears here, but the full quote does not", chunk_id="one")
    rank_two = _chunk("alpha beta gamma delta", chunk_id="two")
    split_quote_chunks = [
        _chunk("before alpha beta", chunk_id="split-a"),
        _chunk("gamma delta after", chunk_id="split-b"),
    ]

    result = evaluate_queries(
        [item],
        lambda _query, _top_k: _retrieval([rank_one, rank_two]),
        chunks_by_source={"fastapi": [rank_one, rank_two, *split_quote_chunks]},
    )

    assert result["overall"]["strict"]["hit_rate@1"] == 0.0
    assert result["overall"]["heuristic"]["hit_rate@1"] == 1.0
    assert result["overall"]["strict"]["mrr@10"] == 0.5
    assert result["strict_heuristic_disagreements"]
    assert result["quote_fit"] == {
        "gold_quotes_total": 1,
        "quotes_not_contained_in_any_single_index_chunk": 0,
        "questions_with_at_least_one_unfit_quote": 0,
        "unfit_by_source": {},
    }


def test_quote_fit_reports_a_span_split_across_chunks() -> None:
    item = _item("q2", evidence=[_evidence("alpha beta gamma delta")])
    split_chunks = [
        _chunk("alpha beta"),
        _chunk("gamma delta", chunk_id="right-half"),
    ]

    result = evaluate_queries(
        [item],
        lambda _query, _top_k: _retrieval(split_chunks),
        chunks_by_source={"fastapi": split_chunks},
    )

    assert result["quote_fit"]["gold_quotes_total"] == 1
    assert result["quote_fit"]["quotes_not_contained_in_any_single_index_chunk"] == 1
    assert result["quote_fit"]["questions_with_at_least_one_unfit_quote"] == 1
    assert result["strict_misses_at_10_total"] == 1
    assert len(result["strict_misses_at_10_saved"]) == 1


def test_quote_fit_uses_evidence_source_for_cross_source_evidence() -> None:
    evidence = _evidence("pydantic evidence phrase", source="pydantic", url="https://docs/b")
    item = _item("q-cross", source="fastapi", evidence=[evidence])
    evidence_chunk = _chunk(
        "prefix pydantic evidence phrase suffix",
        source="pydantic",
        url="https://docs/b",
        chunk_id="cross-source",
    )

    result = evaluate_queries(
        [item],
        lambda _query, _top_k: _retrieval([evidence_chunk]),
        chunks_by_source={"pydantic": [evidence_chunk]},
    )

    assert result["quote_fit"]["quotes_not_contained_in_any_single_index_chunk"] == 0
    assert result["per_query"][0]["gold_evidence"][0]["fits_single_index_chunk"] is True
    assert result["overall"]["strict"]["hit_rate@1"] == 1.0


def test_question_file_accepts_only_exact_quotes_from_its_pinned_page(tmp_path: Path) -> None:
    pin = CorpusPin(
        repo="https://example.invalid/fastapi.git",
        docs_path="docs",
        base_url="https://docs/a",
        version="fixture",
        license="MIT",
        commit="a" * 40,
    )
    question_file = tmp_path / "questions.jsonl"
    question_file.write_text(
        json.dumps(
            {
                "library": "fastapi",
                "question": "Fixture question?",
                "page_url": "https://docs/a",
                "exact_quote": "alpha beta gamma delta",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    corpus = PinnedCorpus(
        {"fastapi": pin},
        "fixture-corpus",
        {("fastapi", "https://docs/a"): "prefix alpha beta gamma delta"},
        (),
    )

    records = load_question_file(question_file, corpus)

    assert len(records) == 1
    assert records[0].source == "fastapi"
    assert records[0].gold_evidence[0].url == "https://docs/a"
    assert records[0].gold_evidence[0].quote == "alpha beta gamma delta"


def test_question_file_accepts_multiple_exact_quotes_from_its_pinned_page(tmp_path: Path) -> None:
    pin = CorpusPin(
        repo="https://example.invalid/fastapi.git",
        docs_path="docs",
        base_url="https://docs/a",
        version="fixture",
        license="MIT",
        commit="a" * 40,
    )
    question_file = tmp_path / "questions.jsonl"
    question_file.write_text(
        json.dumps(
            {
                "library": "fastapi",
                "question": "How does the documented behavior work?",
                "page_url": "https://docs/a",
                "exact_quotes": ["first exact passage", "second exact passage"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    corpus = PinnedCorpus(
        {"fastapi": pin},
        "fixture-corpus",
        {("fastapi", "https://docs/a"): "first exact passage\nsecond exact passage"},
        (),
    )

    records = load_question_file(question_file, corpus)

    assert len(records) == 1
    assert [item.quote for item in records[0].gold_evidence] == [
        "first exact passage",
        "second exact passage",
    ]


def test_question_file_validates_every_passage_in_multiple_quote_input(tmp_path: Path) -> None:
    pin = CorpusPin(
        repo="https://example.invalid/fastapi.git",
        docs_path="docs",
        base_url="https://docs/a",
        version="fixture",
        license="MIT",
        commit="a" * 40,
    )
    question_file = tmp_path / "questions.jsonl"
    question_file.write_text(
        json.dumps(
            {
                "library": "fastapi",
                "question": "Question?",
                "page_url": "https://docs/a",
                "exact_quotes": ["valid exact passage", "missing passage"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    corpus = PinnedCorpus(
        {"fastapi": pin},
        "fixture-corpus",
        {("fastapi", "https://docs/a"): "valid exact passage"},
        (),
    )

    with pytest.raises(QuestionFileValidationError) as error:
        load_question_file(question_file, corpus)

    assert error.value.issues == [
        {"line": "1", "reason": "exact quote 2 is absent from pinned page"}
    ]


def test_multi_quote_metrics_use_any_quote_for_hit_and_fraction_for_recall() -> None:
    item = _item(
        "multi",
        evidence=[
            _evidence("first full quote"),
            _evidence("second full quote", source="pydantic", url="https://docs/b"),
        ],
    )
    first = _chunk("first full quote", chunk_id="first")
    second = _chunk("second full quote", source="pydantic", url="https://docs/b", chunk_id="second")

    report = evaluate_queries(
        [item],
        lambda _query, _top_k: _retrieval([first, second]),
        chunks_by_source={"fastapi": [first], "pydantic": [second]},
    )

    strict = report["per_query"][0]["metrics"]["strict"]
    assert strict["1"] == {"hit": True, "recall": 0.5, "mrr": 1.0}
    assert strict["10"] == {"hit": True, "recall": 1.0, "mrr": 1.0}
    assert report["per_query"][0]["strict_match_ranks_by_evidence"] == {"0": 1, "1": 2}


def test_invalid_question_file_aborts_before_qdrant_or_retrieval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pin = CorpusPin(
        repo="https://example.invalid/fastapi.git",
        docs_path="docs",
        base_url="https://docs/a",
        version="fixture",
        license="MIT",
        commit="a" * 40,
    )
    header = DatasetHeaderV2(
        schema_version="2.0",
        answerability_policy_version=next(iter(SUPPORTED_ANSWERABILITY_POLICY_VERSIONS)),
        dataset_version="fixture",
        corpus_version="fixture-corpus",
        seed=1,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={},
    )
    corpus = PinnedCorpus(
        {"fastapi": pin}, "fixture-corpus", {("fastapi", "https://docs/a"): "valid quote"}, ()
    )
    question_file = tmp_path / "invalid-questions.jsonl"
    question_file.write_text(
        json.dumps(
            {
                "library": "fastapi",
                "question": "Fixture question?",
                "page_url": "https://docs/a",
                "exact_quote": "not present",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(retrieval_eval, "load_dataset_header", lambda _path: header)
    monkeypatch.setattr(retrieval_eval, "load_pinned_corpus", lambda *_args, **_kwargs: corpus)
    qdrant_called = False

    def forbid_qdrant(*_args: object, **_kwargs: object) -> None:
        nonlocal qdrant_called
        qdrant_called = True
        raise AssertionError("invalid question input must stop before Qdrant")

    monkeypatch.setattr(retrieval_eval, "create_qdrant_client", forbid_qdrant)
    output_dir = tmp_path / "report"

    with pytest.raises(QuestionFileValidationError, match="retrieval was not run") as error:
        run_retrieval_evaluation(
            tmp_path / "dataset",
            output_dir,
            questions_file=question_file,
            fusion_strategy="unified_global_rrf",
        )

    assert error.value.issues == [{"line": "1", "reason": "exact quote is absent from pinned page"}]
    assert not qdrant_called
    assert not output_dir.exists()


def test_external_question_evaluation_uses_production_unified_strategy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pin = CorpusPin(
        repo="https://example.invalid/fastapi.git",
        docs_path="docs",
        base_url="https://docs/a",
        version="fixture",
        license="MIT",
        commit="a" * 40,
    )
    header = DatasetHeaderV2(
        schema_version="2.0",
        answerability_policy_version=next(iter(SUPPORTED_ANSWERABILITY_POLICY_VERSIONS)),
        dataset_version="fixture",
        corpus_version="fixture-corpus",
        seed=1,
        test_fraction=0.3,
        corpora={"fastapi": pin, "pydantic": pin.model_copy()},
        files={},
    )
    corpus = PinnedCorpus(
        header.corpora,
        "fixture-corpus",
        {
            ("fastapi", "https://docs/a"): "alpha beta gamma delta",
            ("pydantic", "https://docs/b"): "pydantic fixture evidence",
        },
        (),
    )
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    question_file = tmp_path / "questions.jsonl"
    question_file.write_text(
        json.dumps(
            {
                "library": "fastapi",
                "question": "Where is the fixture evidence?",
                "page_url": "https://docs/a",
                "exact_quote": "alpha beta gamma delta",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class CloseFakeQdrant(FakeQdrant):
        def close(self) -> None:
            pass

    client = CloseFakeQdrant()
    monkeypatch.setattr(retrieval_eval, "load_dataset_header", lambda _path: header)
    monkeypatch.setattr(retrieval_eval, "load_pinned_corpus", lambda *_args, **_kwargs: corpus)
    monkeypatch.setattr(retrieval_eval, "create_qdrant_client", lambda *_args: client)
    monkeypatch.setattr(
        retrieval_eval,
        "_create_mode_embedder",
        lambda _model, *, dense_enabled: FixtureEmbedder() if dense_enabled else None,
    )
    monkeypatch.setattr(
        retrieval_eval,
        "_verify_index_matches_corpus",
        lambda *_args: [],
    )
    monkeypatch.setattr(
        retrieval_eval,
        "Settings",
        lambda: Settings(
            embedding_model="fixture-model", qdrant_url=None, retrieval_candidate_k=20
        ),
    )

    missing_rankings = tmp_path / "missing-rankings.json"
    missing_rankings.write_text('{"query_count": 1}\n', encoding="utf-8")
    persisted_on_compare_error = tmp_path / "persisted-before-comparison"
    with pytest.raises(ValueError, match="lacks saved per-query rankings"):
        run_retrieval_evaluation(
            dataset_dir,
            persisted_on_compare_error,
            questions_file=question_file,
            fusion_strategy="unified_global_rrf",
            comparison_results_path=missing_rankings,
        )
    saved_without_comparison = json.loads(
        (persisted_on_compare_error / "results.json").read_text(encoding="utf-8")
    )
    assert saved_without_comparison["query_count"] == 1
    assert "ranking_comparison" not in saved_without_comparison

    report = run_retrieval_evaluation(
        dataset_dir,
        tmp_path / "report",
        questions_file=question_file,
    )

    assert report["query_count"] == 1
    assert report["retrieval_config"]["fusion_strategy"] == "unified_global_rrf"
    assert report["retrieval_config"]["source_fusion_method"] == "one_global_rrf"
    assert report["live_performance"]["bm25_pool_build_count"] == 1
    assert report["query_source"] == "separate question-file records"


@pytest.mark.parametrize("layout", ["top_level", "config"])
def test_compare_rankings_reads_both_saved_report_layouts(layout: str, tmp_path: Path) -> None:
    query = {
        "id": "q1",
        "question": "Question?",
        "gold_evidence": [{"quote": "evidence"}],
        "retrieved": [{"chunk_id": "chunk-1"}],
        "metrics": {"strict": {"10": {"hit": True}}},
    }
    report = {"per_query": [query]} if layout == "top_level" else {"config": {"per_query": [query]}}
    reference_path = tmp_path / f"{layout}.json"
    reference_path.write_text(json.dumps(report), encoding="utf-8")
    live = [query]

    comparison = retrieval_eval._compare_rankings(live, reference_path)

    assert comparison["ordered_top10_matches"] == 1
    assert comparison["unordered_top10_matches"] == 1
    assert comparison["ranking_difference_ids"] == []


def test_compare_rankings_rejects_missing_saved_rankings_clearly(tmp_path: Path) -> None:
    reference_path = tmp_path / "missing-rankings.json"
    reference_path.write_text('{"query_count": 1}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="lacks saved per-query rankings"):
        _compare_rankings([], reference_path)


def test_evaluation_selection_excludes_only_required_records_and_accounts_for_reasons() -> None:
    docs = {
        ("fastapi", "https://docs/a"): "alpha beta gamma delta",
        ("pydantic", "https://docs/b"): "pydantic evidence phrase",
    }
    corpus = PinnedCorpus({}, "fixture-corpus", docs, ())
    mandatory = _item("9c3c8721ccc37b35b4dc")
    rejected = _item("rejected")
    ledger_rejected = _item("ledger-rejected")
    no_evidence = _item("no-evidence", evidence=[])
    invalid = _item("invalid", evidence=[_evidence("missing quote")])
    good = _item(
        "good",
        source="pydantic",
        evidence=[_evidence("pydantic evidence phrase", source="pydantic", url="https://docs/b")],
    )

    selected, excluded = select_evaluation_items(
        [mandatory, rejected, ledger_rejected, no_evidence, invalid, good],
        corpus,
        historical_rejected_ids={"rejected"},
        ledger_rejected_ids={"ledger-rejected"},
    )

    assert [item.id for item in selected] == ["good"]
    assert excluded == {
        "historically_or_ledger_rejected": 2,
        "invalid_or_unresolving_evidence": 1,
        "mandatory_exclusion": 1,
        "no_gold_evidence": 1,
    }


def test_top_k_must_cover_the_declared_metric_cutoffs() -> None:
    with pytest.raises(ValueError, match="at least 10"):
        evaluate_queries([], lambda _query, _top_k: _retrieval([]), chunks_by_source={}, top_k=5)


def test_report_label_is_explicitly_exploratory() -> None:
    assert REPORT_LABEL == "EXPLORATORY - NOT FINAL BENCHMARK RESULTS"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("hybrid", (True, True, True)),
        ("bm25", (False, True, False)),
        ("dense", (True, False, False)),
    ],
)
def test_mode_metadata_maps_to_actual_service_components(
    mode: str, expected: tuple[bool, bool, bool]
) -> None:
    assert _retrieval_mode_components(mode) == expected
    dense, bm25, hybrid = expected
    metadata = _retrieval_mode_metadata(mode, "fixture-model", "hierarchical_rrf")
    assert metadata == {
        "retrieval_mode": mode,
        "embedding_model": "fixture-model" if dense else None,
        "dense_enabled": dense,
        "bm25_enabled": bm25,
        "hybrid_enabled": hybrid,
        "source_fusion_enabled": True,
        "fusion_strategy": "hierarchical_rrf",
        "source_fusion_method": "rrf_across_sources",
    }


def test_bm25_mode_does_not_initialize_dense_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("BM25-only evaluation must not construct a dense embedder")

    monkeypatch.setattr(retrieval_eval, "SentenceTransformerEmbedder", fail_if_called)

    assert _create_mode_embedder("fixture-model", dense_enabled=False) is None


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_runs_only_its_enabled_retrieval_components(mode: str, tmp_path: Path) -> None:
    sources_file = write_sources(tmp_path)
    client = FakeQdrant()
    client.sources_file = sources_file
    dense_enabled, bm25_enabled, hybrid_enabled = _retrieval_mode_components(mode)
    service = MultiSourceRetrievalService(
        client,
        sources_file,
        strategy="heading",
        embedding_model="fixture-model",
        embedder=FixtureEmbedder() if dense_enabled else None,
        dense_enabled=dense_enabled,
        bm25_enabled=bm25_enabled,
        hybrid_enabled=hybrid_enabled,
        candidate_k=20,
    )

    result = service.search("validation", top_k=10)
    stages = set(result.timings)

    if mode == "bm25":
        assert "bm25" in stages
        assert "dense" not in stages
        assert "query_embedding" not in stages
        assert service.fusion_strategy == "unified_global_rrf"
        assert service.global_bm25_build_count == 1
        assert len(service._global_bm25_cache) == 1
    elif mode == "dense":
        assert "dense" in stages
        assert "query_embedding" in stages
        assert "bm25" not in stages
        assert all(index.bm25 is None for index in service.indexes.values())
    else:
        assert {"dense", "query_embedding", "bm25"} <= stages


def test_candidate_selection_is_identical_for_every_retrieval_mode() -> None:
    items = [_item("shared"), _item("without-evidence", evidence=[])]
    corpus = PinnedCorpus(
        {}, "fixture-corpus", {("fastapi", "https://docs/a"): "alpha beta gamma delta"}, ()
    )
    selected_by_mode = {
        mode: [
            item.id
            for item in select_evaluation_items(
                items, corpus, historical_rejected_ids=set(), ledger_rejected_ids=set()
            )[0]
        ]
        for mode in ("hybrid", "bm25", "dense")
    }

    assert selected_by_mode == {"hybrid": ["shared"], "bm25": ["shared"], "dense": ["shared"]}


def test_existing_report_directory_is_not_overwritten(tmp_path: Path) -> None:
    output = tmp_path / "existing-report"
    output.mkdir()
    before = sorted(path.name for path in output.iterdir())

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_retrieval_evaluation(tmp_path / "missing-dataset", output)

    assert sorted(path.name for path in output.iterdir()) == before


@pytest.mark.parametrize(
    ("mode_args", "expected_mode", "expected_fusion"),
    [
        ([], "hybrid", "unified_global_rrf"),
        (["--retrieval-mode", "bm25"], "bm25", "unified_global_rrf"),
        (["--retrieval-mode", "dense"], "dense", "unified_global_rrf"),
        (["--fusion-strategy", "unified_global_rrf"], "hybrid", "unified_global_rrf"),
    ],
)
def test_eval_retrieval_cli_is_thin_and_prints_exploratory_summary(
    mode_args: list[str],
    expected_mode: str,
    expected_fusion: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}
    report = {
        "label": REPORT_LABEL,
        "query_count": 147,
        "dataset": {"source_counts": {"fastapi": 83, "pydantic": 64}, "excluded_counts": {}},
        "strict_misses_at_10_total": 20,
        "strict_misses_at_10_saved": [{}] * 20,
        "quote_fit": {"quotes_not_contained_in_any_single_index_chunk": 2},
        "overall": {"strict": {}, "heuristic": {}},
        "by_source": {},
    }

    def run(
        dataset_dir: Path,
        output_dir: Path,
        *,
        split: str,
        strategy: str,
        top_k: int,
        retrieval_mode: str,
        fusion_strategy: str,
        questions_file: Path | None,
        comparison_results_path: Path | None,
    ) -> dict[str, object]:
        captured.update(
            {
                "dataset_dir": dataset_dir,
                "output_dir": output_dir,
                "split": split,
                "strategy": strategy,
                "top_k": top_k,
                "retrieval_mode": retrieval_mode,
                "fusion_strategy": fusion_strategy,
                "questions_file": questions_file,
                "comparison_results_path": comparison_results_path,
            }
        )
        return report

    monkeypatch.setattr(cli, "_repository_root", lambda: tmp_path)
    monkeypatch.setattr(retrieval_eval, "run_retrieval_evaluation", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docspilot",
            "eval-retrieval",
            "--dataset-dir",
            "prepared-fixture",
            "--strategy",
            "heading",
            "--split",
            "tuning",
            "--top-k",
            "10",
        ]
        + mode_args,
    )

    cli.main()

    output = capsys.readouterr().out
    assert captured == {
        "dataset_dir": tmp_path / "prepared-fixture",
        "output_dir": tmp_path / "evals" / "reports" / "m4b-exploratory",
        "split": "tuning",
        "strategy": "heading",
        "top_k": 10,
        "retrieval_mode": expected_mode,
        "fusion_strategy": expected_fusion,
        "questions_file": None,
        "comparison_results_path": None,
    }
    assert REPORT_LABEL in output
    assert json.loads(output.split("\n", 2)[2])["query_count"] == 147
