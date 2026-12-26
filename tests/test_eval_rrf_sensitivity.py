"""Synthetic tests for offline hierarchical RRF replay and paired metrics."""

from __future__ import annotations

from docspilot.eval.dataset import DatasetItemV2, GoldEvidence
from docspilot.eval.rrf_sensitivity import (
    _make_config,
    global_bm25_rankings,
    global_rank_fusion,
    hierarchical_replay,
    raw_global_dense_replay,
    raw_global_then_rrf_replay,
    rrf_merge,
)
from docspilot.ingest.models import Chunk
from docspilot.retrieval.models import ScoredChunk


def _scored(chunk_id: str, source: str, score: float) -> ScoredChunk:
    chunk = Chunk(
        id=chunk_id,
        text="alpha beta gamma delta",
        source=source,
        url=f"https://docs/{source}/{chunk_id}",
        heading_path=("Fixture",),
        version="fixture",
        license="MIT",
        content_hash=chunk_id,
    )
    return ScoredChunk(chunk, score, {"fixture": score})


def _item(item_id: str) -> DatasetItemV2:
    return DatasetItemV2(
        id=item_id,
        question=f"Question {item_id}?",
        category="factual_lookup",
        answerability_class="A",
        expected_behavior="direct_grounded_answer",
        answerable=True,
        legacy_answerable=None,
        source="fastapi",
        gold_evidence=[
            GoldEvidence(
                source="fastapi",
                url=f"https://docs/fastapi/{item_id}",
                heading_path=["Fixture"],
                quote="alpha beta gamma delta",
            )
        ],
        reference_answer="Fixture answer.",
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


def test_rrf_uses_one_based_ranks_and_stable_ties() -> None:
    first = [_scored("a", "fastapi", 1.0), _scored("b", "fastapi", 0.5)]
    second = [_scored("c", "pydantic", 1.0), _scored("d", "pydantic", 0.5)]

    merged = rrf_merge([first, second], k=10)

    assert [item.chunk.id for item in merged] == ["a", "c", "b", "d"]
    assert [item.score for item in merged] == [1 / 11, 1 / 11, 1 / 12, 1 / 12]


def test_hierarchical_replay_fuses_within_source_then_truncates_before_cross_source() -> None:
    components = {
        "fastapi": {
            "dense": [_scored("fd1", "fastapi", 0.9), _scored("fd2", "fastapi", 0.8)],
            "bm25": [_scored("fb1", "fastapi", 8.0), _scored("fb2", "fastapi", 7.0)],
        },
        "pydantic": {
            "dense": [_scored("pd1", "pydantic", 0.7), _scored("pd2", "pydantic", 0.6)],
            "bm25": [_scored("pb1", "pydantic", 6.0), _scored("pb2", "pydantic", 5.0)],
        },
    }

    ranked, local = hierarchical_replay(
        components,
        ("fastapi", "pydantic"),
        candidate_depth=1,
        within_source_k=60,
        top_k=2,
    )

    assert [item.chunk.id for item in local["fastapi"]] == ["fd1"]
    assert [item.chunk.id for item in local["pydantic"]] == ["pd1"]
    assert [item.chunk.id for item in ranked] == ["fd1", "pd1"]


def test_baseline_depth20_k60_replay_has_expected_ordered_top_ten() -> None:
    components = {
        source: {
            method: [
                _scored(f"{source[0]}{method[0]}{rank}", source, 1.0 / rank)
                for rank in range(1, 13)
            ]
            for method in ("dense", "bm25")
        }
        for source in ("fastapi", "pydantic")
    }

    ranked, _ = hierarchical_replay(
        components,
        ("fastapi", "pydantic"),
        candidate_depth=20,
        within_source_k=60,
        cross_source_k=60,
        top_k=10,
    )

    assert [item.chunk.id for item in ranked] == [
        "fd1",
        "pd1",
        "fb1",
        "pb1",
        "fd2",
        "pd2",
        "fb2",
        "pb2",
        "fd3",
        "pd3",
    ]


def test_dense_global_comparator_uses_raw_score_and_source_order_for_ties() -> None:
    components = {
        "fastapi": {
            "dense": [_scored("f1", "fastapi", 0.8), _scored("f2", "fastapi", 0.4)],
            "bm25": [],
        },
        "pydantic": {
            "dense": [_scored("p1", "pydantic", 0.9), _scored("p2", "pydantic", 0.8)],
            "bm25": [],
        },
    }

    ranked = raw_global_dense_replay(components, ("fastapi", "pydantic"), candidate_depth=2)

    assert [item.chunk.id for item in ranked] == ["p1", "f1", "p2", "f2"]


def test_raw_global_component_lists_receive_one_global_rrf() -> None:
    components = {
        "fastapi": {
            "dense": [_scored("a", "fastapi", 0.9), _scored("c", "fastapi", 0.7)],
            "bm25": [_scored("c", "fastapi", 9.0), _scored("a", "fastapi", 6.0)],
        },
        "pydantic": {
            "dense": [_scored("b", "pydantic", 0.8), _scored("d", "pydantic", 0.6)],
            "bm25": [_scored("b", "pydantic", 8.0), _scored("d", "pydantic", 5.0)],
        },
    }

    ranked = raw_global_then_rrf_replay(
        components, ("fastapi", "pydantic"), candidate_depth=2, rrf_k=60
    )

    assert [item.chunk.id for item in ranked] == ["a", "c", "b", "d"]


def test_global_bm25_builds_one_shared_corpus_for_both_sources(monkeypatch) -> None:
    seen: list[list[list[str]]] = []

    class FixtureBM25:
        def __init__(self, corpus: list[list[str]]) -> None:
            seen.append(corpus)

        def get_scores(self, query_tokens: list[str]) -> list[float]:
            assert query_tokens == ["lookup"]
            return [0.1, 0.8]

    monkeypatch.setattr("docspilot.eval.rrf_sensitivity.BM25Okapi", FixtureBM25)
    chunks = [
        _scored("p1", "pydantic", 1.0).chunk,
        _scored("f1", "fastapi", 1.0).chunk,
    ]

    ranked = global_bm25_rankings(chunks, ["lookup"], depth=2)

    assert seen == [
        [
            ["alpha", "beta", "gamma", "delta"],
            ["alpha", "beta", "gamma", "delta"],
        ]
    ]
    assert [item.chunk.id for item in ranked["lookup"]] == ["p1", "f1"]


def test_global_rank_fusion_uses_one_based_ranks_and_final_top_k() -> None:
    dense = [_scored("a", "fastapi", 0.9), _scored("b", "pydantic", 0.8)]
    bm25 = [_scored("b", "pydantic", 8.0), _scored("c", "fastapi", 7.0)]

    ranked = global_rank_fusion(dense, bm25, k=60, top_k=2)

    assert [item.chunk.id for item in ranked] == ["b", "a"]


def test_paired_hit_accounting_reports_recovered_lost_and_net() -> None:
    old = _item("old")
    new = _item("new")
    old_miss = _scored("old-miss", "fastapi", 0.9)
    new_hit = _scored("new", "fastapi", 0.8)
    chunks = {"fastapi": [old_miss.chunk, new_hit.chunk]}

    config = _make_config(
        "fixture",
        "fixture",
        [old, new],
        {"old": [old_miss], "new": [new_hit]},
        chunks,
        {"old"},
    )

    assert config["recovered_vs_current_hybrid"] == ["new"]
    assert config["lost_vs_current_hybrid"] == ["old"]
    assert config["net_strict_hits_vs_current_hybrid"] == 0
    assert config["metrics"]["strict"]["hit_rate@10"] == 0.5
