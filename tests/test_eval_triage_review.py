"""Offline tests for persisted M4a triage and review behavior."""

import json
from pathlib import Path

import pytest

from docspilot.eval import review
from docspilot.eval.corpus import PinnedCorpus
from docspilot.eval.dataset import (
    CandidatePayload,
    DatasetHeader,
    GeneratedWith,
    GoldEvidence,
    file_sha256,
    filter_candidates,
    make_item,
    triage_status,
    write_jsonl,
)


class FakeEmbedder:
    """Return separate fixture vectors so unrelated questions remain distinct."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Build deterministic one-hot vectors for the supplied temporary fixture."""
        return [
            [float(index == other) for other in range(len(texts))] for index in range(len(texts))
        ]


class FakeSearcher:
    """Return a known page as top result only for its fixture keyword."""

    def top_score(self, source: str, question: str) -> tuple[float, str | None]:
        """Provide the legacy score method without influencing the triage decision."""
        return (1.0, "https://docs.example/guide") if "covered" in question else (0.0, None)

    def top_pages(self, source: str, question: str, *, limit: int) -> list[str]:
        """Return only the documented fixture page for matching queries."""
        if "covered" not in question:
            return []
        return ["https://docs.example/guide"][:limit]


def make_fixture_item(question: str, *, answerable: bool = False):
    """Create a compact candidate whose metadata is isolated to this test module."""
    evidence = (
        [
            GoldEvidence(
                source="fastapi",
                url="https://docs.example/guide",
                heading_path=["Guide"],
                quote="FastAPI validates path parameter values using declared Python types.",
            )
        ]
        if answerable
        else []
    )
    return make_item(
        CandidatePayload(
            question=question,
            gold_evidence=evidence,
            reference_answer="It uses declared Python types." if answerable else "",
        ),
        source="fastapi",
        category="factual_lookup" if answerable else "unanswerable",  # type: ignore[arg-type]
        answerable=answerable,
        generated_with=GeneratedWith(provider="gemini", model="fixture", prompt_hash="a" * 64),
        corpus_version_value="fixture",
    )


def test_review_ui_names_each_triage_status_and_legacy_is_unscreened() -> None:
    """Review text accurately reflects per-ID heuristic status, including legacy records."""
    item = make_fixture_item("unanswerable example question")
    labels = {
        "screen_passed": "Automatic screen passed (heuristic)",
        "manual_review_required": "Manual review required: lexical evidence is inconclusive",
        "likely_answerable": "Likely answerable; excluded pending review",
        "unscreened": "Screen status unavailable",
    }
    for status, expected in labels.items():
        output: list[str] = []
        record = {} if status == "unscreened" else {"status": status}
        review._show_item(item, {}, {item.id: record}, output.append)
        assert any(expected in line for line in output)
    with pytest.raises(ValueError, match="Unknown unanswerable triage status"):
        triage_status({"status": "unknown"})


def test_review_queue_includes_likely_candidates_from_raw_file(tmp_path: Path, monkeypatch) -> None:
    """Likely items are reviewable by ID while raw candidates remain unchanged."""
    item = make_fixture_item("Likely candidate term")
    dataset_dir = tmp_path / "evals" / "datasets"
    dataset_dir.mkdir(parents=True)
    tuning_path = dataset_dir / "tuning.jsonl"
    test_path = dataset_dir / "test.jsonl"
    write_jsonl(tuning_path, [])
    write_jsonl(test_path, [])
    write_jsonl(dataset_dir / "raw_candidates.jsonl", [item])
    raw_hash = file_sha256(dataset_dir / "raw_candidates.jsonl")
    (dataset_dir / "unanswerable_triage.jsonl").write_text(
        json.dumps({"id": item.id, "status": "likely_answerable"}) + "\n",
        encoding="utf-8",
    )
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="fixture",
        corpus_version="fixture",
        seed=1,
        test_fraction=0.3,
        corpora={},
        files={
            "tuning.jsonl": file_sha256(tuning_path),
            "test.jsonl": file_sha256(test_path),
        },
    )
    (dataset_dir / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    corpus = PinnedCorpus(pins={}, corpus_version="fixture", documents={}, sections=())
    monkeypatch.setattr(review, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    output: list[str] = []

    review.review_dataset(
        dataset_dir=dataset_dir,
        corpus_cache=tmp_path / "corpora",
        pins_path=tmp_path / "pins.yaml",
        reviewer="Human Reviewer",
        final=True,
        input_fn=lambda _: "a",
        output=output.append,
    )

    assert any("Likely answerable; excluded pending review" in line for line in output)
    saved = review.load_jsonl(tuning_path)
    assert len(saved) == 1
    assert saved[0].id == item.id
    assert saved[0].verified is True
    assert file_sha256(dataset_dir / "raw_candidates.jsonl") == raw_hash


def test_temp_copy_filter_pipeline_writes_only_additive_triage(tmp_path: Path) -> None:
    """A complete fixture pipeline uses temporary files and retains the raw copy unchanged."""
    doc_url = "https://docs.example/guide"
    answerable = make_fixture_item(
        "How are path values checked?",
        answerable=True,
    )
    likely = make_fixture_item("covered magicword")
    manual = make_fixture_item("covered moonphase")
    screened = make_fixture_item("moonphase calendar")
    candidates = [answerable, likely, manual, screened]
    raw_path = tmp_path / "raw_candidates.jsonl"
    write_jsonl(raw_path, candidates)
    original_bytes = raw_path.read_bytes()
    documents = {
        ("fastapi", doc_url): (
            "FastAPI validates path parameter values using declared Python types. covered magicword"
        )
    }

    kept, report, records = filter_candidates(
        candidates,
        documents,
        FakeSearcher(),
        FakeEmbedder(),
        idf_cutoff=0.0,
    )
    triage_path = tmp_path / "unanswerable_triage.jsonl"
    triage_path.write_text(
        "".join(json.dumps(records[key], sort_keys=True) + "\n" for key in sorted(records)),
        encoding="utf-8",
    )

    assert {item.id for item in kept} == {answerable.id, manual.id, screened.id}
    assert report.output_count == 3
    assert records[likely.id]["status"] == "likely_answerable"
    assert records[manual.id]["status"] == "manual_review_required"
    assert records[screened.id]["status"] == "screen_passed"
    assert raw_path.read_bytes() == original_bytes
    assert triage_path.is_file()
    assert not (tmp_path / "unanswerable_checks.jsonl").exists()


def test_only_review_path_can_mark_generated_item_verified() -> None:
    """Generation metadata does not grant human verification."""
    generated = make_item(
        CandidatePayload(
            question="How does this generated candidate work?",
            gold_evidence=[
                GoldEvidence(
                    source="fastapi",
                    url="https://docs.example/guide",
                    heading_path=["Guide"],
                    quote="FastAPI validates path parameter values using declared Python types.",
                )
            ],
            reference_answer="It uses declared Python types.",
        ),
        source="fastapi",
        category="factual_lookup",
        answerable=True,
        generated_with=GeneratedWith(provider="gemini", model="fixture", prompt_hash="a" * 64),
        corpus_version_value="fixture",
    )
    assert generated.verified is False
    assert generated.verified_by is None
    assert generated.verified_at is None
