"""Tests for additive handwritten candidate intake into provisional datasets."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from docspilot.eval import extension, review
from docspilot.eval.corpus import PinnedCorpus, SourceSection
from docspilot.eval.dataset import (
    CandidatePayload,
    DatasetHeader,
    DatasetItem,
    FilterReport,
    GeneratedWith,
    GoldEvidence,
    corpus_version,
    file_sha256,
    load_jsonl,
    make_item,
    write_jsonl,
)


class FixtureEmbedder:
    """Return repeatable vectors with an optional deliberate near-duplicate group."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        dimension = len(texts) + 4
        for index, text in enumerate(texts):
            if "near-match-key" in text:
                slot = dimension - 1
            elif "existing accepted" in text:
                slot = dimension - 2
            else:
                slot = index
            vector = [0.0] * dimension
            vector[slot] = 1.0
            vectors.append(vector)
        return vectors


def _fixture_corpus() -> PinnedCorpus:
    """Create local docs and a matching immutable source pin."""
    from docspilot.eval.dataset import CorpusPin

    pin = CorpusPin(
        repo="https://example.invalid/fastapi.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="fixture-v1",
        license="MIT",
        commit="a" * 40,
    )
    pins = {"fastapi": pin}
    documents = {
        ("fastapi", f"https://docs.example/page-{index}"): (
            "FastAPI validates path parameter values using declared Python types."
            if index == 0
            else f"Generic fixture documentation page {index}."
        )
        for index in range(55)
    }
    sections = tuple(
        SourceSection("fastapi", url, ("Guide",), text, "fixture-v1", "MIT")
        for (source, url), text in documents.items()
    )
    return PinnedCorpus(pins, corpus_version(pins), documents, sections)


def _item(
    question: str,
    *,
    answerable: bool,
    corpus: PinnedCorpus,
    verified: bool = False,
) -> DatasetItem:
    """Create a deterministic item suitable for the extension fixture."""
    evidence = (
        [
            GoldEvidence(
                source="fastapi",
                url="https://docs.example/page-0",
                heading_path=["Guide"],
                quote="FastAPI validates path parameter values using declared Python types.",
            )
        ]
        if answerable
        else []
    )
    item = make_item(
        CandidatePayload(
            question=question,
            gold_evidence=evidence,
            reference_answer="FastAPI uses declared Python types." if answerable else "",
        ),
        source="fastapi",
        category="factual_lookup" if answerable else "unanswerable",
        answerable=answerable,
        generated_with=GeneratedWith(provider="gemini", model="fixture", prompt_hash="a" * 64),
        corpus_version_value=corpus.corpus_version,
    )
    if verified:
        item = item.model_copy(
            update={
                "verified": True,
                "verified_by": "Fixture Reviewer",
                "verified_at": datetime(2026, 1, 1, tzinfo=UTC),
            }
        )
    return item.model_copy(update={"split": "tuning"})


def _write_reviewed_source(
    root: Path,
    *,
    rejected_question: str = "Does FastAPI support rejected moonphase serialization?",
) -> tuple[Path, PinnedCorpus, list[DatasetItem]]:
    """Create a valid provisional directory with one accepted and one rejected item."""
    corpus = _fixture_corpus()
    source = root / "prepared" / "reviewed-source"
    source.mkdir(parents=True)
    accepted = _item(
        "How does FastAPI validate existing accepted path values?",
        answerable=True,
        corpus=corpus,
        verified=True,
    )
    rejected = _item(rejected_question, answerable=False, corpus=corpus)
    raw_items = [
        accepted.model_copy(update={"verified": False, "verified_by": None, "verified_at": None}),
        rejected,
    ]
    write_jsonl(source / "raw_candidates.jsonl", raw_items)
    write_jsonl(source / "tuning.jsonl", [accepted])
    (source / "test.jsonl").write_bytes(b"")
    (source / "corpus-pins.yaml").write_text("fixture pin bytes\n", encoding="utf-8")
    triage = {
        "id": rejected.id,
        "status": "screen_passed",
        "rare_terms": [],
        "top_pages": [],
        "triage_version": "fixture-v1",
        "parameters": {"idf_cutoff": 4.0, "top_k": 5},
    }
    (source / "unanswerable_triage.jsonl").write_text(
        json.dumps(triage, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    report = FilterReport(input_count=2, dropped={"near_duplicate_question": 0}, output_count=1)
    (source / "filter_report.json").write_text(
        json.dumps(report.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    (source / "review_decisions.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "id": item.id,
                    "action": action,
                    "reviewer": "Fixture Reviewer",
                    "reviewed_at": datetime(2026, 1, 1, tzinfo=UTC).isoformat(),
                },
                sort_keys=True,
            )
            + "\n"
            for item, action in ((accepted, "accepted"), (rejected, "rejected"))
        ),
        encoding="utf-8",
    )
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="reviewed-source",
        corpus_version=corpus.corpus_version,
        seed=42,
        test_fraction=0.3,
        corpora=corpus.pins,
        files={
            "tuning.jsonl": file_sha256(source / "tuning.jsonl"),
            "test.jsonl": file_sha256(source / "test.jsonl"),
        },
    )
    (source / "header.json").write_text(header.model_dump_json(indent=2) + "\n", encoding="utf-8")
    manifest = {
        "manifest_version": "1.0",
        "notice": review._PROVISIONAL_NOTICE,
        "input_file": "raw_candidates.jsonl",
        "input_sha256": file_sha256(source / "raw_candidates.jsonl"),
        "triage_version": "fixture-v1",
        "triage_parameters": {"idf_cutoff": 4.0, "top_k": 5},
        "corpus_version": corpus.corpus_version,
        "corpus_pins": {name: pin.model_dump(mode="json") for name, pin in corpus.pins.items()},
        "embedding_model": "fixture",
        "counts": {
            "raw_candidates": 2,
            "prepared_items": 1,
            "triage_by_status": {"screen_passed": 1},
            "prepared_by_source": {"fastapi": 1},
            "prepared_by_answerability": {"answerable": 1},
            "triage_by_source_and_status": {"fastapi": {"screen_passed": 1}},
            "triage_by_answerability": {"unanswerable": {"screen_passed": 1}},
            "deduplicated": 0,
            "filter_drops": {"near_duplicate_question": 0},
        },
        "current_minimums": {
            "required_total": 200,
            "required_unanswerable": 40,
            "would_be_met": False,
        },
        "files": {
            name: file_sha256(source / name)
            for name in (
                "raw_candidates.jsonl",
                "corpus-pins.yaml",
                "tuning.jsonl",
                "test.jsonl",
                "unanswerable_triage.jsonl",
                "filter_report.json",
                "header.json",
            )
        },
    }
    (source / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return source, corpus, [accepted, rejected]


def _patch_extension(monkeypatch: pytest.MonkeyPatch, corpus: PinnedCorpus) -> None:
    """Keep corpus and embeddings local and deterministic in tests."""
    monkeypatch.setattr(extension, "load_pinned_corpus", lambda *args, **kwargs: corpus)
    monkeypatch.setattr(
        extension,
        "SentenceTransformerEmbedder",
        lambda model, *, local_files_only: FixtureEmbedder(),
    )


def test_extend_preview_is_read_only_and_uses_human_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preview reports accepted candidates without creating an output directory."""
    source, corpus, _ = _write_reviewed_source(tmp_path)
    questions = tmp_path / "handwritten.jsonl"
    questions.write_text(
        json.dumps({"source": "fastapi", "question": "Does FastAPI support moonphase widgets?"})
        + "\n",
        encoding="utf-8",
    )
    _patch_extension(monkeypatch, corpus)
    result = extension.extend_dataset(
        source_dir=source, questions_path=questions, corpus_cache=tmp_path / "cache"
    )
    assert not result.output_dir.exists()
    assert len(result.accepted_items) == 1
    candidate = result.accepted_items[0]
    assert candidate.generated_with.provider == "human"
    assert candidate.verified is False
    repeated = extension.extend_dataset(
        source_dir=source, questions_path=questions, corpus_cache=tmp_path / "cache"
    )
    assert repeated.accepted_items[0].id == candidate.id
    assert repeated.output_dir == result.output_dir


def test_extend_write_preserves_reviewed_bytes_and_does_not_resurrect_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write mode creates a new version with original data and decisions as prefixes."""
    source, corpus, original_items = _write_reviewed_source(tmp_path)
    source_files = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    questions = tmp_path / "handwritten.jsonl"
    new_question = "Does FastAPI support moonphase widgets?"
    duplicate_rejection = original_items[1].question
    questions.write_text(
        "".join(
            json.dumps({"source": "fastapi", "question": question}) + "\n"
            for question in (new_question, duplicate_rejection)
        ),
        encoding="utf-8",
    )
    _patch_extension(monkeypatch, corpus)
    result = extension.extend_dataset(
        source_dir=source,
        questions_path=questions,
        corpus_cache=tmp_path / "cache",
        write=True,
    )
    output = result.output_dir
    assert output != source and output.exists()
    for filename, content in source_files.items():
        assert (source / filename).read_bytes() == content
    assert (output / "review_decisions.jsonl").read_bytes() == source_files[
        "review_decisions.jsonl"
    ]
    assert (output / "tuning.jsonl").read_bytes().startswith(source_files["tuning.jsonl"])
    assert (
        (output / "raw_candidates.jsonl")
        .read_bytes()
        .startswith(source_files["raw_candidates.jsonl"])
    )
    extended = load_jsonl(output / "tuning.jsonl")
    added = [item for item in extended if item.question == new_question]
    assert len(added) == 1
    assert added[0].verified is False
    assert added[0].generated_with.provider == "human"
    assert all(item.id != original_items[1].id for item in extended)
    assert review._dataset_is_sealed(output) is False
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["notice"] == review._PROVISIONAL_NOTICE
    assert (
        manifest["extensions"][0]["source_manifest_sha256"]
        == hashlib.sha256(source_files["manifest.json"]).hexdigest()
    )


def test_extend_drops_cross_dataset_near_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing raw questions participate in deduplication without being rewritten."""
    source, corpus, _ = _write_reviewed_source(
        tmp_path, rejected_question="Does FastAPI support near-match-key serialization?"
    )
    source_raw = (source / "raw_candidates.jsonl").read_bytes()
    questions = tmp_path / "handwritten.jsonl"
    questions.write_text(
        json.dumps(
            {"source": "fastapi", "question": "Does FastAPI support near-match-key widgets?"}
        )
        + "\n",
        encoding="utf-8",
    )
    _patch_extension(monkeypatch, corpus)
    result = extension.extend_dataset(
        source_dir=source, questions_path=questions, corpus_cache=tmp_path / "cache"
    )
    assert result.dropped["near_duplicate_question"] == 1
    assert not result.accepted_items
    assert (source / "raw_candidates.jsonl").read_bytes() == source_raw


def test_extend_refuses_sealed_source_and_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The extension path only accepts provisional sources and fresh destinations."""
    source, corpus, _ = _write_reviewed_source(tmp_path)
    questions = tmp_path / "handwritten.jsonl"
    questions.write_text(
        json.dumps({"source": "fastapi", "question": "Does FastAPI support moonphase widgets?"})
        + "\n",
        encoding="utf-8",
    )
    _patch_extension(monkeypatch, corpus)
    manifest_path = source / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    manifest = json.loads(original_manifest)
    manifest["status"] = "sealed"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PermissionError, match="valid provisional"):
        extension.extend_dataset(
            source_dir=source, questions_path=questions, corpus_cache=tmp_path / "cache"
        )
    manifest_path.write_bytes(original_manifest)

    output = source.parent / "taken"
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        extension.extend_dataset(
            source_dir=source,
            questions_path=questions,
            corpus_cache=tmp_path / "cache",
            output_dir=output,
        )


def test_extend_write_failure_leaves_no_partial_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A publication error removes the staging directory and preserves its source."""
    source, corpus, _ = _write_reviewed_source(tmp_path)
    source_snapshot = {path.name: path.read_bytes() for path in source.iterdir() if path.is_file()}
    questions = tmp_path / "handwritten.jsonl"
    questions.write_text(
        json.dumps({"source": "fastapi", "question": "Does FastAPI support moonphase widgets?"})
        + "\n",
        encoding="utf-8",
    )
    _patch_extension(monkeypatch, corpus)
    monkeypatch.setattr(
        extension.os, "rename", lambda *args: (_ for _ in ()).throw(OSError("blocked"))
    )
    with pytest.raises(OSError, match="blocked"):
        extension.extend_dataset(
            source_dir=source,
            questions_path=questions,
            corpus_cache=tmp_path / "cache",
            write=True,
        )
    assert {
        path.name: path.read_bytes() for path in source.iterdir() if path.is_file()
    } == source_snapshot
    assert not list(source.parent.glob(".*.tmp-*"))


def test_eval_extend_cli_exposes_preview_and_explicit_write_flag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The extension CLI defaults to preview and exposes an explicit write switch."""
    from docspilot import cli

    monkeypatch.setattr(
        "sys.argv",
        ["docspilot", "eval-extend", "--help"],
    )
    with pytest.raises(SystemExit) as exc_info:
        cli.main()
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "--questions" in captured.out
    assert "--write" in captured.out
