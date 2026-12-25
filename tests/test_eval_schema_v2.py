"""Synthetic schema-v2 tests; all files are isolated under pytest temporary paths."""

from __future__ import annotations

import json
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import docspilot.eval.dataset as dataset
from docspilot.eval.dataset import (
    CandidatePayload,
    CorpusPin,
    DatasetItem,
    GeneratedWith,
    GoldEvidence,
    make_item,
    split_by_section,
    write_jsonl,
)

BEHAVIORS = (
    "direct_grounded_answer",
    "grounded_negative",
    "qualified_answer",
    "partial_with_uncertainty",
    "evidence_based_abstention",
    "clarification",
)
CLASSES = ("A", "B", "C", "D", "E", "F")
CATEGORIES = (
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
)
EXPECTED_FINAL_MATRIX = {
    ("A", "direct_grounded_answer", True),
    ("B", "grounded_negative", True),
    ("C", "qualified_answer", True),
    ("C", "partial_with_uncertainty", False),
    ("D", "evidence_based_abstention", False),
    ("E", "clarification", True),
}


def make_v1_item(
    *,
    answerable: bool = True,
    category: str = "factual_lookup",
    index: int = 0,
) -> DatasetItem:
    """Build a v1 record with a unique documented section when answerable."""
    source = "fastapi"
    evidence = (
        [
            GoldEvidence(
                source=source,
                url=f"https://docs.example/section-{index}",
                heading_path=[f"Section {index}"],
                quote=f"Documented fact for section {index}.",
            )
        ]
        if answerable
        else []
    )
    return make_item(
        CandidatePayload(
            question=f"How does FastAPI handle fixture question {index}?",
            gold_evidence=evidence,
            reference_answer=f"It follows fixture rule {index}." if answerable else "",
        ),
        source=source,
        category=category,  # type: ignore[arg-type]
        answerable=answerable,
        generated_with=GeneratedWith(provider="fixture", model="fixture", prompt_hash="a" * 64),
        corpus_version_value="fixture-corpus",
    )


def make_v2_payload(
    *,
    answerability_class: str,
    expected_behavior: str | None,
    answerable: bool | None,
    category: str | None = "factual_lookup",
    legacy_answerable: bool | None = None,
) -> dict[str, Any]:
    """Return one schema-v2 input record for model and matrix tests."""
    return {
        "id": f"v2-{answerability_class}-{expected_behavior}-{answerable}",
        "question": "How does the documented fixture behavior work?",
        "category": category,
        "answerability_class": answerability_class,
        "expected_behavior": expected_behavior,
        "answerable": answerable,
        "legacy_answerable": legacy_answerable,
        "source": "fastapi",
        "gold_evidence": [],
        "reference_answer": "",
        "split": "tuning",
        "verified": False,
        "verified_by": None,
        "verified_at": None,
        "generated_with": {
            "provider": "fixture",
            "model": "fixture",
            "prompt_hash": "b" * 64,
        },
        "corpus_version": "fixture-corpus",
    }


def test_v2_final_class_behavior_binary_cross_product_is_exact() -> None:
    """Only the documented class/behavior/derived-label combinations are final eligible."""
    item_model = dataset.DatasetItemV2
    is_eligible = dataset.is_v2_final_eligible
    accepted: set[tuple[str, str, bool]] = set()
    for answerability_class in CLASSES:
        for behavior in BEHAVIORS:
            for answerable in (False, True):
                category = "ambiguous" if answerability_class == "E" else "factual_lookup"
                record = make_v2_payload(
                    answerability_class=answerability_class,
                    expected_behavior=behavior,
                    answerable=answerable,
                    category=category,
                )
                try:
                    item = item_model.model_validate(record)
                except ValidationError:
                    continue
                if is_eligible(item):
                    accepted.add((answerability_class, behavior, answerable))
    unexpected = accepted - EXPECTED_FINAL_MATRIX
    missing = EXPECTED_FINAL_MATRIX - accepted
    assert not unexpected and not missing, (
        f"accepted but unexpected: {sorted(unexpected)}; expected but rejected: {sorted(missing)}"
    )


def test_v2_ambiguous_class_requires_ambiguous_category_and_f_is_provisional_only() -> None:
    """E is final eligible only for intentional ambiguity; F has no behavior."""
    item_model = dataset.DatasetItemV2
    is_eligible = dataset.is_v2_final_eligible
    e_record = make_v2_payload(
        answerability_class="E",
        expected_behavior="clarification",
        answerable=True,
        category="factual_lookup",
    )
    with pytest.raises(ValidationError, match="ambiguous"):
        item_model.model_validate(e_record)
    f_item = item_model.model_validate(
        make_v2_payload(
            answerability_class="F",
            expected_behavior=None,
            answerable=None,
            legacy_answerable=False,
        )
    )
    assert not is_eligible(f_item)
    f_with_behavior = make_v2_payload(
        answerability_class="F",
        expected_behavior="clarification",
        answerable=False,
    )
    with pytest.raises(ValidationError):
        item_model.model_validate(f_with_behavior)


def test_v2_rejects_unknown_categories_classes_behaviors_and_contradictory_labels() -> None:
    """V2 rejects unsupported values and labels inconsistent with semantic pairs."""
    item_model = dataset.DatasetItemV2
    valid = make_v2_payload(
        answerability_class="A",
        expected_behavior="direct_grounded_answer",
        answerable=True,
    )
    for field, value in (
        ("category", "unanswerable"),
        ("category", "unknown"),
        ("answerability_class", "G"),
        ("expected_behavior", "unknown"),
        ("answerable", False),
        ("legacy_answerable", True),
    ):
        with pytest.raises(ValidationError):
            item_model.model_validate(valid | {field: value})


def test_v1_to_v2_conversion_is_nonmutating_unresolved_and_unverified() -> None:
    """Conversion preserves known question types without inferring semantic classes."""
    convert = dataset.convert_v1_item_to_v2_provisional
    is_eligible = dataset.is_v2_final_eligible
    for original in (
        make_v1_item(answerable=True, category="ambiguous", index=1).model_copy(
            update={"verified": True, "verified_by": "Human", "verified_at": None}
        ),
        make_v1_item(answerable=False, category="unanswerable", index=2).model_copy(
            update={"verified": True, "verified_by": "Human", "verified_at": None}
        ),
    ):
        before = original.model_dump(mode="json")
        converted = convert(original)
        assert original.model_dump(mode="json") == before
        assert converted.answerability_class is None
        assert converted.expected_behavior is None
        assert converted.answerable is None
        assert converted.legacy_answerable is original.answerable
        assert converted.verified is False
        assert converted.verified_by is None and converted.verified_at is None
        assert converted.category == (original.category if original.answerable else None)
        assert not is_eligible(converted)


def test_v2_header_policy_and_record_dispatch_are_versioned(tmp_path: Path) -> None:
    """Header policy is v2-only and records must match the selected schema version."""
    load_header = dataset.load_dataset_header
    load_records = dataset.load_versioned_jsonl
    header_v2 = dataset.DatasetHeaderV2
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="c" * 40,
    )
    v2_header = header_v2(
        schema_version="2.0",
        answerability_policy_version=dataset.ANSWERABILITY_POLICY_VERSION,
        dataset_version="fixture-v2",
        corpus_version="fixture-corpus",
        seed=42,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={},
    )
    header_path = tmp_path / "header.json"
    header_path.write_text(v2_header.model_dump_json(), encoding="utf-8")
    assert load_header(header_path).schema_version == "2.0"
    with pytest.raises(ValidationError, match="answerability_policy_version"):
        header_v2.model_validate(v2_header.model_dump(exclude={"answerability_policy_version"}))
    with pytest.raises(ValidationError):
        header_v2.model_validate(
            v2_header.model_dump() | {"answerability_policy_version": "unknown"}
        )
    with pytest.raises(ValueError, match="schema version"):
        unknown_path = tmp_path / "unknown.json"
        unknown_path.write_text(
            v2_header.model_dump_json().replace('"2.0"', '"9.0"'), encoding="utf-8"
        )
        load_header(unknown_path)

    v1_path = tmp_path / "v1.jsonl"
    write_jsonl(v1_path, [make_v1_item()])
    with pytest.raises(ValueError, match="record.*schema|schema.*record"):
        load_records(v1_path, schema_version="2.0")
    v2_path = tmp_path / "v2.jsonl"
    v2_path.write_text(
        json.dumps(
            make_v2_payload(
                answerability_class="A",
                expected_behavior="direct_grounded_answer",
                answerable=True,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="record.*schema|schema.*record"):
        load_records(v2_path, schema_version="1.0")


def test_v1_canonical_jsonl_load_and_reserialize_is_byte_stable(tmp_path: Path) -> None:
    """The v1 writer remains byte-compatible for answerable and unanswerable records."""
    load_records = dataset.load_versioned_jsonl
    path = tmp_path / "v1.jsonl"
    write_jsonl(
        path,
        [
            make_v1_item(answerable=True, category="ambiguous", index=3),
            make_v1_item(answerable=False, category="unanswerable", index=4),
        ],
    )
    before = path.read_bytes()
    loaded = load_records(path, schema_version="1.0")
    write_jsonl(path, loaded)
    assert path.read_bytes() == before


def test_promoted_v1_round_trip_serialization_preserves_seal_without_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production JSONL writer reproduces sealed bytes without touching the fixture."""
    from docspilot.eval import promotion
    from test_eval_promotion import _fixture_items, _write_provisional

    source = _write_provisional(tmp_path, _fixture_items())
    destination = tmp_path / "final" / "m4a-reviewed-1"
    promotion.promote_dataset(
        source_dir=source,
        output_dir=destination,
        dataset_version=destination.name,
        apply=True,
    )
    assert dataset.verify_finalized_manifest(destination)
    original_bytes = {
        split: (destination / f"{split}.jsonl").read_bytes() for split in ("tuning", "test")
    }
    loaded = {
        split: dataset.load_split(destination, split, final=True) for split in ("tuning", "test")
    }
    serialized: dict[str, str] = {}

    def no_mkdir(
        path: Path,
        mode: int = 0o777,
        parents: bool = False,
        exist_ok: bool = False,
    ) -> None:
        del path, mode, parents, exist_ok

    def capture_write_text(
        path: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        buffer = BytesIO()
        stream = TextIOWrapper(
            buffer,
            encoding=encoding or "utf-8",
            errors=errors or "strict",
            newline=newline,
        )
        written = stream.write(data)
        stream.flush()
        serialized[path.name.removesuffix(".tmp")] = buffer.getvalue()
        stream.detach()
        return written

    def no_replace(path: Path, target: Path) -> Path:
        del path
        return target

    with monkeypatch.context() as patch:
        patch.setattr(Path, "mkdir", no_mkdir)
        patch.setattr(Path, "write_text", capture_write_text)
        patch.setattr(Path, "replace", no_replace)
        for split in ("tuning", "test"):
            dataset.write_jsonl(tmp_path / f"{split}.jsonl", loaded[split])

    assert {split: serialized[f"{split}.jsonl"] for split in loaded} == original_bytes
    assert dataset.verify_finalized_manifest(destination)


def test_generation_default_finalization_header_remains_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generation finalizer retains its v1 output default without model/network access."""
    from types import SimpleNamespace

    from docspilot.eval import generation

    items = [
        make_v1_item(
            answerable=index < 160,
            category="factual_lookup" if index < 160 else "unanswerable",
            index=index,
        )
        for index in range(200)
    ]
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="f" * 40,
    )
    corpus = SimpleNamespace(sections=[], documents={}, pins={"fastapi": pin})
    report = dataset.FilterReport(input_count=200, dropped={}, output_count=200)
    monkeypatch.setattr(generation, "SentenceTransformerEmbedder", lambda *args, **kwargs: object())
    monkeypatch.setattr(generation, "to_bm25_passages", lambda value: [])
    monkeypatch.setattr(generation, "LocalBM25Searcher", lambda passages: object())
    monkeypatch.setattr(
        generation,
        "filter_candidates",
        lambda *args, **kwargs: (items, report, {}),
    )
    destination = tmp_path / "generated"
    generation.finalize_dataset(corpus=corpus, dataset_dir=destination, candidates=items, seed=42)
    header = json.loads((destination / "header.json").read_text(encoding="utf-8"))
    assert header["schema_version"] == "1.0"
    assert "answerability_policy_version" not in header


def test_v2_stats_and_section_split_support_unresolved_provisional_records() -> None:
    """Stats distinguish D from C-partial and splitting accepts converted provisional data."""
    convert = dataset.convert_v1_item_to_v2_provisional
    count_v2 = dataset.count_v2_items
    items = [convert(make_v1_item(answerable=True, index=index)) for index in range(3)] + [
        convert(make_v1_item(answerable=False, category="unanswerable", index=index + 3))
        for index in range(3)
    ]
    stats = count_v2(items)
    assert dataset.count_items(items) == stats
    assert any(item.legacy_answerable is True for item in items)
    assert stats["answerable"] == 0
    assert stats["unanswerable"] == 0
    assert stats["unresolved_answerability"] == 6
    split = split_by_section(items, seed=7)
    assert {item.split for item in split} <= {"tuning", "test"}
    sections_by_split = {
        item.split: {(e.source, e.url, tuple(e.heading_path)) for e in item.gold_evidence}
        for item in split
    }
    assert not sections_by_split.get("tuning", set()) & sections_by_split.get("test", set())


def test_v2_stats_counts_class_d_not_c_partial_as_unanswerable() -> None:
    """The SPEC unanswerable count is class D; class-C partial is reported separately."""
    item_model = dataset.DatasetItemV2
    count_v2 = dataset.count_v2_items
    items = [
        item_model.model_validate(
            make_v2_payload(
                answerability_class="C",
                expected_behavior="partial_with_uncertainty",
                answerable=False,
            )
        ),
        item_model.model_validate(
            make_v2_payload(
                answerability_class="D",
                expected_behavior="evidence_based_abstention",
                answerable=False,
            )
        ),
    ]
    stats = count_v2(items)
    assert stats["unanswerable"] == 1
    assert stats["c_partial_with_uncertainty"] == 1


def test_c_partial_accepts_supporting_evidence_and_partial_reference() -> None:
    """A partial answer can retain evidence while its derived binary stays false."""
    payload = make_v2_payload(
        answerability_class="C",
        expected_behavior="partial_with_uncertainty",
        answerable=False,
    )
    payload["gold_evidence"] = [
        {
            "source": "fastapi",
            "url": "https://docs.example/partial",
            "heading_path": ["Partial behavior"],
            "quote": "The documented behavior covers part of this case.",
        }
    ]
    payload["reference_answer"] = "It covers the documented case, but not every scenario."

    item = dataset.DatasetItemV2.model_validate(payload)

    assert item.answerability_class == "C"
    assert item.expected_behavior == "partial_with_uncertainty"
    assert item.answerable is False
    assert item.gold_evidence[0].quote == "The documented behavior covers part of this case."
    assert item.reference_answer == "It covers the documented case, but not every scenario."


def test_v2_versioned_split_loads_provisional_and_requires_final_manifest(tmp_path: Path) -> None:
    """The header dispatches provisional records; final reads require a sealed artifact."""
    item_model = dataset.DatasetItemV2
    header_model = dataset.DatasetHeaderV2
    load_split_v = dataset.load_versioned_split
    root = tmp_path / "v2"
    root.mkdir()
    item = item_model.model_validate(
        make_v2_payload(
            answerability_class=None,
            expected_behavior=None,
            answerable=None,
            category=None,
            legacy_answerable=False,
        )
    )
    tuning_path = root / "tuning.jsonl"
    tuning_path.write_text(item.model_dump_json() + "\n", encoding="utf-8")
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="d" * 40,
    )
    header = header_model(
        schema_version="2.0",
        answerability_policy_version=dataset.ANSWERABILITY_POLICY_VERSION,
        dataset_version="fixture-v2",
        corpus_version="fixture-corpus",
        seed=42,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={"tuning.jsonl": dataset.file_sha256(tuning_path)},
    )
    (root / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    loaded = load_split_v(root, "tuning")
    assert len(loaded) == 1 and loaded[0].answerable is None
    with pytest.raises(ValueError, match="validation_level"):
        load_split_v(root, "tuning", final=True)


@pytest.mark.parametrize("marker", ["ledger", "conversion_provenance", "v2_manifest"])
def test_v1_and_legacy_loader_refuse_v2_artifacts_before_loading_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker: str,
) -> None:
    """A v1 header or legacy opt-in cannot downgrade a directory with v2 artifacts."""
    source = tmp_path / marker
    source.mkdir()
    item = make_v1_item()
    dataset.write_jsonl(source / "tuning.jsonl", [item])
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="fixture",
        license="MIT",
        commit="f" * 40,
    )
    header = dataset.DatasetHeader(
        schema_version="1.0",
        dataset_version="legacy-header",
        corpus_version="fixture-corpus",
        seed=1,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={"tuning.jsonl": dataset.file_sha256(source / "tuning.jsonl")},
    )
    (source / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    if marker == "ledger":
        (source / "ledger" / "events").mkdir(parents=True)
    elif marker == "conversion_provenance":
        (source / "conversion_provenance.json").write_text("{}", encoding="utf-8")
    else:
        (source / "manifest.json").write_text(
            '{"manifest_version":"2.0","schema_version":"1.0"}', encoding="utf-8"
        )

    monkeypatch.setattr(
        dataset,
        "load_jsonl",
        lambda *args, **kwargs: pytest.fail("v2 artifacts must be rejected before v1 records"),
    )
    with pytest.raises(ValueError, match="schema-v2 artifacts"):
        dataset.load_split(source, "tuning", final=True, allow_unsealed_legacy=True)


def test_v2_strict_loader_rejects_unresolved_records(tmp_path: Path) -> None:
    """V2 provisional records can be read, but unresolved records cannot be finalized."""
    item_model = dataset.DatasetItemV2
    validate_final = dataset.validate_v2_final_item
    item = item_model.model_validate(
        make_v2_payload(
            answerability_class=None,
            expected_behavior=None,
            answerable=None,
            category=None,
            legacy_answerable=False,
        )
    )
    with pytest.raises(ValueError, match="unresolved"):
        validate_final(item)


def test_promotion_refuses_v2_header_before_loading_v1_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manifest-bearing v2 sources are refused before record or seal processing."""
    from docspilot.eval import promotion

    monkeypatch.setattr(
        promotion, "load_jsonl", lambda *args, **kwargs: pytest.fail("v1 records were read")
    )
    monkeypatch.setattr(
        promotion,
        "_dataset_is_sealed",
        lambda *args, **kwargs: pytest.fail("promotion continued beyond v2 guard"),
    )

    header_model = dataset.DatasetHeaderV2
    source = tmp_path / "v2-source"
    source.mkdir()
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="e" * 40,
    )
    header = header_model(
        schema_version="2.0",
        answerability_policy_version=dataset.ANSWERABILITY_POLICY_VERSION,
        dataset_version="fixture-v2",
        corpus_version="fixture-corpus",
        seed=42,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={},
    )
    (source / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    (source / "manifest.json").write_text('{"notice":"provisional"}', encoding="utf-8")
    with pytest.raises(PermissionError, match="manifest-bearing"):
        promotion.plan_promotion(
            source_dir=source,
            output_dir=tmp_path / "final" / "v2-final",
            dataset_version="v2-final",
        )


@pytest.mark.parametrize("review_mode", ["final", "tuning"])
def test_review_commands_remain_v1_only_for_v2_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_mode: str
) -> None:
    """The existing review flows fail clearly instead of interpreting v2 as v1."""
    from docspilot.eval import review

    header_model = dataset.DatasetHeaderV2
    pin = CorpusPin(
        repo="https://example.invalid/docs.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="9" * 40,
    )
    header = header_model(
        schema_version="2.0",
        answerability_policy_version=dataset.ANSWERABILITY_POLICY_VERSION,
        dataset_version="fixture-v2",
        corpus_version="fixture-corpus",
        seed=42,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={},
    )
    (tmp_path / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(review, "_dataset_is_sealed", lambda path: False)
    with pytest.raises(ValueError, match="Phase 2B|conversion_provenance"):
        if review_mode == "final":
            review.review_dataset(
                dataset_dir=tmp_path,
                corpus_cache=tmp_path,
                pins_path=tmp_path / "pins.yaml",
                reviewer="Tester",
                final=True,
                input_fn=lambda _: pytest.fail("v2 review must refuse before input"),
                output=lambda _: None,
            )
        else:
            review.review_tuning_only(
                dataset_dir=tmp_path,
                corpus_cache=tmp_path,
                pins_path=tmp_path / "pins.yaml",
                reviewer="Tester",
                actor="Tester",
                input_fn=lambda _: pytest.fail("v2 review must refuse before input"),
                output=lambda _: None,
            )


def test_generation_finalizer_refuses_v2_before_local_processing(tmp_path: Path) -> None:
    """V2 candidates cannot enter the v1 finalizer before effective verification exists."""
    from docspilot.eval import generation

    item_model = dataset.DatasetItemV2
    item = item_model.model_validate(
        make_v2_payload(
            answerability_class="A",
            expected_behavior="direct_grounded_answer",
            answerable=True,
        )
    )
    with pytest.raises(ValueError, match="Phase 2B"):
        generation.finalize_dataset(
            corpus=None,  # type: ignore[arg-type]
            dataset_dir=tmp_path / "final",
            candidates=[item],  # type: ignore[list-item]
            seed=42,
        )
