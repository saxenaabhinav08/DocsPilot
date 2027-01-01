"""Offline validation, filtering, split, and span matching for M4a dataset records."""

import json
import math
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from docspilot.eval.corpus import checkout_pinned_source
from docspilot.eval.dataset import (
    CATEGORIES,
    CandidatePayload,
    CorpusPassage,
    CorpusPin,
    DatasetHeader,
    DatasetItem,
    GeneratedWith,
    GoldEvidence,
    LocalBM25Searcher,
    deduplicate_questions,
    evidence_exists,
    filter_evidence,
    filter_reference_answers,
    filter_unanswerable,
    force_unverified_unanswerables_to_tuning,
    item_matches_chunk,
    load_jsonl,
    load_split,
    make_item,
    question_text_filter,
    split_by_section,
    stratified_review_order,
    triage_status,
    triage_unanswerable,
)
from docspilot.ingest.chunkers import fixed_size, heading_aware, recursive_character
from docspilot.ingest.models import Chunk


def make_item_for(
    *,
    source: str = "fastapi",
    category: str = "factual_lookup",
    answerable: bool = True,
    url: str = "https://docs.example/guide",
    heading: str = "Path parameters",
    question: str = "How are path values checked?",
    quote: str = "FastAPI validates path parameter values using declared Python types.",
) -> DatasetItem:
    """Build a complete valid item with one document-level evidence span."""
    payload = CandidatePayload(
        question=question,
        gold_evidence=(
            [
                GoldEvidence(
                    source=source,
                    url=url,
                    heading_path=[heading],
                    quote=quote,
                )
            ]
            if answerable
            else []
        ),
        reference_answer="FastAPI validates declared path value types." if answerable else "",
    )
    return make_item(
        payload,
        source=source,
        category=category,  # type: ignore[arg-type]
        answerable=answerable,
        generated_with=GeneratedWith(provider="gemini", model="fixture", prompt_hash="a" * 64),
        corpus_version_value="fixture-corpus",
    )


class FakeEmbedder:
    """Small deterministic embedding fixture for duplicate filtering."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Map duplicate labels to identical vectors."""
        return [[1.0, 0.0] if "duplicate" in text else [0.0, 1.0] for text in texts]


class FakeSearcher:
    """Source-local retrieval fixture for unanswerable screening."""

    def top_score(self, source: str, question: str) -> tuple[float, str | None]:
        """Return a stable fixture score for the compatibility protocol method."""
        return (9.0, "https://docs.example/known") if "covered" in question else (0.0, None)

    def top_pages(self, source: str, question: str, *, limit: int) -> list[str]:
        """Rank the known page only when the query contains its distinctive term."""
        return ["https://docs.example/known"][:limit] if "covered" in question else []


def test_schema_rejects_unknown_category_and_records_provenance() -> None:
    """Pydantic validates the required dataset schema and generation provenance."""
    item = make_item_for()
    assert DatasetItem.model_validate(item.model_dump()) == item
    invalid = item.model_dump() | {"category": "unsupported"}
    with pytest.raises(ValidationError):
        DatasetItem.model_validate(invalid)


def test_corpus_checkout_uses_exact_pinned_commit_without_network(tmp_path) -> None:
    """Dataset corpus setup checks out the declared Git SHA, not the moving default branch."""
    import subprocess

    repo = tmp_path / "origin"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "guide.md").write_text("# Guide\nPinned text.\n", encoding="utf-8")
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dataset Test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "dataset@example.invalid"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "pinned docs"], check=True, capture_output=True
    )
    revision = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    pin = CorpusPin(
        repo=str(repo),
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit=revision,
    )

    checkout = checkout_pinned_source("fastapi", pin, tmp_path / "corpora")

    actual = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert actual == revision
    assert (checkout / "docs" / "guide.md").read_text(encoding="utf-8") == "# Guide\nPinned text.\n"


def test_evidence_filter_requires_verbatim_quote_in_cited_source_document() -> None:
    """Answerable items survive only when every quote exists verbatim in its document."""
    valid = make_item_for()
    invalid = make_item_for(
        question="How does FastAPI validate path values?", quote="made up quote"
    )
    docs = {
        (
            "fastapi",
            "https://docs.example/guide",
        ): "FastAPI validates path parameter values using declared Python types."
    }

    kept, dropped = filter_evidence([valid, invalid], docs)

    assert evidence_exists(valid, docs)
    assert not evidence_exists(invalid, docs)
    assert kept == [valid]
    assert dropped == 1


def test_question_and_reference_filters_report_each_drop_reason() -> None:
    """Empty/short/long questions and missing answerable references are counted separately."""
    valid = make_item_for()
    missing_answer = valid.model_copy(update={"reference_answer": ""})
    items = [
        valid.model_copy(update={"question": ""}),
        valid.model_copy(update={"question": "How?"}),
        valid.model_copy(update={"question": "Can this test item work? " * 40}),
        missing_answer,
    ]
    kept, question_drops = question_text_filter(items)
    kept, reference_drops = filter_reference_answers(kept)

    assert question_drops == {
        "empty_question": 1,
        "question_too_short": 1,
        "question_too_long": 1,
    }
    assert reference_drops == 1
    assert kept == []


def test_near_duplicate_questions_are_removed_with_local_embeddings() -> None:
    """Question deduplication keeps the first vector-equivalent candidate."""
    items = [
        make_item_for(question="How do duplicate parameter checks work?"),
        make_item_for(question="Can you explain duplicate path validation?"),
        make_item_for(question="How are unique path values checked?"),
    ]
    kept, dropped = deduplicate_questions(items, FakeEmbedder())

    assert dropped == 1
    assert len(kept) == 2
    assert kept[0].id == items[0].id


def test_section_split_keeps_evidence_groups_together() -> None:
    """Every source-document section is assigned to exactly one dataset split."""
    items = [
        make_item_for(
            source=source,
            category=category,
            answerable=category != "unanswerable",
            url=f"https://docs.example/{source}/{category}/{section}",
            question=f"How does {source} handle {category} case {section}?",
        )
        for source in ("fastapi", "pydantic")
        for category in CATEGORIES
        for section in range(3)
    ]
    split = split_by_section(items, seed=41)
    membership: dict[tuple[str, str, tuple[str, ...]], set[str]] = {}
    for item in split:
        for evidence in item.gold_evidence:
            key = (evidence.source, evidence.url, tuple(evidence.heading_path))
            membership.setdefault(key, set()).add(item.split)

    assert split and all(len(splits) == 1 for splits in membership.values())
    assert {item.split for item in split} == {"tuning", "test"}
    assert 0.2 <= sum(item.split == "test" for item in split) / len(split) <= 0.4
    by_stratum = Counter((item.source, item.category, item.split) for item in split)
    assert all(
        by_stratum[(source, category, split_name)]
        for source in ("fastapi", "pydantic")
        for category in CATEGORIES
        for split_name in ("tuning", "test")
    )


def test_test_split_loader_requires_final_and_checks_file_hash(tmp_path) -> None:
    """Tuning cannot load test data by accident, and final loads verify its hash."""
    from docspilot.eval.dataset import file_sha256, write_jsonl

    item = make_item_for().model_copy(update={"split": "test"})
    write_jsonl(tmp_path / "test.jsonl", [item])
    pin = CorpusPin(
        repo="https://example/repo.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="a" * 40,
    )
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="m4a-1",
        corpus_version="fixture-corpus",
        seed=42,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={"test.jsonl": file_sha256(tmp_path / "test.jsonl")},
    )
    (tmp_path / "header.json").write_text(header.model_dump_json(), encoding="utf-8")

    with pytest.raises(PermissionError, match="--final"):
        load_split(tmp_path, "test")
    with pytest.raises(PermissionError, match="--final"):
        load_jsonl(tmp_path / "test.jsonl")
    with pytest.raises(ValueError, match="manifest"):
        load_split(tmp_path, "test", final=True)
    assert load_split(tmp_path, "test", final=True, allow_unsealed_legacy=True) == [item]
    (tmp_path / "test.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_split(tmp_path, "test", final=True, allow_unsealed_legacy=True)


def test_strict_final_loader_rejects_missing_manifest_but_explicit_legacy_loads(
    tmp_path: Path,
) -> None:
    """Manifestless final data requires an explicit legacy opt-in."""
    item = make_item_for().model_copy(update={"split": "test"})
    from docspilot.eval.dataset import CorpusPin, DatasetHeader, file_sha256, write_jsonl

    write_jsonl(tmp_path / "test.jsonl", [item])
    pin = CorpusPin(
        repo="https://example/repo.git",
        docs_path="docs",
        base_url="https://docs.example",
        version="v1",
        license="MIT",
        commit="a" * 40,
    )
    header = DatasetHeader(
        schema_version="1.0",
        dataset_version="legacy-1",
        corpus_version="fixture-corpus",
        seed=42,
        test_fraction=0.3,
        corpora={"fastapi": pin},
        files={"test.jsonl": file_sha256(tmp_path / "test.jsonl")},
    )
    (tmp_path / "header.json").write_text(header.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        load_split(tmp_path, "test", final=True)
    assert load_split(tmp_path, "test", final=True, allow_unsealed_legacy=True) == [item]


def test_legacy_opt_in_never_bypasses_present_invalid_manifest(tmp_path: Path) -> None:
    """Legacy mode applies only when the manifest is absent."""
    (tmp_path / "manifest.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        load_split(tmp_path, "test", final=True, allow_unsealed_legacy=True)


def test_document_span_matching_works_with_all_three_chunkers() -> None:
    """Evidence matching is document-level and survives fixed, recursive, and heading splits."""
    body = (
        "# Paths\n\n"
        "FastAPI validates path parameter values using declared Python types, then returns "
        "the converted value to the endpoint function. Additional text extends the page.\n\n"
        "## Examples\n\nA second section demonstrates normal usage.\n"
    )
    quote = "FastAPI validates path parameter values using declared Python types"
    item = make_item_for(quote=quote)
    text_chunks = {
        "fixed": fixed_size(body, size=80, overlap=30),
        "recursive": recursive_character(body, size=80, overlap=30),
        "heading": [text for _, text in heading_aware(body, size=80, overlap=30)],
    }
    for strategy, chunks in text_chunks.items():
        retrieval_chunks = [
            Chunk(
                id=f"{strategy}-{index}",
                text=text,
                source="fastapi",
                url="https://docs.example/guide",
                heading_path=(),
                version="v1",
                license="MIT",
                content_hash="fixture",
            )
            for index, text in enumerate(chunks)
        ]
        assert any(item_matches_chunk(item, chunk) for chunk in retrieval_chunks), strategy


def test_unanswerable_candidates_use_heuristic_status_and_id_keyed_records() -> None:
    """Only all-term top-five hits are excluded; status association uses stable IDs."""
    candidates = [
        make_item_for(
            answerable=False,
            category="unanswerable",
            question="covered magicword",
        ),
        make_item_for(
            answerable=False,
            category="unanswerable",
            question="moonphase calendar",
        ),
    ]
    documents = {("fastapi", "https://docs.example/known"): "covered magicword"}
    shuffled_with_duplicate = [candidates[1], candidates[0], candidates[1]]
    kept, dropped, records = filter_unanswerable(
        shuffled_with_duplicate,
        FakeSearcher(),
        documents=documents,
        idf_cutoff=0.0,
    )

    assert dropped == 1
    assert [item.id for item in kept] == [candidates[1].id, candidates[1].id]
    assert records[candidates[0].id]["status"] == "likely_answerable"
    assert records[candidates[1].id]["status"] == "screen_passed"
    assert records[candidates[1].id]["parameters"] == {
        "idf_cutoff": 0.0,
        "stemmer_rule": "ies,ing,ed,es,s,ly",
        "top_k": 5,
        "page_count": 1,
    }
    assert len(records) == 2


def test_triage_boundaries_absence_stemming_and_no_rare_terms() -> None:
    """The IDF boundary is inclusive and statuses are mutually exclusive."""
    item = make_item_for(answerable=False, category="unanswerable", question="policies nebula")
    documents = {
        ("fastapi", "https://docs.example/p1"): "policies common",
        ("pydantic", "https://docs.example/p2"): "common",
    }
    record = triage_unanswerable(
        item,
        documents,
        ["https://docs.example/p1"],
        idf_cutoff=0.0,
    )
    by_term = {term["term"]: term for term in record["rare_terms"]}
    assert by_term["policies"]["idf"] == pytest.approx(math.log(2))
    assert by_term["policies"]["global_exact"] is True
    assert by_term["policies"]["top_five_exact"] is True
    assert by_term["nebula"]["idf_infinite"] is True
    assert by_term["nebula"]["absent"] is True
    assert record["status"] == "manual_review_required"

    suffix_match = triage_unanswerable(
        item.model_copy(update={"question": "policy"}),
        {
            ("fastapi", "https://docs.example/p1"): "policies",
            ("pydantic", "https://docs.example/p2"): "other",
        },
        [],
        idf_cutoff=0.0,
    )
    assert suffix_match["rare_terms"][0]["global_exact"] is False
    assert suffix_match["rare_terms"][0]["global_stem"] is True

    no_rare = triage_unanswerable(
        item.model_copy(update={"question": "common common"}), documents, [], idf_cutoff=4.0
    )
    assert no_rare["rare_terms"] == []
    assert no_rare["status"] == "manual_review_required"

    exact_boundary = triage_unanswerable(
        item.model_copy(update={"question": "policy"}),
        {
            ("fastapi", "https://docs.example/one"): "policy",
            ("pydantic", "https://docs.example/two"): "other",
        },
        [],
        idf_cutoff=math.log(2),
    )
    assert exact_boundary["rare_terms"][0]["idf"] == pytest.approx(math.log(2))
    assert exact_boundary["status"] == "manual_review_required"


def test_global_presence_in_other_source_is_not_absence() -> None:
    """IDF absence is global even though the top-five pages remain source-local."""
    item = make_item_for(
        source="fastapi",
        answerable=False,
        category="unanswerable",
        question="pydanticfeature",
    )
    record = triage_unanswerable(
        item,
        {
            ("fastapi", "https://docs.example/fastapi"): "ordinary library guide",
            ("pydantic", "https://docs.example/pydantic"): "pydanticfeature details",
        },
        [],
        idf_cutoff=0.0,
    )
    term = record["rare_terms"][0]
    assert term["global_exact"] is True
    assert term["absent"] is False
    assert term["top_five_found"] is False
    assert record["status"] == "manual_review_required"


def test_missing_and_unknown_triage_status_handling() -> None:
    """Legacy/missing metadata is unscreened; corrupt future values fail explicitly."""
    assert triage_status(None) == "unscreened"
    assert triage_status({}) == "unscreened"
    with pytest.raises(ValueError, match="Unknown unanswerable triage status"):
        triage_status({"status": "auto_approved"})


def test_unverified_unanswerables_are_forced_to_tuning(tmp_path: Path) -> None:
    """Only an explicit boolean true from review may leave an unanswerable in test."""
    unverified = make_item_for(answerable=False, category="unanswerable").model_copy(
        update={"split": "test"}
    )
    malformed_verified = unverified.model_copy(update={"verified": "true"})
    verified = unverified.model_copy(update={"verified": True})
    answerable = make_item_for().model_copy(update={"split": "test"})
    result = force_unverified_unanswerables_to_tuning(
        [unverified, malformed_verified, verified, answerable]
    )
    assert [item.split for item in result] == ["tuning", "tuning", "test", "test"]

    malformed_path = tmp_path / "unrecognized-verified.jsonl"
    payload = unverified.model_dump() | {"verified": "yes"}
    malformed_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    loaded = load_jsonl(malformed_path)
    assert loaded[0].verified is False


def test_generated_dataset_items_are_never_human_verified() -> None:
    """Candidate construction leaves verification to the explicit review workflow."""
    generated = make_item_for()
    assert generated.verified is False
    assert generated.verified_by is None
    assert generated.verified_at is None


def test_local_bm25_searcher_returns_top_document_for_each_source() -> None:
    """The automatic unanswerable check searches the matching pinned source corpus."""
    searcher = LocalBM25Searcher(
        [
            CorpusPassage(
                source="fastapi",
                url="https://docs.example/fastapi",
                text="FastAPI path parameters are validated based on Python type annotations.",
            ),
            CorpusPassage(
                source="pydantic",
                url="https://docs.example/pydantic",
                text="Pydantic models validate input data and report structured errors.",
            ),
        ]
    )
    score, url = searcher.top_score("pydantic", "How does Pydantic validate input data?")

    assert score != 0
    assert url == "https://docs.example/pydantic"
    assert searcher.top_pages("pydantic", "How does Pydantic validate input data?", limit=5) == [
        "https://docs.example/pydantic"
    ]


def test_stratified_queue_spans_required_dimensions_in_first_60() -> None:
    """Review order brings every required category and marginal into the first page."""
    items = [
        make_item_for(
            source=source,
            category=category,
            answerable=category != "unanswerable",
            url=f"https://docs.example/{source}/{category}/{split}/{index}",
            question=f"How does {source} address {category} review case {split} {index}?",
        ).model_copy(update={"split": split})
        for source in ("fastapi", "pydantic")
        for category in CATEGORIES
        for split in ("tuning", "test")
        for index in range(3)
    ]
    queue = stratified_review_order(items, seed=7)[:60]

    assert {item.category for item in queue} == set(CATEGORIES)
    assert {item.source for item in queue} == {"fastapi", "pydantic"}
    assert {item.answerable for item in queue} == {True, False}
    assert {item.split for item in queue} == {"tuning", "test"}
