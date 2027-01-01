"""Versioned evaluation dataset schemas, filters, splits, and review ordering."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_serializer, model_validator

from docspilot.ingest.models import Chunk

if TYPE_CHECKING:
    from docspilot.eval.corpus import PinnedCorpus
    from docspilot.eval.manifest_v2 import ManifestV2

Category = Literal[
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
    "unanswerable",
]
QuestionTypeV2 = Literal[
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
]
AnswerabilityClass = Literal["A", "B", "C", "D", "E", "F"]
ExpectedBehavior = Literal[
    "direct_grounded_answer",
    "grounded_negative",
    "qualified_answer",
    "partial_with_uncertainty",
    "evidence_based_abstention",
    "clarification",
]
Split = Literal["tuning", "test"]
Stratum = tuple[str, Category, bool]
V2_CATEGORIES: tuple[QuestionTypeV2, ...] = (
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
)
CLASSES_V2: tuple[AnswerabilityClass, ...] = ("A", "B", "C", "D", "E", "F")
SPLITS: tuple[Split, ...] = ("tuning", "test")
CATEGORIES: tuple[Category, ...] = (
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
    "unanswerable",
)
SOURCES = ("fastapi", "pydantic")
SUPPORTED_DATASET_SCHEMA_VERSIONS = frozenset({"1.0", "2.0"})
ANSWERABILITY_POLICY_VERSION = "m4a-answerability-v1"
SUPPORTED_ANSWERABILITY_POLICY_VERSIONS = frozenset({ANSWERABILITY_POLICY_VERSION})
MIN_QUESTION_CHARS = 15
MAX_QUESTION_CHARS = 500
DUPLICATE_COSINE_THRESHOLD = 0.92
TRIAGE_VERSION = "distinctive-terms-v1"
TRIAGE_IDF_CUTOFF = 4.0
TRIAGE_TOP_K = 5
TRIAGE_STEMMER_RULE = "ies,ing,ed,es,s,ly"
TRIAGE_STATUSES = frozenset({"screen_passed", "manual_review_required", "likely_answerable"})
TriageStatus = Literal["screen_passed", "manual_review_required", "likely_answerable", "unscreened"]


class RareTermRecord(TypedDict):
    """Corpus and top-five lexical match facts for one distinctive query token."""

    term: str
    idf: float | None
    idf_infinite: bool
    global_exact: bool
    global_stem: bool
    absent: bool
    top_five_exact: bool
    top_five_stem: bool
    top_five_found: bool


class UnanswerableTriageRecord(TypedDict):
    """Versioned, auditable status attached to one unanswerable item ID."""

    id: str
    status: str
    rare_terms: list[RareTermRecord]
    top_pages: list[str]
    triage_version: str
    parameters: dict[str, float | int | str]


class GoldEvidence(BaseModel):
    """A document-level evidence span used across chunking strategies."""

    model_config = ConfigDict(extra="forbid")

    source: str
    url: str
    heading_path: list[str]
    quote: str = Field(min_length=1)


class GeneratedWith(BaseModel):
    """Provider identity and prompt digest for synthetic data provenance."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    prompt_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    temperature: float | None = None


class DatasetItem(BaseModel):
    """Validated item stored in the versioned JSONL dataset."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    category: Category
    answerable: bool
    source: str
    gold_evidence: list[GoldEvidence]
    reference_answer: str
    split: Split
    verified: StrictBool = False
    verified_by: str | None = None
    verified_at: datetime | None = None
    generated_with: GeneratedWith
    corpus_version: str

    @model_validator(mode="after")
    def validate_answerable_category(self) -> DatasetItem:
        """Keep the unanswerable category aligned with the answerability label."""
        if (self.category == "unanswerable") != (not self.answerable):
            raise ValueError("The unanswerable category must have answerable=false, and vice versa")
        return self


_V2_BEHAVIORS_BY_CLASS: dict[str, frozenset[tuple[str, bool]]] = {
    "A": frozenset({("direct_grounded_answer", True)}),
    "B": frozenset({("grounded_negative", True)}),
    "C": frozenset({("qualified_answer", True), ("partial_with_uncertainty", False)}),
    "D": frozenset({("evidence_based_abstention", False)}),
    "E": frozenset({("clarification", True)}),
}


class DatasetItemV2(BaseModel):
    """Question-type and answerability annotations for schema-v2 records."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    category: QuestionTypeV2 | None
    answerability_class: AnswerabilityClass | None
    expected_behavior: ExpectedBehavior | None
    answerable: bool | None
    legacy_answerable: bool | None = None
    source: str
    gold_evidence: list[GoldEvidence]
    reference_answer: str
    split: Split
    verified: StrictBool = False
    verified_by: str | None = None
    verified_at: datetime | None = None
    generated_with: GeneratedWith
    corpus_version: str

    @model_validator(mode="after")
    def validate_semantic_pair(self) -> DatasetItemV2:
        """Enforce the class/behavior mapping and reserve legacy labels for provisional data."""
        answerability_class = self.answerability_class
        if answerability_class is None:
            if (
                self.expected_behavior is not None
                or self.answerable is not None
                or self.legacy_answerable is None
            ):
                raise ValueError(
                    "Unresolved v2 records require null behavior/answerable and "
                    "a legacy_answerable value"
                )
            if self.verified:
                raise ValueError("Unresolved v2 records cannot inherit verification")
            return self

        if answerability_class == "F":
            if self.expected_behavior is not None or self.answerable is not None or self.verified:
                raise ValueError(
                    "Class F is provisional-only and cannot have behavior or verification"
                )
            return self

        allowed = _V2_BEHAVIORS_BY_CLASS.get(answerability_class)
        if allowed is None or (self.expected_behavior, self.answerable) not in allowed:
            raise ValueError(
                "V2 answerability class, expected behavior, and answerable label contradict"
            )
        if self.legacy_answerable is not None:
            raise ValueError(
                "legacy_answerable is provisional-only and forbidden on resolved v2 records"
            )
        if self.category is None:
            raise ValueError("Resolved v2 records require a question-type category")
        if answerability_class == "E" and self.category != "ambiguous":
            raise ValueError("Class E is final-eligible only with category='ambiguous'")
        return self

    @model_serializer(mode="wrap")
    def omit_empty_legacy_label(self, handler: Any) -> dict[str, Any]:
        """Serialize the provisional-only legacy label only when it carries a value."""
        data = handler(self)
        if self.legacy_answerable is None:
            data.pop("legacy_answerable", None)
        return cast(dict[str, Any], data)


def is_v2_final_eligible(item: DatasetItemV2) -> bool:
    """Return whether the semantic annotation is eligible for v2 final validation."""
    return item.answerability_class in {"A", "B", "C", "D"} or (
        item.answerability_class == "E" and item.category == "ambiguous"
    )


def validate_v2_final_item(item: DatasetItemV2) -> None:
    """Reject unresolved or class-F records from finalized schema-v2 datasets."""
    if not is_v2_final_eligible(item):
        raise ValueError("Schema-v2 item has unresolved or rejected answerability annotations")


class CorpusPin(BaseModel):
    """Immutable source repository revision used to create data."""

    model_config = ConfigDict(extra="forbid")

    repo: str
    docs_path: str
    base_url: str
    version: str
    license: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")


class DatasetHeader(BaseModel):
    """Dataset metadata and hashes for the separated tuning and sealed test files."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    dataset_version: str
    corpus_version: str
    seed: int
    test_fraction: float
    corpora: dict[str, CorpusPin]
    files: dict[str, str]


class DatasetHeaderV2(BaseModel):
    """Schema-v2 dataset header with an explicit answerability policy version."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0"]
    answerability_policy_version: str
    dataset_version: str
    corpus_version: str
    seed: int
    test_fraction: float
    corpora: dict[str, CorpusPin]
    files: dict[str, str]

    @model_validator(mode="after")
    def validate_policy_version(self) -> DatasetHeaderV2:
        """Reject answerability policies unknown to this implementation."""
        if self.answerability_policy_version not in SUPPORTED_ANSWERABILITY_POLICY_VERSIONS:
            raise ValueError(
                f"Unsupported answerability policy version: {self.answerability_policy_version}"
            )
        return self


DatasetRecord = DatasetItem | DatasetItemV2
DatasetHeaderRecord = DatasetHeader | DatasetHeaderV2
SplitRecord = TypeVar("SplitRecord", DatasetItem, DatasetItemV2)


@dataclass(frozen=True)
class StructuralFinalizedV2Split:
    """A split whose complete artifact, lineage, seal, and ledger passed structural checks."""

    manifest: ManifestV2
    split: Split
    items: tuple[DatasetItemV2, ...]


@dataclass(frozen=True)
class FullFinalizedV2Split:
    """A split whose complete artifact also passed pinned-corpus evidence validation."""

    manifest: ManifestV2
    split: Split
    items: tuple[DatasetItemV2, ...]


def load_dataset_header(path: Path) -> DatasetHeaderRecord:
    """Load a dataset header through its declared schema version."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Dataset header is unreadable or malformed: {path}") from error
    if not isinstance(raw, dict):
        raise ValueError("Dataset header must be a JSON object")
    schema_version = raw.get("schema_version")
    if schema_version == "1.0":
        return DatasetHeader.model_validate(raw)
    if schema_version == "2.0":
        return DatasetHeaderV2.model_validate(raw)
    raise ValueError(f"Unsupported dataset schema version: {schema_version!r}")


class QuestionEmbedder(Protocol):
    """Local vector encoder used only to detect near-duplicate questions."""

    def encode(self, texts: list[str]) -> Sequence[Sequence[float]]:
        """Return one vector per input string."""


class CorpusPassage(BaseModel):
    """Document passage used for automatic unanswerable-question screening."""

    source: str
    url: str
    text: str


class DatasetCounts(TypedDict):
    """Generated category, split, source, and verification counts."""

    total: int
    by_category: dict[str, int]
    by_split: dict[str, int]
    by_source: dict[str, int]
    verified: int
    unverified: int
    answerable: int
    unanswerable: int


class DatasetV2Counts(TypedDict):
    """V2 inventory with class-D unanswerables separated from class-C partial answers."""

    schema_version: str
    total: int
    by_category: dict[str, int]
    by_split: dict[str, int]
    by_source: dict[str, int]
    verified: int
    unverified: int
    answerable: int
    unanswerable: int
    unresolved_answerability: int
    answerability_by_class: dict[str, int]
    c_partial_with_uncertainty: int


class CorpusSearcher(Protocol):
    """Local retriever protocol for checking generated unanswerable candidates."""

    def top_score(self, source: str, question: str) -> tuple[float, str | None]:
        """Return the strongest source-local document score and URL, if present."""

    def top_pages(self, source: str, question: str, *, limit: int) -> list[str]:
        """Return distinct source-local pages ordered by their best section score."""


class LocalBM25Searcher:
    """Small source-local BM25 index over pinned documentation sections."""

    def __init__(self, passages: Sequence[CorpusPassage]) -> None:
        """Build per-source indexes from local corpus text without network access."""
        from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

        from docspilot.retrieval.engine import tokenize

        self._tokenize = tokenize
        self._indexes: dict[str, tuple[object, list[CorpusPassage]]] = {}
        for source in SOURCES:
            selected = [passage for passage in passages if passage.source == source]
            tokenized = [tokenize(passage.text) for passage in selected]
            usable = [
                (passage, tokens)
                for passage, tokens in zip(selected, tokenized, strict=True)
                if tokens
            ]
            if usable:
                corpus, tokens = zip(*usable, strict=True)
                self._indexes[source] = (BM25Okapi(list(tokens)), list(corpus))

    def top_score(self, source: str, question: str) -> tuple[float, str | None]:
        """Score a question against source passages and return its best document."""
        index = self._indexes.get(source)
        query_tokens = self._tokenize(question)
        if index is None or not query_tokens:
            return 0.0, None
        bm25, passages = index
        scores = bm25.get_scores(query_tokens)  # type: ignore[attr-defined]
        best = max(range(len(scores)), key=scores.__getitem__)
        return float(scores[best]), passages[best].url

    def top_pages(self, source: str, question: str, *, limit: int) -> list[str]:
        """Rank distinct pages by their highest-scoring section for this source."""
        index = self._indexes.get(source)
        query_tokens = self._tokenize(question)
        if index is None or not query_tokens or limit <= 0:
            return []
        bm25, passages = index
        scores = bm25.get_scores(query_tokens)  # type: ignore[attr-defined]
        page_scores: dict[str, float] = {}
        for passage, score in zip(passages, scores, strict=True):
            page_scores[passage.url] = max(
                page_scores.get(passage.url, float("-inf")), float(score)
            )
        ranked = sorted(page_scores.items(), key=lambda pair: pair[1], reverse=True)
        return [url for url, _ in ranked[:limit]]


class CandidatePayload(BaseModel):
    """Untrusted structured model output before local metadata is attached."""

    model_config = ConfigDict(extra="forbid")

    question: str
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)
    reference_answer: str = ""


class FilterReport(BaseModel):
    """Counts for each automatic filter stage."""

    input_count: int
    dropped: dict[str, int]
    output_count: int


def corpus_version(pins: Mapping[str, CorpusPin]) -> str:
    """Build a stable dataset corpus identifier from all source revision pins."""
    revisions = "-".join(f"{source}-{pin.commit[:12]}" for source, pin in sorted(pins.items()))
    return f"docs-{revisions}"


def make_item(
    payload: CandidatePayload,
    *,
    source: str,
    category: Category,
    answerable: bool,
    generated_with: GeneratedWith,
    corpus_version_value: str,
) -> DatasetItem:
    """Attach deterministic IDs and trusted generation metadata to one candidate."""
    identity = "\n".join(
        [
            source,
            category,
            payload.question.strip(),
            *(e.url + e.quote for e in payload.gold_evidence),
        ]
    )
    identifier = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    return DatasetItem(
        id=identifier,
        question=payload.question.strip(),
        category=category,
        answerable=answerable,
        source=source,
        gold_evidence=payload.gold_evidence if answerable else [],
        reference_answer=payload.reference_answer.strip() if answerable else "",
        split="tuning",
        generated_with=generated_with,
        corpus_version=corpus_version_value,
    )


def convert_v1_item_to_v2_provisional(item: DatasetItem) -> DatasetItemV2:
    """Copy a v1 record into unresolved v2 form without carrying human verification."""
    return DatasetItemV2(
        id=item.id,
        question=item.question,
        category=cast(QuestionTypeV2, item.category) if item.answerable else None,
        answerability_class=None,
        expected_behavior=None,
        answerable=None,
        legacy_answerable=item.answerable,
        source=item.source,
        gold_evidence=[evidence.model_copy(deep=True) for evidence in item.gold_evidence],
        reference_answer=item.reference_answer,
        split="tuning",
        verified=False,
        verified_by=None,
        verified_at=None,
        generated_with=item.generated_with.model_copy(deep=True),
        corpus_version=item.corpus_version,
    )


def question_text_filter(items: Sequence[DatasetItem]) -> tuple[list[DatasetItem], dict[str, int]]:
    """Remove empty, too-short, and too-long questions with a per-rule tally."""
    dropped = {"empty_question": 0, "question_too_short": 0, "question_too_long": 0}
    kept: list[DatasetItem] = []
    for item in items:
        question = item.question.strip()
        if not question:
            dropped["empty_question"] += 1
        elif len(question) < MIN_QUESTION_CHARS:
            dropped["question_too_short"] += 1
        elif len(question) > MAX_QUESTION_CHARS:
            dropped["question_too_long"] += 1
        else:
            kept.append(item)
    return kept, dropped


def evidence_exists(
    item: DatasetItem,
    documents: Mapping[tuple[str, str], str],
    section_paths: Mapping[tuple[str, str], set[tuple[str, ...]]] | None = None,
) -> bool:
    """Require each answerable evidence quote to occur verbatim in its pinned document."""
    if not item.answerable:
        return not item.gold_evidence
    return bool(item.gold_evidence) and all(
        len(re.findall(r"[\w'-]+", evidence.quote)) >= 3
        and evidence.quote in documents.get((evidence.source, evidence.url), "")
        and (
            section_paths is None
            or tuple(evidence.heading_path)
            in section_paths.get((evidence.source, evidence.url), set())
        )
        for evidence in item.gold_evidence
    )


def filter_evidence(
    items: Sequence[DatasetItem],
    documents: Mapping[tuple[str, str], str],
    section_paths: Mapping[tuple[str, str], set[tuple[str, ...]]] | None = None,
) -> tuple[list[DatasetItem], int]:
    """Drop answerable candidates with missing or hallucinated verbatim evidence."""
    kept = [item for item in items if evidence_exists(item, documents, section_paths)]
    return kept, len(items) - len(kept)


def filter_reference_answers(items: Sequence[DatasetItem]) -> tuple[list[DatasetItem], int]:
    """Drop answerable candidates without a reference answer."""
    kept = [item for item in items if not item.answerable or item.reference_answer.strip()]
    return kept, len(items) - len(kept)


def _suffix_stem(token: str) -> str:
    """Apply the documented small suffix rule used by the dataset triage screen."""
    for suffix in ("ies", "ing", "ed", "es", "s", "ly"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def _build_triage_index(
    documents: Mapping[tuple[str, str], str],
) -> tuple[dict[tuple[str, str], set[str]], dict[tuple[str, str], set[str]], Counter[str]]:
    """Build page token, suffix-stem, and document-frequency indexes once per corpus."""
    from docspilot.retrieval.engine import tokenize

    page_tokens = {key: set(tokenize(text)) for key, text in documents.items()}
    page_stems = {
        key: {_suffix_stem(token) for token in tokens} for key, tokens in page_tokens.items()
    }
    document_frequency = Counter(token for tokens in page_tokens.values() for token in tokens)
    return page_tokens, page_stems, document_frequency


def _triage_with_index(
    item: DatasetItem,
    top_pages: Sequence[str],
    *,
    page_tokens: Mapping[tuple[str, str], set[str]],
    page_stems: Mapping[tuple[str, str], set[str]],
    document_frequency: Mapping[str, int],
    page_count: int,
    idf_cutoff: float,
    top_k: int,
) -> UnanswerableTriageRecord:
    """Classify one item using a prebuilt immutable lexical corpus index."""
    from docspilot.retrieval.engine import tokenize

    query_tokens = sorted({token for token in tokenize(item.question) if len(token) >= 3})
    rare = [
        token
        for token in query_tokens
        if token not in document_frequency
        or math.log(page_count / document_frequency[token]) >= idf_cutoff
    ]
    source_top_pages = [
        (item.source, url) for url in top_pages[:top_k] if (item.source, url) in page_tokens
    ]
    term_records: list[RareTermRecord] = []
    for token in rare:
        token_stem = _suffix_stem(token)
        global_exact = any(token in tokens for tokens in page_tokens.values())
        global_stem = any(token_stem in page_stems[key] for key in page_stems)
        top_exact = any(token in page_tokens[key] for key in source_top_pages)
        top_stem = any(token_stem in page_stems[key] for key in source_top_pages)
        absent = not (global_exact or global_stem)
        top_found = top_exact or top_stem
        df = document_frequency.get(token, 0)
        term_records.append(
            {
                "term": token,
                "idf": None if df == 0 else math.log(page_count / df),
                "idf_infinite": df == 0,
                "global_exact": global_exact,
                "global_stem": global_stem,
                "absent": absent,
                "top_five_exact": top_exact,
                "top_five_stem": top_stem,
                "top_five_found": top_found,
            }
        )

    if (
        rare
        and any(term["absent"] for term in term_records)
        and not any(term["top_five_found"] for term in term_records)
    ):
        status: TriageStatus = "screen_passed"
    elif rare and all(term["top_five_found"] for term in term_records):
        status = "likely_answerable"
    else:
        status = "manual_review_required"
    return {
        "id": item.id,
        "status": status,
        "rare_terms": term_records,
        "top_pages": list(top_pages[:top_k]),
        "triage_version": TRIAGE_VERSION,
        "parameters": {
            "idf_cutoff": idf_cutoff,
            "stemmer_rule": TRIAGE_STEMMER_RULE,
            "top_k": top_k,
            "page_count": page_count,
        },
    }


def triage_unanswerable(
    item: DatasetItem,
    documents: Mapping[tuple[str, str], str],
    top_pages: Sequence[str],
    *,
    idf_cutoff: float = TRIAGE_IDF_CUTOFF,
    top_k: int = TRIAGE_TOP_K,
) -> UnanswerableTriageRecord:
    """Classify one unanswerable item using versioned, corpus-local lexical evidence."""
    page_tokens, page_stems, document_frequency = _build_triage_index(documents)
    return _triage_with_index(
        item,
        top_pages,
        page_tokens=page_tokens,
        page_stems=page_stems,
        document_frequency=document_frequency,
        page_count=len(page_tokens),
        idf_cutoff=idf_cutoff,
        top_k=top_k,
    )


def triage_status(record: Mapping[str, object] | None) -> TriageStatus:
    """Read a recorded status, treating missing data as unscreened and rejecting unknowns."""
    if record is None or "status" not in record:
        return "unscreened"
    status = record["status"]
    if not isinstance(status, str) or status not in TRIAGE_STATUSES:
        raise ValueError(f"Unknown unanswerable triage status: {status!r}")
    return status  # type: ignore[return-value]


def force_unverified_unanswerables_to_tuning(
    items: Sequence[DatasetItem],
) -> list[DatasetItem]:
    """Keep items without an explicit human verification boolean out of the test split."""
    return [
        item.model_copy(update={"split": "tuning"})
        if not item.answerable and item.verified is not True and item.split == "test"
        else item
        for item in items
    ]


def filter_unanswerable(
    items: Sequence[DatasetItem],
    searcher: CorpusSearcher,
    *,
    documents: Mapping[tuple[str, str], str],
    idf_cutoff: float = TRIAGE_IDF_CUTOFF,
    top_k: int = TRIAGE_TOP_K,
) -> tuple[list[DatasetItem], int, dict[str, UnanswerableTriageRecord]]:
    """Triage unanswerable candidates and exclude likely-answerable ones pending review."""
    kept: list[DatasetItem] = []
    records: dict[str, UnanswerableTriageRecord] = {}
    dropped = 0
    page_tokens, page_stems, document_frequency = _build_triage_index(documents)
    for item in items:
        if item.answerable:
            kept.append(item)
            continue
        urls = searcher.top_pages(item.source, item.question, limit=top_k)
        record = _triage_with_index(
            item,
            urls,
            page_tokens=page_tokens,
            page_stems=page_stems,
            document_frequency=document_frequency,
            page_count=len(page_tokens),
            idf_cutoff=idf_cutoff,
            top_k=top_k,
        )
        prior = records.get(item.id)
        if prior is not None and prior != record:
            raise ValueError(f"Conflicting unanswerable triage records for item ID {item.id!r}")
        records[item.id] = record
        if triage_status(record) == "likely_answerable":
            dropped += 1
        else:
            kept.append(item)
    return kept, dropped, records


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute cosine similarity for local question embeddings."""
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def deduplicate_questions(
    items: Sequence[DatasetItem],
    embedder: QuestionEmbedder,
    *,
    threshold: float = DUPLICATE_COSINE_THRESHOLD,
) -> tuple[list[DatasetItem], int]:
    """Greedily retain the first item in each local embedding near-duplicate cluster."""
    if not items:
        return [], 0
    vectors = embedder.encode([item.question for item in items])
    if len(vectors) != len(items):
        raise ValueError("Question embedder returned a different number of vectors")
    kept: list[DatasetItem] = []
    kept_vectors: list[Sequence[float]] = []
    dropped = 0
    for item, vector in zip(items, vectors, strict=True):
        if any(_cosine(vector, prior) >= threshold for prior in kept_vectors):
            dropped += 1
        else:
            kept.append(item)
            kept_vectors.append(vector)
    return kept, dropped


def append_jsonl(path: Path, items: Sequence[DatasetItem]) -> None:
    """Append validated records without rewriting previously saved candidate bytes."""
    if not items:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write("".join(item.model_dump_json() + "\n" for item in items))


def filter_candidates(
    items: Sequence[DatasetItem],
    documents: Mapping[tuple[str, str], str],
    searcher: CorpusSearcher,
    embedder: QuestionEmbedder,
    *,
    idf_cutoff: float = TRIAGE_IDF_CUTOFF,
    top_k: int = TRIAGE_TOP_K,
    section_paths: Mapping[tuple[str, str], set[tuple[str, ...]]] | None = None,
) -> tuple[list[DatasetItem], FilterReport, dict[str, UnanswerableTriageRecord]]:
    """Run all automatic filters before anything enters the human-review queue."""
    dropped: dict[str, int] = {}
    current, tallies = question_text_filter(items)
    dropped.update(tallies)
    current, count = filter_reference_answers(current)
    dropped["missing_reference_answer"] = count
    current, count = filter_evidence(current, documents, section_paths)
    dropped["invalid_or_missing_evidence"] = count
    current, count, triage_records = filter_unanswerable(
        current,
        searcher,
        documents=documents,
        idf_cutoff=idf_cutoff,
        top_k=top_k,
    )
    dropped["unanswerable_likely_answerable"] = count
    current, count = deduplicate_questions(current, embedder)
    dropped["near_duplicate_question"] = count
    report = FilterReport(input_count=len(items), dropped=dropped, output_count=len(current))
    return current, report, triage_records


def overlaps_evidence(chunk: Chunk, evidence: GoldEvidence, *, min_word_overlap: int = 2) -> bool:
    """Match a retrieved chunk to a document-level evidence span across chunk strategies."""
    if (chunk.source, chunk.url) != (evidence.source, evidence.url):
        return False
    quote_words = re.findall(r"[\w'-]+", evidence.quote.casefold())
    chunk_words = re.findall(r"[\w'-]+", chunk.text.casefold())
    if not quote_words or not chunk_words:
        return False
    required = min(min_word_overlap, len(quote_words))
    chunk_windows = {
        tuple(chunk_words[index : index + required])
        for index in range(len(chunk_words) - required + 1)
    }
    return any(
        tuple(quote_words[index : index + required]) in chunk_windows
        for index in range(len(quote_words) - required + 1)
    )


def item_matches_chunk(item: DatasetItem, chunk: Chunk) -> bool:
    """Return whether a retrieved chunk overlaps any gold span from its source document."""
    return any(overlaps_evidence(chunk, evidence) for evidence in item.gold_evidence)


def split_by_section(
    items: Sequence[SplitRecord],
    *,
    seed: int,
    test_fraction: float = 0.3,
    test_group_eligible: Callable[[Sequence[SplitRecord]], bool] | None = None,
) -> list[SplitRecord]:
    """Assign whole document groups to splits, optionally restricting test-eligible groups."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    parent: dict[tuple[str, str, tuple[str, ...]], tuple[str, str, tuple[str, ...]]] = {}

    def find(key: tuple[str, str, tuple[str, ...]]) -> tuple[str, str, tuple[str, ...]]:
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def union(
        left: tuple[str, str, tuple[str, ...]], right: tuple[str, str, tuple[str, ...]]
    ) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    item_sections: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {}
    for item in items:
        keys = tuple(
            sorted(
                {
                    (evidence.source, evidence.url, tuple(evidence.heading_path))
                    for evidence in item.gold_evidence
                }
            )
        )
        if not keys:
            label = "unanswerable" if isinstance(item, DatasetItem) else "no-evidence"
            keys = ((item.source, f"{label}:{item.id}", ()),)
        for key in keys:
            find(key)
        for key in keys[1:]:
            union(keys[0], key)
        item_sections[item.id] = keys
    groups: dict[tuple[str, str, tuple[str, ...]], list[SplitRecord]] = defaultdict(list)
    for item in items:
        groups[find(item_sections[item.id][0])].append(item)
    if len(groups) < 2:
        return [item.model_copy(update={"split": "tuning"}) for item in items]

    strata_counts: Counter[tuple[str, str | None]] = Counter(
        (item.source, item.category) for item in items
    )
    targets = {
        stratum: max(1, round(count * test_fraction)) if count > 1 else 0
        for stratum, count in strata_counts.items()
    }
    rng = random.Random(seed)
    group_entries = [
        (key, group)
        for key, group in groups.items()
        if test_group_eligible is None or test_group_eligible(group)
    ]
    if not group_entries:
        return [item.model_copy(update={"split": "tuning"}) for item in items]
    rng.shuffle(group_entries)
    target_total = section_split_target_size(items, test_fraction=test_fraction)
    assigned: set[tuple[str, str, tuple[str, ...]]] = set()
    test_counts: Counter[tuple[str, str | None]] = Counter()
    test_total = 0
    while group_entries and test_total < target_total:
        candidates: list[
            tuple[float, int, tuple[str, str, tuple[str, ...]], list[SplitRecord]]
        ] = []
        for key, group in group_entries:
            group_strata = Counter((item.source, item.category) for item in group)
            gain = sum(
                min(count, max(0, targets[stratum] - test_counts[stratum]))
                / max(targets[stratum], 1)
                for stratum, count in group_strata.items()
            )
            candidates.append((gain, -len(group), key, group))
        gain, _, key, group = max(candidates, key=lambda value: (value[0], value[1]))
        if gain <= 0 and test_total:
            break
        assigned.add(key)
        group_strata = Counter((item.source, item.category) for item in group)
        test_counts.update(group_strata)
        test_total += len(group)
        group_entries = [
            (other_key, other) for other_key, other in group_entries if other_key != key
        ]

    if not assigned:
        assigned.add(group_entries[0][0])
    result: list[SplitRecord] = []
    for key, group in groups.items():
        split: Split = "test" if key in assigned else "tuning"
        result.extend(item.model_copy(update={"split": split}) for item in group)
    return result


def section_split_target_size(items: Sequence[SplitRecord], *, test_fraction: float) -> int:
    """Return the target count used by the deterministic section splitter.

    The target is the larger of the rounded overall target and the sum of rounded
    per-source/category targets. It is a target, not a permitted tolerance.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    if not items:
        return 0
    strata_counts: Counter[tuple[str, str | None]] = Counter(
        (item.source, item.category) for item in items
    )
    stratum_target = sum(
        max(1, round(count * test_fraction)) if count > 1 else 0 for count in strata_counts.values()
    )
    return max(1, round(len(items) * test_fraction), stratum_target)


def stratified_review_order(items: Sequence[DatasetItem], *, seed: int = 42) -> list[DatasetItem]:
    """Order unverified items to cover category, source, answerability, and split early."""
    remaining = [item for item in items if not item.verified]
    rng = random.Random(seed)
    rng.shuffle(remaining)
    dimensions: tuple[tuple[str, ...], ...] = (
        tuple(CATEGORIES),
        SOURCES,
        ("answerable", "unanswerable"),
        ("tuning", "test"),
    )
    unseen = [set(dimension) for dimension in dimensions]
    ordered: list[DatasetItem] = []
    while remaining:
        best_index = max(
            range(len(remaining)),
            key=lambda index: sum(
                value in unseen[dimension_index]
                for dimension_index, value in enumerate(
                    (
                        remaining[index].category,
                        remaining[index].source,
                        "answerable" if remaining[index].answerable else "unanswerable",
                        remaining[index].split,
                    )
                )
            ),
        )
        item = remaining.pop(best_index)
        values = (
            item.category,
            item.source,
            "answerable" if item.answerable else "unanswerable",
            item.split,
        )
        for dimension_index, value in enumerate(values):
            unseen[dimension_index].discard(value)
        ordered.append(item)
    return ordered


def load_jsonl(path: Path, *, final: bool = False) -> list[DatasetItem]:
    """Load validated JSONL, requiring explicit final authorization for test data."""
    if path.name == "test.jsonl" and not final:
        raise PermissionError("The sealed test split requires the explicit --final flag.")
    if not path.exists():
        return []
    return _load_v1_jsonl_bytes(path.read_bytes(), path=path)


def _load_v1_jsonl_bytes(data: bytes, *, path: Path) -> list[DatasetItem]:
    """Parse v1 records from the exact bytes held by the caller."""
    items: list[DatasetItem] = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line:
            continue
        raw = json.loads(line)
        if isinstance(raw, dict):
            if "answerability_class" in raw or "expected_behavior" in raw:
                raise ValueError(
                    "record schema version mismatch: v2 record found in v1 JSONL; "
                    f"use the dataset header version dispatcher ({path}:{line_number})"
                )
            # Only JSON boolean true from a human-reviewed file is recognized as verified.
            raw["verified"] = raw.get("verified") is True
        items.append(DatasetItem.model_validate(raw))
    return items


def load_versioned_jsonl(
    path: Path, *, schema_version: str, final: bool = False
) -> list[DatasetRecord]:
    """Load records with an explicit header-selected schema and record-shape check."""
    if schema_version not in SUPPORTED_DATASET_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported dataset schema version: {schema_version!r}")
    if schema_version == "1.0":
        return cast(list[DatasetRecord], load_jsonl(path, final=final))
    if path.name == "test.jsonl" and not final:
        raise PermissionError("The sealed test split requires the explicit --final flag.")
    if not path.exists():
        return []
    return _load_versioned_jsonl_bytes(path.read_bytes(), path=path)


def _load_versioned_jsonl_bytes(data: bytes, *, path: Path) -> list[DatasetRecord]:
    """Parse records from bytes already checked against a versioned header hash."""
    items: list[DatasetRecord] = []
    required_v2_fields = {"answerability_class", "expected_behavior", "answerable"}
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line:
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict) or not required_v2_fields.issubset(raw):
            raise ValueError(
                "record schema version mismatch: schema 2.0 requires v2 fields "
                f"in {path}:{line_number}"
            )
        items.append(DatasetItemV2.model_validate(raw))
    return items


def _contains_v2_artifacts(dataset_dir: Path) -> bool:
    """Detect schema-v2 markers before a v1 or legacy loader reads records."""

    def no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate metadata key: {key}")
            result[key] = value
        return result

    for name in ("ledger", "conversion_provenance.json"):
        marker = dataset_dir / name
        try:
            if marker.exists() or marker.is_symlink():
                return True
        except OSError:
            return True
    for name in ("header.json", "manifest.json"):
        marker = dataset_dir / name
        try:
            if marker.is_symlink():
                return True
            if not marker.is_file():
                continue
            raw: object = json.loads(marker.read_bytes(), object_pairs_hook=no_duplicate_keys)
        except (OSError, ValueError):
            return True
        if isinstance(raw, dict) and (
            raw.get("schema_version") == "2.0"
            or raw.get("manifest_version") == "2.0"
            or "answerability_policy_version" in raw
            or "ledger_event_count" in raw
        ):
            return True
    return False


def _load_finalized_v2_items(
    dataset_dir: Path,
    split: Split,
    *,
    corpus: PinnedCorpus | None,
    full_validation: bool,
) -> tuple[ManifestV2, tuple[DatasetItemV2, ...]]:
    """Validate the complete artifact, then parse the requested split from verified bytes."""
    from docspilot.eval.manifest_v2 import verify_finalized_v2_artifact

    verified = verify_finalized_v2_artifact(
        dataset_dir, corpus=corpus, require_full_evidence=full_validation
    )
    items = verified.tuning_items if split == "tuning" else verified.test_items
    return verified.manifest, items


def load_finalized_v2_structural(dataset_dir: Path, split: Split) -> StructuralFinalizedV2Split:
    """Load one finalized v2 split after self-contained structural and ledger validation."""
    manifest, items = _load_finalized_v2_items(
        dataset_dir, split, corpus=None, full_validation=False
    )
    return StructuralFinalizedV2Split(manifest, split, items)


def load_finalized_v2_full(
    dataset_dir: Path, split: Split, *, corpus: PinnedCorpus
) -> FullFinalizedV2Split:
    """Load one finalized v2 split after full validation against a local pinned corpus."""
    manifest, items = _load_finalized_v2_items(
        dataset_dir, split, corpus=corpus, full_validation=True
    )
    return FullFinalizedV2Split(manifest, split, items)


def load_versioned_split(
    dataset_dir: Path,
    split: Split,
    *,
    final: bool = False,
    validation_level: Literal["structural", "full"] | None = None,
    corpus: PinnedCorpus | None = None,
) -> list[DatasetRecord] | StructuralFinalizedV2Split | FullFinalizedV2Split:
    """Dispatch provisional v1/v2 or explicitly validated finalized v2 split reads."""
    header = load_dataset_header(dataset_dir / "header.json")
    if header.schema_version == "1.0":
        if _contains_v2_artifacts(dataset_dir):
            raise ValueError(
                "manifest/header metadata or schema-v2 artifacts prevent schema-v1 loading"
            )
        if validation_level is not None or corpus is not None:
            raise ValueError("Validation levels and corpus are only valid for finalized schema-v2")
        return cast(list[DatasetRecord], load_split(dataset_dir, split, final=final))
    if final:
        if validation_level == "structural":
            if corpus is not None:
                raise ValueError("Structural validation does not accept a corpus")
            return load_finalized_v2_structural(dataset_dir, split)
        if validation_level == "full":
            if corpus is None:
                raise ValueError("Full evidence validation requires the locally pinned corpus")
            return load_finalized_v2_full(dataset_dir, split, corpus=corpus)
        raise ValueError(
            "Finalized schema-v2 loading requires validation_level='structural' or 'full'"
        )
    if validation_level is not None or corpus is not None:
        raise ValueError("Validation levels and corpus are only valid for finalized schema-v2")
    if (dataset_dir / "manifest.json").exists():
        raise ValueError("Manifest-bearing schema-v2 data requires explicit finalized loading")
    if split == "test":
        raise PermissionError("The sealed test split requires the explicit --final flag.")
    filename = f"{split}.jsonl"
    path = dataset_dir / filename
    expected = header.files.get(filename)
    if expected is None or not path.is_file():
        raise ValueError(f"Dataset hash mismatch for {filename}; restore the file.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Dataset hash mismatch for {filename}; restore the file.")
    return _load_versioned_jsonl_bytes(data, path=path)


def load_split(
    dataset_dir: Path,
    split: Split,
    *,
    final: bool = False,
    allow_unsealed_legacy: bool = False,
) -> list[DatasetItem]:
    """Load a split; final data requires a valid seal unless legacy mode is explicit."""
    if _contains_v2_artifacts(dataset_dir):
        raise ValueError(
            "manifest/header metadata or schema-v2 artifacts prevent schema-v1 loading"
        )
    if split == "test" and not final:
        raise PermissionError("The sealed test split requires the explicit --final flag.")
    manifest_path = dataset_dir / "manifest.json"
    try:
        sealed = verify_finalized_manifest(dataset_dir)
    except ValueError as error:
        raise ValueError(f"Final dataset manifest verification failed: {error}") from error
    if final and not sealed and (not allow_unsealed_legacy or manifest_path.exists()):
        raise ValueError(
            "Strict final loading requires a valid finalized manifest and seal; "
            "allow_unsealed_legacy=True is permitted only when manifest.json is missing."
        )
    header_path = dataset_dir / "header.json"
    if not header_path.exists():
        raise FileNotFoundError(f"Dataset header is missing: {header_path}")
    header = load_dataset_header(header_path)
    if header.schema_version != "1.0":
        raise ValueError("Schema-v2 provisional data must use load_versioned_split")
    filename = f"{split}.jsonl"
    path = dataset_dir / filename
    expected = header.files.get(filename)
    if expected is None or not path.is_file():
        raise ValueError(f"Dataset hash mismatch for {filename}; restore the sealed file.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Dataset hash mismatch for {filename}; restore the sealed file.")
    return _load_v1_jsonl_bytes(data, path=path)


def has_finalization_markers(dataset_dir: Path) -> bool:
    """Return whether a destination contains final-shaped artifacts that must be preserved."""
    marker_names = ("manifest.json", "header.json", "test.jsonl")
    try:
        return any((dataset_dir / name).exists() for name in marker_names)
    except OSError:
        return True


def canonical_json_bytes(value: object) -> bytes:
    """Serialize JSON deterministically for fingerprints and seals."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def calculate_seal_hash(manifest: Mapping[str, object]) -> str:
    """Hash finalized manifest metadata while excluding its self-referential seal field."""
    payload = {key: value for key, value in manifest.items() if key != "seal_hash"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def verify_finalized_manifest(dataset_dir: Path) -> bool:
    """Validate a finalized manifest and report whether the dataset is sealed."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Final dataset manifest is unreadable or malformed") from error
    if not isinstance(manifest_value, dict):
        raise ValueError("Final dataset manifest must be a JSON object")
    is_final = (
        manifest_value.get("manifest_type") == "finalized"
        or manifest_value.get("sealed") is True
        or manifest_value.get("finalized") is True
        or manifest_value.get("status") in ("sealed", "final")
    )
    if not is_final:
        if any(
            key in manifest_value
            for key in (
                "seal_hash",
                "manifest_type",
                "status",
                "source_fingerprint",
                "source_files",
                "source_review_decision_fingerprint",
                "verification_counts",
                "exclusions",
                "split",
            )
        ):
            raise ValueError("Dataset manifest has unrecognized finalization metadata")
        return False
    required = {
        "manifest_version",
        "manifest_type",
        "status",
        "sealed",
        "finalized",
        "dataset_version",
        "source_fingerprint",
        "source_files",
        "source_review_decision_fingerprint",
        "source_review_decision_count",
        "review",
        "counts",
        "verification_counts",
        "exclusions",
        "split",
        "files",
        "seal_hash",
    }
    if (
        not required.issubset(manifest_value)
        or manifest_value.get("manifest_version") != "1.0"
        or manifest_value.get("manifest_type") != "finalized"
        or manifest_value.get("status") != "sealed"
        or manifest_value.get("sealed") is not True
        or manifest_value.get("finalized") is not True
        or not isinstance(manifest_value.get("files"), dict)
        or not isinstance(manifest_value.get("seal_hash"), str)
    ):
        raise ValueError("Final dataset manifest metadata is incomplete or unrecognized")
    if calculate_seal_hash(manifest_value) != manifest_value["seal_hash"]:
        raise ValueError("Final dataset manifest seal hash mismatch")
    source_files = manifest_value.get("source_files")
    if (
        not isinstance(source_files, dict)
        or any(
            not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64
            for name, digest in source_files.items()
        )
        or hashlib.sha256(canonical_json_bytes(source_files)).hexdigest()
        != manifest_value.get("source_fingerprint")
        or source_files.get("review_decisions.jsonl")
        != manifest_value.get("source_review_decision_fingerprint")
    ):
        raise ValueError("Final dataset source fingerprint metadata is invalid")
    file_hashes = manifest_value["files"]
    assert isinstance(file_hashes, dict)
    expected_names = set(file_hashes)
    if not {"tuning.jsonl", "test.jsonl", "header.json", "counts.json"}.issubset(expected_names):
        raise ValueError("Final dataset manifest is missing required file hashes")
    actual_names = {path.name for path in dataset_dir.iterdir()}
    if actual_names != expected_names | {"manifest.json"} or any(
        not (dataset_dir / name).is_file() for name in actual_names
    ):
        raise ValueError("Final dataset directory contents do not match its manifest")
    for name, expected_hash in file_hashes.items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name in {"", ".", "..", "manifest.json"}
            or not isinstance(expected_hash, str)
            or len(expected_hash) != 64
        ):
            raise ValueError("Final dataset manifest contains an invalid file entry")
        path = dataset_dir / name
        try:
            actual_hash = file_sha256(path)
        except OSError as error:
            raise ValueError(f"Final dataset file is missing: {name}") from error
        if actual_hash != expected_hash:
            raise ValueError(f"Final dataset file hash mismatch: {name}")
    try:
        header = DatasetHeader.model_validate_json((dataset_dir / "header.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError("Final dataset header is invalid") from error
    if header.schema_version != "1.0":
        raise ValueError(f"Unsupported dataset schema version: {header.schema_version}")
    if header.dataset_version != manifest_value.get("dataset_version"):
        raise ValueError("Final dataset version does not match its manifest")
    for filename in ("tuning.jsonl", "test.jsonl"):
        if header.files.get(filename) != file_hashes.get(filename):
            raise ValueError(f"Final dataset header hash mismatch: {filename}")
    tuning = load_jsonl(dataset_dir / "tuning.jsonl")
    test = load_jsonl(dataset_dir / "test.jsonl", final=True)
    all_items = [*tuning, *test]
    if not tuning or not test:
        raise ValueError("Final dataset must have nonempty tuning and test splits")
    if any(item.split != "tuning" for item in tuning) or any(item.split != "test" for item in test):
        raise ValueError("Final dataset item split labels do not match their files")
    if any(not item.verified for item in test):
        raise ValueError("Final dataset test split contains an unverified item")
    ids = [item.id for item in all_items]
    if len(ids) != len(set(ids)):
        raise ValueError("Final dataset contains duplicate item IDs")
    _validate_section_isolation(tuning, test)
    if manifest_value.get("counts") != count_items(all_items):
        raise ValueError("Final dataset counts do not match its item files")
    try:
        counts_file = json.loads((dataset_dir / "counts.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("Final dataset counts file is invalid") from error
    if counts_file != manifest_value["counts"]:
        raise ValueError("Final dataset counts file does not match its manifest")
    review_metadata = manifest_value.get("review")
    decision_path = dataset_dir / "review_decisions.jsonl"
    decision_bytes = decision_path.read_bytes() if decision_path.is_file() else b""
    decision_lines = [line for line in decision_bytes.splitlines() if line.strip()]
    if (
        not isinstance(review_metadata, dict)
        or review_metadata.get("decision_fingerprint") != hashlib.sha256(decision_bytes).hexdigest()
        or review_metadata.get("decision_count") != len(decision_lines)
    ):
        raise ValueError("Final dataset review metadata does not match its decision log")
    verification = manifest_value.get("verification_counts")
    expected_verification = {
        "verified": sum(item.verified for item in all_items),
        "unverified": sum(not item.verified for item in all_items),
        "verified_answerable": sum(item.verified and item.answerable for item in all_items),
        "verified_unanswerable": sum(item.verified and not item.answerable for item in all_items),
    }
    if verification != expected_verification:
        raise ValueError("Final dataset verification counts do not match its item files")
    split_metadata = manifest_value.get("split")
    if (
        not isinstance(split_metadata, dict)
        or split_metadata.get("seed") != header.seed
        or split_metadata.get("tuning_count") != len(tuning)
        or split_metadata.get("test_count") != len(test)
        or split_metadata.get("actual_test_fraction") != len(test) / len(all_items)
    ):
        raise ValueError("Final dataset split metadata does not match its item files")
    return True


def _validate_section_isolation(tuning: Sequence[DatasetItem], test: Sequence[DatasetItem]) -> None:
    """Reject shared evidence section groups across finalized splits."""
    section_splits: dict[tuple[str, str, tuple[str, ...]], set[str]] = defaultdict(set)
    for split_name, items in (("tuning", tuning), ("test", test)):
        for item in items:
            sections = {
                (evidence.source, evidence.url, tuple(evidence.heading_path))
                for evidence in item.gold_evidence
            }
            if not sections:
                sections = {(item.source, f"unanswerable:{item.id}", ())}
            for section in sections:
                section_splits[section].add(split_name)
    if any(len(splits) > 1 for splits in section_splits.values()):
        raise ValueError("Final dataset has source-document section leakage across splits")


def file_sha256(path: Path) -> str:
    """Hash a generated dataset file for its header manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, items: Sequence[DatasetItem]) -> None:
    """Atomically write validated JSONL records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8")
    temporary.replace(path)


def count_items(items: Sequence[DatasetRecord]) -> DatasetCounts | DatasetV2Counts:
    """Count records using the category and answerability semantics of their schema."""
    if any(isinstance(item, DatasetItemV2) for item in items):
        if not all(isinstance(item, DatasetItemV2) for item in items):
            raise ValueError("Dataset statistics cannot mix schema-v1 and schema-v2 records")
        return count_v2_items([item for item in items if isinstance(item, DatasetItemV2)])
    v1_items = [item for item in items if isinstance(item, DatasetItem)]
    category_counts = Counter(item.category for item in v1_items)
    split_counts = Counter(item.split for item in v1_items)
    source_counts = Counter(item.source for item in v1_items)
    return {
        "total": len(v1_items),
        "by_category": {category: category_counts[category] for category in CATEGORIES},
        "by_split": {split: split_counts[split] for split in SPLITS},
        "by_source": {source: source_counts[source] for source in SOURCES},
        "verified": sum(item.verified for item in v1_items),
        "unverified": sum(not item.verified for item in v1_items),
        "answerable": sum(item.answerable for item in v1_items),
        "unanswerable": sum(not item.answerable for item in v1_items),
    }


def count_v2_items(items: Sequence[DatasetItemV2]) -> DatasetV2Counts:
    """Count v2 categories and count only class D as SPEC-unanswerable."""
    by_category: dict[str, int] = {category: 0 for category in V2_CATEGORIES}
    by_category["unresolved"] = 0
    for item in items:
        by_category[item.category if item.category is not None else "unresolved"] += 1
    class_counts: dict[str, int] = {answerability_class: 0 for answerability_class in CLASSES_V2}
    class_counts["unresolved"] = 0
    for item in items:
        class_counts[item.answerability_class or "unresolved"] += 1
    return {
        "schema_version": "2.0",
        "total": len(items),
        "by_category": by_category,
        "by_split": {split: sum(item.split == split for item in items) for split in SPLITS},
        "by_source": {source: sum(item.source == source for item in items) for source in SOURCES},
        "verified": sum(item.verified for item in items),
        "unverified": sum(not item.verified for item in items),
        "answerable": sum(item.answerable is True for item in items),
        "unanswerable": sum(item.answerability_class == "D" for item in items),
        "unresolved_answerability": sum(item.answerable is None for item in items),
        "answerability_by_class": class_counts,
        "c_partial_with_uncertainty": sum(
            item.answerability_class == "C" and item.expected_behavior == "partial_with_uncertainty"
            for item in items
        ),
    }


def write_counts(
    dataset_dir: Path, items: Sequence[DatasetRecord]
) -> DatasetCounts | DatasetV2Counts:
    """Write a generated counts report based only on dataset files."""
    counts = count_items(items)
    (dataset_dir / "counts.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return counts


def evidence_context(text: str, quote: str, *, window: int = 240) -> str:
    """Return surrounding source-document context for a quoted evidence span."""
    start = text.find(quote)
    if start < 0:
        return ""
    return text[max(0, start - window) : min(len(text), start + len(quote) + window)]
