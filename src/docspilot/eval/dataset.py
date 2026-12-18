"""Versioned evaluation dataset schemas, filters, splits, and review ordering."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from docspilot.ingest.models import Chunk

Category = Literal[
    "factual_lookup",
    "how_to_multi_step",
    "multi_chunk_synthesis",
    "code_example_request",
    "ambiguous",
    "version_specific",
    "unanswerable",
]
Split = Literal["tuning", "test"]
Stratum = tuple[str, Category, bool]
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
    items: Sequence[DatasetItem],
    *,
    seed: int,
    test_fraction: float = 0.3,
    test_group_eligible: Callable[[Sequence[DatasetItem]], bool] | None = None,
) -> list[DatasetItem]:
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
            keys = ((item.source, f"unanswerable:{item.id}", ()),)
        for key in keys:
            find(key)
        for key in keys[1:]:
            union(keys[0], key)
        item_sections[item.id] = keys
    groups: dict[tuple[str, str, tuple[str, ...]], list[DatasetItem]] = defaultdict(list)
    for item in items:
        groups[find(item_sections[item.id][0])].append(item)
    if len(groups) < 2:
        return [item.model_copy(update={"split": "tuning"}) for item in items]

    strata_counts: Counter[tuple[str, Category]] = Counter(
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
    target_total = max(1, round(len(items) * test_fraction), sum(targets.values()))
    assigned: set[tuple[str, str, tuple[str, ...]]] = set()
    test_counts: Counter[tuple[str, Category]] = Counter()
    test_total = 0
    while group_entries and test_total < target_total:
        candidates: list[
            tuple[float, int, tuple[str, str, tuple[str, ...]], list[DatasetItem]]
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
    result: list[DatasetItem] = []
    for key, group in groups.items():
        split: Split = "test" if key in assigned else "tuning"
        result.extend(item.model_copy(update={"split": split}) for item in group)
    return result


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
    items: list[DatasetItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        raw = json.loads(line)
        if isinstance(raw, dict):
            # Only JSON boolean true from a human-reviewed file is recognized as verified.
            raw["verified"] = raw.get("verified") is True
        items.append(DatasetItem.model_validate(raw))
    return items


def load_split(dataset_dir: Path, split: Split, *, final: bool = False) -> list[DatasetItem]:
    """Load one split, keeping the test split sealed unless explicitly authorized."""
    if split == "test" and not final:
        raise PermissionError("The sealed test split requires the explicit --final flag.")
    verify_finalized_manifest(dataset_dir)
    header_path = dataset_dir / "header.json"
    if not header_path.exists():
        raise FileNotFoundError(f"Dataset header is missing: {header_path}")
    header = DatasetHeader.model_validate_json(header_path.read_text(encoding="utf-8"))
    filename = f"{split}.jsonl"
    path = dataset_dir / filename
    expected = header.files.get(filename)
    if expected is None or file_sha256(path) != expected:
        raise ValueError(f"Dataset hash mismatch for {filename}; restore the sealed file.")
    return load_jsonl(path, final=final)


def canonical_json_bytes(value: object) -> bytes:
    """Serialize JSON deterministically for fingerprints and seals."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def calculate_seal_hash(manifest: Mapping[str, object]) -> str:
    """Hash finalized manifest metadata while excluding its self-referential seal field."""
    payload = {key: value for key, value in manifest.items() if key != "seal_hash"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def verify_finalized_manifest(dataset_dir: Path) -> None:
    """Validate file hashes and the seal when this directory has a finalized manifest."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        return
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
    )
    if not is_final:
        return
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


def refresh_finalized_manifest(dataset_dir: Path) -> None:
    """Refresh hashes, counts, review history, and seal after a final review action."""
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest_value, dict) or manifest_value.get("manifest_type") != "finalized":
        return
    tuning = load_jsonl(dataset_dir / "tuning.jsonl")
    test = load_jsonl(dataset_dir / "test.jsonl", final=True)
    all_items = [*tuning, *test]
    counts = count_items(all_items)
    file_names = manifest_value.get("files")
    if not isinstance(file_names, dict):
        raise ValueError("Final dataset manifest files field is invalid")
    manifest_value["files"] = {name: file_sha256(dataset_dir / name) for name in sorted(file_names)}
    manifest_value["counts"] = counts
    manifest_value["verification_counts"] = {
        "verified": counts["verified"],
        "unverified": counts["unverified"],
        "verified_answerable": sum(item.verified and item.answerable for item in all_items),
        "verified_unanswerable": sum(item.verified and not item.answerable for item in all_items),
    }
    split = manifest_value.get("split")
    if not isinstance(split, dict):
        raise ValueError("Final dataset manifest split field is invalid")
    split.update(
        {
            "tuning_count": len(tuning),
            "test_count": len(test),
            "actual_test_fraction": len(test) / len(all_items) if all_items else 0.0,
        }
    )
    decision_path = dataset_dir / "review_decisions.jsonl"
    decision_bytes = decision_path.read_bytes() if decision_path.is_file() else b""
    decisions = [
        json.loads(line) for line in decision_bytes.decode("utf-8").splitlines() if line.strip()
    ]
    manifest_value["review"] = {
        "decision_fingerprint": hashlib.sha256(decision_bytes).hexdigest(),
        "decision_count": len(decisions),
        "reviewers": sorted({str(record["reviewer"]) for record in decisions}),
    }
    manifest_value.pop("seal_hash", None)
    manifest_value["seal_hash"] = calculate_seal_hash(manifest_value)
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(
        json.dumps(manifest_value, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
    verify_finalized_manifest(dataset_dir)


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


def count_items(items: Sequence[DatasetItem]) -> DatasetCounts:
    """Generate category, split, source, and verification counts from loaded items."""
    category_counts = Counter(item.category for item in items)
    split_counts = Counter(item.split for item in items)
    source_counts = Counter(item.source for item in items)
    return {
        "total": len(items),
        "by_category": {category: category_counts[category] for category in CATEGORIES},
        "by_split": {split: split_counts[split] for split in SPLITS},
        "by_source": {source: source_counts[source] for source in SOURCES},
        "verified": sum(item.verified for item in items),
        "unverified": sum(not item.verified for item in items),
        "answerable": sum(item.answerable for item in items),
        "unanswerable": sum(not item.answerable for item in items),
    }


def write_counts(dataset_dir: Path, items: Sequence[DatasetItem]) -> DatasetCounts:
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
