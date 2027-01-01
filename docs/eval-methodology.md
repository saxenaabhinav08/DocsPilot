# Evaluation methodology (draft)

## Dataset construction

The candidate set is synthetically generated from FastAPI and Pydantic documentation using the
configured Gemini model through DocsPilot's shared provider adapter. No provider calls are made
by the implementation or its tests. Run `docspilot eval-generate` to view the estimated provider
call count and minimum rate-limit duration; generation requires explicit `--confirm`. Responses
are cached by the shared SQLite cache and completed source/category batches are written to
`evals/datasets/raw_candidates.jsonl` so interrupted runs can resume.
Generation prompts include a sorted snapshot of recent questions from the same source/category,
bounded by configurable question-count and estimated-token limits. Dataset requests omit temperature
so the selected provider uses its default; each item's `generated_with.temperature` is `null` to
record that choice. Candidate JSONL progress is append-only. A local embedding duplicate filter runs
per batch and stops generation when the configured duplicate rate is exceeded.

The future judge belongs to the separate M4b work and must use a different model from the Gemini
dataset generator. This dataset-only milestone configures no judge.

The category strata are factual lookup, how-to/multi-step, multi-chunk synthesis, code-example
request, ambiguous, version-specific, and unanswerable. Questions are asked in natural developer
language and must not copy distinctive wording from the source. Candidate generation reserves a
larger unanswerable pool so at least 40 such items can survive automatic screening; the target is
at least 350 raw candidates and at least 200 filtered items.

Each item is Pydantic-validated JSONL. Evidence is document-level and records source, URL,
heading path, and a verbatim contiguous quote (at least three words). Quotes are checked against
the entire pinned source page.
Unanswerable candidates receive a versioned lexical triage record. Rare query terms use page-level
IDF `ln(N_pages / df)` with an inclusive cutoff of 4.0, computed from the pinned corpus. Terms
match exactly or through the explicit `ies`, `ing`, `ed`, `es`, `s`, `ly` suffix rule. Top-five
matches are distinct pages ranked by their best source-local BM25 section score. The statuses
`screen_passed`, `manual_review_required`, and `likely_answerable` are heuristic labels only;
none establishes whether a question is answerable. Only likely-answerable items leave the
unanswerable candidate pool, and their ID-keyed triage details remain in the additive
`unanswerable_triage.jsonl` file. Other unanswerable items still require human review. Unreviewed
unanswerables are assigned to tuning, never held-out test. Questions are filtered for
blank/short/long text, missing answerable reference answers, verbatim evidence failures, triage,
and local embedding near-duplicates (cosine threshold 0.92). Filter drop counts are written to
`filter_report.json`.

`uv run docspilot eval-prepare` builds a local-only provisional review directory under
`evals/datasets/prepared/` from the existing raw candidates. It verifies the pinned corpus,
reuses the same filters and local deduplication as finalization, and keeps every prepared item in
the tuning split with `verified: false`. The manifest reports whether the unchanged finalization
minimums would be met; it does not apply those minimums or assign a held-out split. The command
never overwrites an existing prepared directory. Use `--rebuild-to` with a new directory to
create another review copy while preserving existing review decisions. Review a prepared copy with
`eval-review --tuning-only --dataset-dir <prepared-dir>` (the prepared path is required; it does
not default to the official dataset root).

After reviewing a prepared directory, this command makes a read-only promotion plan:

```powershell
uv run docspilot eval-promote --source-dir evals/datasets/prepared/<prepared-version> --output-dir evals/datasets/<dataset-version> --dataset-version <dataset-version> --seed 42
```

The plan reports counts before and after exclusions, threshold failures, and the section-safe
realized split. It always excludes candidate `9c3c8721ccc37b35b4dc` because its saved reference
answer contains claims unsupported by its evidence; use repeatable `--exclude-id <item-id>` for
additional exclusions. The command publishes nothing unless `--apply` is supplied. Publication
requires at least 200 eligible items, 60 total human-verified items, and 40 human-verified
unanswerable items. Every item in test must be verified, and connected evidence sections stay
together. If those constraints leave no test items, promotion is refused. Output is written to a
new directory; the source review copy is retained. The final manifest seals output file hashes and
records source and decision provenance. Its seal uses SHA-256 over canonical manifest JSON with
the `seal_hash` field omitted.

## Answerability schema v2 (provisional only)

Schema v1 remains the default for generation, prepare, and review. Schema v2 separates the
question type category from the answerability class, expected behavior, and derived `answerable`
label. Its supported policy is recorded in the v2 header as `answerability_policy_version`.
Class E with category `ambiguous` and behavior `clarification` is eligible and derives
`answerable=true`; E with another category is invalid. Class F has no behavior and is never
final-eligible. Converted v1 records remain unresolved, retain their prior boolean only as the
provisional `legacy_answerable` field, reset verification/reviewer data, and remain in tuning.
The original v1 record is the provenance reference for any future v2 annotation.

For v2 inventory, only class D (`evidence_based_abstention`) counts toward the SPEC's 40+
unanswerable questions; class-C `partial_with_uncertainty` is reported separately. Current
v1 promotion still counts every `answerable=false` record. Schema-v2 planning counts class D
separately and resolves effective verification through ledger replay. V2 publication and final
loading remain disabled until manifest-v2 and strict finalized loading are implemented. The v1
manifest schema and canonical seal remain unchanged.

Schema-v2 promotion planning uses current validated ledger replay for effective verification and
reports the ledger identity, policy version, section-safe split, Class D counts, and exposure from
the previously exposed test cohort. Its 30% target follows the existing promotion splitter; no
permitted tolerance or minimum test size is specified, so the planner reports the deviation without
inventing a pass threshold. A planned v2 split is labeled `exposed_validation`, not a blind holdout.
V2 publication remains disabled until manifest-v2 and strict finalized loading are ready.

### Phase 2B Stage 1 annotation ledger

Schema-v2 annotation history is represented by a standalone, versioned hash-chained ledger. A
verification event binds to both the semantic revision fingerprint and the current revision event;
historical v1 decisions, AI recommendations, and mechanical validation do not establish effective
v2 verification. Hashes detect corruption and inconsistent history, not reviewer identity or
authorship. An internally valid ledger prefix cannot prove that its final events were not deleted;
the later v2 finalized manifest must bind the complete ledger, event count, and terminal event
hash. Stage 1 does not wire the library into review or promotion and does not alter any dataset.

## Corpus and splits

`evals/datasets/corpus-pins.yaml` records each source repository's full commit SHA, upstream
version label, docs path, URL base, and license. Dataset generation checks out these exact SHAs
under `.data/eval-corpora/`; it does not update the normal ingestion checkout. The generated
header records the combined `corpus_version` and SHA-256 hashes for tuning and test JSONL.

Items sharing a source-document section are kept in the same split. Multi-section evidence joins
those groups to prevent leakage. A fixed seed targets an approximately 70/30 tuning/test split,
stratified by source and category. The test file is sealed: loaders require the explicit `--final`
flag. Tuning code must use the default loader path and cannot read test data accidentally.

## Human verification

Synthetic examples are not human-verified. Only a person using `docspilot eval-review` can accept
or edit an item and set `verified: true`, `verified_by`, and `verified_at`. Reject removes an
item; skip postpones it; every decision is resumable and recorded. Review order stratifies across
categories, sources, answerability, and split. At least 60 items must be human-reviewed before
the verified subset is usable for later judge calibration. Verification means a person reviewed
the item and evidence; it does not claim independent semantic evaluation of retrieval results.

`eval-review --tuning-only` reviews only `tuning.jsonl` in an explicit `--dataset-dir` (a
provisional prepared copy). It never opens, reads, hashes, or writes `test.jsonl`; header and
manifest test-split hashes stay as stored. Decisions are appended atomically to
`review_decisions.jsonl` and survive reruns: verified and edited items stay in tuning, rejected
items stay out, and raw candidates are not re-injected. Directories whose manifest is marked
sealed/final are refused in this mode. `eval-review --final` is unchanged: it reviews both splits,
including sealed test data, and still requires the explicit `--final` flag.

## Biases and current inventory

Questions originate from an LLM reading the same docs used as evidence, so phrasing, emphasis,
and question difficulty may reflect generator bias. The local BM25 unanswerable filter can miss
paraphrased evidence and can flag incidental lexical overlap. Upstream-main corpus pins are
reproducible but do not provide a historical-version comparison unless additional versioned
corpora are explicitly pinned. No candidate generation or human review has been run in this
implementation turn; the inventory below is regenerated from the JSONL files by
`docspilot eval-dataset-stats --final`.

<!-- GENERATED_DATASET_COUNTS_START -->
| Measure | Count |
|---|---:|
| Total | 0 |
| Category `factual_lookup` | 0 |
| Category `how_to_multi_step` | 0 |
| Category `multi_chunk_synthesis` | 0 |
| Category `code_example_request` | 0 |
| Category `ambiguous` | 0 |
| Category `version_specific` | 0 |
| Category `unanswerable` | 0 |
| Split `tuning` | 0 |
| Split `test` | 0 |
| Source `fastapi` | 0 |
| Source `pydantic` | 0 |
| Verified | 0 |
| Unverified | 0 |
| Answerable | 0 |
| Unanswerable | 0 |
<!-- GENERATED_DATASET_COUNTS_END -->

## Exploratory retrieval evaluation

`docspilot eval-retrieval` runs retrieval-only measurements against an explicit provisional
schema-v2 tuning split and the locally cached pinned corpus/index. Reports are labeled
`EXPLORATORY - NOT FINAL BENCHMARK RESULTS`; this command does not read the test split or alter
dataset files. Its primary match requires the retrieved chunk to have the gold evidence source
and URL and contain the complete verbatim quote. The separately reported heuristic uses the
existing two-token evidence overlap matcher. Reports count gold quotes that cannot fit inside any
single indexed chunk so chunk-boundary limitations remain visible. Strict/heuristic disagreements
and up to twenty strict misses at rank ten are saved with per-query retrieval results and input
fingerprints. Synthetic questions were generated from the same documentation corpus, so lexical
retrieval results may benefit from passage-conditioned wording. These exploratory measurements
are not final benchmark claims and do not use provisional Class D annotations as ground truth.

The `--retrieval-mode` option compares `hybrid` (the default), `bm25`, and `dense` using the
existing service toggles. BM25-only does not construct or query the dense embedder; dense-only
does not build or query the BM25 index. Fusion is separately selected with
`DOCSPILOT_RETRIEVAL_FUSION_STRATEGY=unified_global_rrf|hierarchical_rrf`; the default is
`unified_global_rrf`. `docspilot search` and `eval-retrieval` accept `--fusion-strategy` to override
the setting for one command. Hierarchical retrieval fuses dense and BM25 within each source, then
fuses source rankings. Unified global hybrid retrieval builds one cached BM25 pool over selected
source chunks (shared IDF and average document length), merges dense candidates by cosine, and
performs one global RRF. Dense-only and BM25-only use their respective global ranking without an
RRF operation. Recreating the retrieval service after an index rebuild refreshes loaded chunks and
cached BM25 pools; an existing service does not watch Qdrant for live changes. Unified dense
merging requires compatible model/dimension metadata and cosine collections. Reranking is a
post-fusion stage; query rewriting remains an independent setting.

An optional `eval-retrieval --questions-file <path>` JSONL accepts `{library, question, page_url,
exact_quote}` records and `{library, question, page_url, exact_quotes}` records for multiple evidence
passages on one page. The legacy single-quote form remains supported. Every quote in a list must be
distinct and an exact substring of the dataset's locally pinned page; any invalid row aborts before
retrieval or report writing. Strict hit means at least one supplied quote is retrieved, while strict
recall is the fraction of supplied quotes retrieved. This mode is intended for user-supplied
questions; none are bundled or generated by the evaluator.

The unified global experiment used the 147-question tuning pool and reported strict Hit@10 100/147,
strict recall@10 0.6565, strict MRR@10 0.4237, and page Hit@10 132/147 in
`evals/reports/m4b-unified-global-rrf/`. This same-pool comparison is optimization-biased: the
questions were generated from the same documentation corpus, and the results lack independent
semantic verification. They are exploratory observations, not final benchmark claims or proof of
answer accuracy. Unified global RRF is now the configured default; hierarchical RRF remains
selectable. The live production-path result is stored separately when run, with timing fields
measured around actual service queries.
Latencies from separate processes remain exploratory observations, not controlled performance
benchmarks.

### Provider request budgets for live generation evaluations

`ProviderAttemptBudget` is an evaluation-owned, concurrency-safe counter injected into the
HTTP provider adapter. Each explicit HTTP attempt reserves one unit immediately before
`httpx` dispatch. Reservations are conservative: a cancellation after reservation is not
refunded, and local dispatch does not prove that a provider received or billed the request.
Explicit retries reserve separate units; fallback generators must receive the same budget
instance. Exhaustion raises a distinct `ProviderBudgetExhausted` outcome before dispatch,
which the streaming service reports as `budget_exhausted`, never as an abstention or answer.
Cache hits bypass transport and do not consume attempts. Synthetic generation evaluation
continues to use disposable in-memory caches. Controlled live comparisons should disable the
cache (or use isolated namespaces) and share one budget across questions and paired arms.

The adapter uses direct `httpx` streaming without SDK retries, configured automatic retries,
redirect following, reconnects, or network work during initialization. Its visible retry loop
is budgeted. The counter reports configured, reserved, locally dispatched, successful and
failed attempts, cache hits, and budget blocks; it cannot establish provider-side billing or
receipt. Provider, model, pricing, free-tier eligibility and account billing must be reviewed
separately. No live provider evaluation was performed as part of this implementation, and the
synthetic-only evaluation command sends no provider requests.

For a future ten-question smoke test, the required controls are: ten logical requests, a shared
budget of ten outbound attempts, one explicitly approved provider and model, zero retries,
fallback disabled, cache disabled or isolated, the existing request timeout, and stop-on-budget
exhaustion. Provider/model values remain unset until separately approved after availability and
pricing review; no configuration is treated as evidence of free-tier access.

The controlled CLI's dry-run planning form is:

```powershell
uv run docspilot eval-generation --controlled-provider --input <questions.jsonl> `
  --provider <approved-provider> --model <approved-model> --attempt-budget 10 `
  --timeout 30 --retrieval-strategy unified_global_rrf --dry-run
```

Add `--retrieval-strategy hierarchical_rrf` a second time for a paired plan. This command
validates input and prints a plan only; it does not read credentials, initialize retrieval,
create the output directory, or send requests. Live execution is a separate path that requires
explicit `--live-authorized`, selected-provider credentials, and a new output directory; it can
send provider requests and should be run only after separate approval.

## Schema-v2 finalized artifact contract (Stage 3C)

The internal manifest-v2 contract binds final split bytes, replay-derived ledger state and revision
occurrences, conversion and promotion source snapshots, corpus pins, the separately fingerprinted
indexed document contents, candidate exclusions, threshold counts, and exposure partitions. Its
canonical SHA-256 seal checks internal consistency; it does not authenticate who created or
approved the artifact.

Structural verification is self-contained and replays the copied ledger and provenance. Full
evidence verification additionally requires the locally available pinned corpus and confirms that
every supplied source/URL and quote resolves in the indexed document inventory. Empty evidence is
allowed where the review schema does not require a quote, including Class D evidence-based
abstention. Test provenance remains `exposed_validation`; unavailable pilot exposure records remain
unknown. The staged writer remains internal and public v2 `--apply` remains disabled pending
Stage 3E exposure-registry integration. Read-only finalized-v2 loading is available through
`load_finalized_v2_structural` or `load_finalized_v2_full`; callers must request an explicit
validation level through `load_versioned_split` when dispatching finalized schema-v2 data. Both
validate the entire artifact before returning either split. Only full validation against a local
pinned corpus is evaluation-ready; structural validation alone must not be treated as evidence
validated. V1 sealed bytes and explicit legacy-v1 loading remain supported, while v1 paths reject
directories carrying schema-v2 artifacts.

## Synthetic generation infrastructure (M4C.1)

Run `uv run docspilot eval-generation --synthetic-only` for controlled cases A–M. The runner
passes fixture responses and controlled exceptions through the existing `answer_events` and
grounding/citation validation path using an in-memory cache double. It constructs no HTTP
provider, retrieval client, embedding model, or evaluation dataset. Provider and finalized modes
are refused. The report records mechanical response/citation outcomes separately from optional
semantic expectation labels supplied by the synthetic fixtures; no semantic judge or similarity
heuristic is used. Fixture labels describe test expectations, not model quality. Reports are
written to a new `evals/reports/m4c1-synthetic-generation/` directory and are never overwritten.

This report evaluates generation evaluation infrastructure using controlled synthetic responses.
It does not measure the answer quality, hallucination rate or faithfulness of an actual language
model.

### Read-only corpus Git metadata investigation

The M4C.1 integrity investigation found 644 additional Git-internal files in the FastAPI corpus
object pack directory: 161 complete `.pack`, `.idx`, `.promisor`, and `.rev` groups, totaling
547,471 bytes. Both corpus clones use `partialclonefilter=blob:none`; lazy object retrieval is the
likely cause, but the cause was not conclusively established. All 9,662 files in the earlier
protected snapshot retained their sizes and SHA-256 hashes. FastAPI remained at
`79cab5bed28b24d92c185d236feb33f5783dfeb3`, Pydantic at
`becee9cc0ef8132e854762448fde76aa56608c6b`, and the indexed document fingerprint remained
`469debda2168774f7f9e7cff61a285edec30c79bdf8083d147be9aac8dbdd2bf`. Qdrant files, historical
datasets, review logs, and existing evaluation reports were unchanged. The owner accepted this
specific 644-file Git metadata exception; it does not authorize corpus-content, dataset, index, or
report changes.

A later pre-execution inventory for the corrective M4C.1 run found 184 further FastAPI pack files
(46 complete four-file groups; 270,487 bytes) beyond the earlier snapshot. Their origin is
unconfirmed and they are not included in the owner's accepted 644-file exception. They were left
untouched. For future read-only corpus Git audits, set
`GIT_NO_LAZY_FETCH=1` and `GIT_OPTIONAL_LOCKS=0` before running Git commands, and avoid commands
that can trigger object retrieval or maintenance.
