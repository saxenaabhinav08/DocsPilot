# ADR 012: Hash-chained annotation ledger for schema v2

- Status: accepted for Phase 2B Stage 1; review integration and publication remain deferred.

## Context

Schema v2 records are provisional and unresolved records retain `legacy_answerable` only for
historical context. The v1 review log contains 215 historical decisions. Those records are
immutable provenance; importing or referencing them must not confer effective v2 verification.
The ledger is implemented as an isolated library and is not connected to review, promotion,
finalization, loading, or any real dataset in Stage 1.

## Decision

Use a strict `ledger_schema_version="1.0"` event schema. Store one canonical full-snapshot event
per sequence at `events/{sequence:08d}.json`. Event types are `annotation_revision`,
`verification`, `rejection`, and `reinstatement`; unknown types and fields fail closed. Annotation
revision payloads are validated through `DatasetItemV2`, with an explicit supported
`answerability_policy_version` and a typed source reference.

Event JSON uses the existing canonical JSON convention: UTF-8, sorted keys, compact separators,
and no ASCII escaping. `event_hash` is SHA-256 of canonical event data with only `event_hash`
omitted. `operation_id` is a SHA-256 of the operation intent, including sequence, observed
previous-event hash, item/revision identities, payload, and actor, but excluding the clock time.
Thus retrying the same spec after a committed write returns the existing event even if the clock
has advanced. A new operation against a later ledger head receives a different operation ID.

## Revision identity and verification

The semantic revision fingerprint hashes exactly: policy version, item ID, question text, source,
corpus version, category, answerability class, expected behavior, derived answerable value,
reference answer, and the ordered evidence records (source, URL, heading path, quote). Every value
is serialized through the canonical JSON helper. Changes to any of these fields or to the policy
change the fingerprint. `verified`, reviewer metadata, timestamp, split, and ledger pointers are
excluded to avoid circularity and because they do not change the answer semantics.

Verification events bind both the semantic fingerprint and the event hash of the current revision
occurrence. Therefore A → B → A produces a new A revision event; the earlier A verification does
not become effective again. A verification event is accepted only for the current resolved,
final-eligible revision. Class F is never effectively verifiable. Class E is eligible only with
category `ambiguous` and behavior `clarification`, as established by ADR 011. Populated fields
alone never imply verification.

Only an explicit verification event from a reviewer counts. AI recommendations and automated
mechanical validation have no verification event type. The actor string is an audit label, not
cryptographic proof of human identity. Stage 2 must require a human to inspect the item and its
pinned evidence before creating the event.

## Provenance

The first revision requires a typed `source_ref`. A converted v1 reference contains its source
dataset/item identity, canonical v1 record fingerprint, source filename, whole source-file SHA-256,
exact JSONL-line SHA-256, and decision-log SHA-256. A matching decision record hash and line are
included together when that item has one. Canonical record fingerprints are distinct from hashes
of raw files and raw lines. Missing hashes are rejected; the ledger does not derive or fabricate
provenance. Stage 1 validates reference shape and ID binding but does not resolve references against
source files; Stage 2 must verify those hashes before importing an annotation. A record without a
v1 predecessor is allowed only with explicit `native_v2` origin.

The historical v1 decisions remain unchanged and are not replayed as v2 events. A reference to a
historical decision is provenance only and contributes zero to effective v2 verification. Stage 1
does not import or modify the 215 decisions or convert dataset records.

## Publication, replay, and limits

Publication writes and fsyncs a temporary file in the event directory, then uses `os.link` to
create the sequence path. On POSIX and Windows filesystems that support same-directory hard links,
the final path becomes visible with complete bytes and link creation fails if that path already
exists. Existing event bytes are never replaced. If hard links are unsupported, publication fails
closed; there is no rename or copy fallback. A failed/interrupted write leaves a recognized temp
artifact for reporting; replay does not read or delete it. Unknown published filenames, malformed
JSON, duplicate keys, invalid hashes, unsupported versions, missing intermediate sequences,
reordered events, invalid predecessors, stale revisions, and invalid transitions are rejected.

The writer is optimistic and single-logical-writer by default: each spec binds to the observed
sequence and previous-event hash. Competing writes for one sequence cannot overwrite one another;
one succeeds and the other fails with a conflict unless it is the same operation retry. A caller
must retry with the original spec to preserve idempotency. There is no fairness guarantee and no
multi-host locking protocol.

An internally valid ledger prefix cannot independently prove its terminal events were not deleted.
Stage 3 must bind the complete ledger file set, event count, and terminal event hash in the
finalized manifest. Hashes provide corruption detection and consistency, not authentication or
authorship proof. The existing manifest seal is not a digital signature.

## Promotion accounting and deferrals

V2 promotion must preserve at least 200 eligible questions, 60 effectively verified questions,
40 class D questions, 40 effectively verified class D questions, and effective verification for
every test item. The SPEC's 40+ unanswerable quota counts class D only; class-C
`partial_with_uncertainty` is reported separately and never counted as D. Stage 1 changes no
thresholds or counts and does not infer v2 classes or verification from v1 binary labels.

Stage 3 is expected to use a v2 manifest version while keeping v1 manifests byte- and
behavior-compatible. Its `test_split_provenance` must truthfully identify the previously exposed
cohort as `exposed_validation`; a seed change alone does not make it blind. Fact-level dedup,
hard-unanswerable coverage, shortcut mitigation, difficulty, fact groups, required claims,
acceptable alternatives, evidence-completeness annotations, and evidence-packet UI are deferred.
No placeholder fields are added for those workstreams.

Stage 3A adds read-only v2 promotion planning only. Eligibility and effective verification come
from validated ledger replay after excluding the mandatory candidate. The planned test split uses
the existing connected-section splitter and admits a group only when every current ledger revision
is effectively verified. Plans report ledger head/count, answerability policy, direct membership in
the old test cohort, section-overlap risk, and unknown exposure status. Previously exposed items
are reported, not filtered. The existing 30% target has no documented tolerance or minimum test
size; plans report target, achieved size, and deviation, and mark the plan blocked when eligible
verified section groups cannot reach the target. No test-specific Class D quota is added. V2
publication remains disabled until the v2 manifest and strict finalized loader are implemented.

## Consequences

Full snapshots use more space than patch events, but make replay and inspection direct. The
standalone ledger can validate events and report effective state, while v1 workflows are unchanged.
Stage 2 must connect human review without rewriting item files. Stage 3 must resolve and seal the
ledger, enforce class-D quotas, and retain strict v1/v2 compatibility. No dataset files, manifest,
CLI, review behavior, promotion path, or final loader are changed by Stage 1.

## Stage 2.2 conversion publication

`eval-convert-v2` converts only a schema-v1 source into a new schema-v2 provisional directory.
It refuses an existing destination before reading the source, builds in a sibling staging
directory, fingerprints source files and checks them again before publication, then publishes with
`os.rename`. Failure before publication removes only the owned staging directory. The source is
never changed. Immediately before rename the destination is checked again; on Windows rename
refuses an existing destination. On POSIX, two simultaneous conversions to the same path retain a
residual race in which rename may replace a concurrently-created empty directory. This is not
claimed as portable atomic no-overwrite protection.

Conversion creates unresolved v2 snapshots and initial annotation-revision events in deterministic
source order. V1 verification flags and the historical decision log are provenance only; the log
is copied byte-for-byte and never replayed into the ledger. Canonical v1 record fingerprints are
kept distinct from hashes of original JSONL lines and whole source files. Candidate
`9c3c8721ccc37b35b4dc` remains in provenance and is not removed or made eligible by conversion;
its mandatory exclusion is a downstream planning and promotion requirement.

## Stage 2.3a review core

The v2 review library validates converted provisional artifacts and initial ledger revisions before
returning a queue or accepting an action. It emits immutable ledger events only; item files,
headers, counts, conversion provenance, and historical decision logs remain unchanged. Queue order
prioritizes unresolved legacy-unanswerables, then test-split items, then the remaining source-order
items; rejected and effectively verified items are omitted. A verification caller confirms the
current semantic revision hash, occurrence hash, and answerability policy version separately.
Evidence must resolve against the pinned local corpus before verification; class-D abstention does
not require an answer-supporting quote. Historical v1 decisions and legacy binary labels remain
context only. An actor label is recorded but does not cryptographically establish human identity.
The command/UI integration is deferred to Stage 2.3b.

## Stage 2.3b interactive loop

The existing `eval-review --tuning-only` interface dispatches schema-v2 provisional inputs to
the ledger-backed review loop while preserving the v1 path. V2 requires an actor label and accepts
an optional explicit item ID for reinstatement or correction. Verification confirms a displayed
revision hash, occurrence hash, and policy version; the typed hash prefix must be at least twelve
characters. EOF, interruption, and incomplete annotation prompts publish no event. Summaries are
replayed from the ledger and distinguish effective verification, resolved class-D items, verified
class-D items, unresolved and rejected items, and counts by answerability class. The mandatory
excluded candidate remains in historical provenance but is omitted from ordinary review planning.
Actor labels are audit data, not cryptographic identity proofs.

## Stage 2.3a review core

The v2 review library validates converted provisional artifacts and initial ledger revisions before
returning a queue or accepting an action. It emits immutable ledger events only; item files,
headers, counts, conversion provenance, and historical decision logs remain unchanged. Queue order
prioritizes unresolved legacy-unanswerables, then test-split items, then the remaining source-order
items; rejected and effectively verified items are omitted. A verification caller confirms the
current semantic revision hash, occurrence hash, and answerability policy version separately.
Evidence must resolve against the pinned local corpus before verification; class-D abstention does
not require an answer-supporting quote. Historical v1 decisions and legacy binary labels remain
context only. An actor label is recorded but does not cryptographically establish human identity.
The command/UI integration is deferred to Stage 2.3b.
