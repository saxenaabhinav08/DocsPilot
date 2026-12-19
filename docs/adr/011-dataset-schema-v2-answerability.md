# ADR 011: Versioned evaluation answerability annotations

- Status: accepted for Phase 2A; final publication remains disabled pending Phase 2B.

## Context

Schema v1 couples `category="unanswerable"` to `answerable=false`. That prevents question
type from being recorded independently from the expected response and fails to represent partial
answers, grounded negative answers, clarifications, unresolved annotations, and rejected records.
The SPEC requires question categories and an answerable boolean as separate dimensions.

## Decision

Keep the v1 `DatasetItem` and v1 header wire format stable. Add separately validated schema-v2
records with question-type categories `factual_lookup`, `how_to_multi_step`,
`multi_chunk_synthesis`, `code_example_request`, `ambiguous`, and `version_specific`; answerability
classes A through F; an expected behavior; and a derived `answerable` boolean. The accepted
class/behavior/boolean matrix is:

| Class | Behavior | answerable | Final eligible |
|---|---|---:|---:|
| A | `direct_grounded_answer` | true | yes |
| B | `grounded_negative` | true | yes |
| C | `qualified_answer` | true | yes |
| C | `partial_with_uncertainty` | false | yes |
| D | `evidence_based_abstention` | false | yes |
| E | `clarification` | true | only with category `ambiguous` |
| F | none | none | no |

Class E with another category is invalid. This intentionally represents SPEC-style ambiguous
questions; it remains `answerable=true`, matching v1 review, retrieval, and promotion semantics.
Class F is annotation-only, provisional/rejected state and has no behavior or final eligibility.
Unresolved converted records have null class, behavior, and derived label. Their old binary value
is retained only as `legacy_answerable`, a provisional-only field rejected on resolved records.
Conversion copies the v1 record as provenance, resets verification and reviewer metadata, and
assigns tuning. The source v1 record remains the provenance reference; Phase 2B's review ledger
must reference that record when a v2 annotation is resolved.

The v2 `header.json` adds `answerability_policy_version`, validated against supported policy
versions. The v1 header has no such field. The manifest format and canonical seal are unchanged.
Generation, prepare, and review continue to default to v1. V2 statistics count class D alone as
SPEC-unanswerable; class-C partial-with-uncertainty is reported separately. The SPEC's 40+
unanswerable minimum therefore means class D only. Existing promotion still checks
`answerable=false`, which includes class-C partial answers; Phase 2B must change promotion to count
class D and must resolve verification through the annotation ledger. No promotion threshold or
logic is changed here.

V2 provisional stats and section splitting support unresolved converted records. V2 final loading,
generation finalization, promotion, and review fail closed until Phase 2B supplies annotation
resolution and decision provenance. No v2 final manifest or seal is emitted by this phase.

## Alternatives

- Changing v1 in place was rejected because it would break existing JSONL validation, canonical
  serialization, and seals.
- Inferring an A-F class from a v1 binary label was rejected because the binary label does not
  encode expected behavior or evidence quality.
- Allowing v2 through current review/promotion was rejected because their verification semantics
  are based on the v1 record, not an auditable class/behavior decision ledger.

## Consequences

V1 data remains readable and byte-stable. V2 can be explored in provisional fixtures and counted
without treating legacy labels as current decisions. V2 cannot be published until Phase 2B adds a
review ledger, effective-decision resolution, class-D promotion eligibility, and final-seal
provenance.
