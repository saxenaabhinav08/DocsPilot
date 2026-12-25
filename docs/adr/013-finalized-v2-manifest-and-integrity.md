# ADR 013: Finalized schema-v2 manifest and integrity boundary

- Status: implemented internally in Stage 3C; public publication and finalized loading remain disabled.

## Context

Promotion planning already derives eligibility and verification from schema-v2 ledger replay,
but there is no finalized v2 artifact contract. A final artifact must remain replayable after its
mutable provisional source directories are unavailable, preserve v1 conversion provenance, and
distinguish structural integrity from checking quoted evidence against the pinned corpus.

## Decision

Define a strict `manifest.json` schema version `2.0`. Its canonical seal is SHA-256 over canonical
UTF-8 JSON (sorted keys, compact separators, Unicode preserved), excluding only `seal_hash`.
The payload inventory hashes every file except the manifest itself. Paths must be safe relative
POSIX paths, files must be regular files, and symlinks, unlisted files, duplicate JSON keys,
unsupported versions, malformed hashes, missing event files, and inconsistent replay are refused.

The manifest binds the finalized header and split files, counts, corpus pins and a separate
fingerprint of the cleaned indexed document contents, the complete ledger and its event count/head,
each candidate's current revision hash and revision-event occurrence hash, replay-derived effective
verification, final split membership, deterministic exclusions, threshold accounting, and exposure
partitions. It also binds two byte-complete provenance snapshots: the exact v1 conversion source
and the current v2 promotion source. The final artifact carries its own ledger, conversion
provenance, historical decision log, corpus pins, and both source snapshots, so structural replay
does not require either mutable source directory.

The mandatory exclusion `9c3c8721ccc37b35b4dc` must be present exactly once in exclusions with the
established reason. It remains represented in the copied source and ledger provenance. Every
replayed candidate is accounted once as tuning, test, or excluded. Effective verification and
reviewer metadata are reconstructed from the current revision occurrence in replay; stored item
flags and historical v1 review decisions are not authoritative.

Full evidence validation requires the local pinned corpus. Each supplied evidence source and URL
must exist in the indexed document inventory and each quote must occur verbatim. An empty evidence
list is permitted by the review schema, including Class D abstention, which does not require an
answer-supporting quotation. Pin identity and indexed-content fingerprints are checked separately.

Existing promotion gates remain unchanged: 200 eligible items, 60 effectively verified items, 40
Class D items, 40 effectively verified Class D items, every test item verified, nonempty splits,
and section isolation. Class C partial answers do not count toward Class D. A test split below the
existing 30% target remains blocked by the accepted connected-group target-unreachable rule; no
tolerance or new minimum is introduced. Empty eligibility reports a null target and fraction with
`not_assessable_empty_pool`, never target adequacy. Test provenance remains `exposed_validation`.

The unsigned SHA-256 seal detects accidental or internally inconsistent changes; it does not prove
authorship, authorization, or tamper resistance against an actor able to rewrite the artifact and
recompute hashes. Historical pilot IDs are unavailable in the current source records, so the
manifest records that event as unavailable and leaves affected test membership unknown unless
direct or section-overlap provenance can be derived.

Stage 3C exposes only an internal staged writer and verifier for temporary fixtures. It does not
enable `eval-promote --apply` or schema-v2 finalized loader dispatch. Public publication remains
blocked until later publication and strict-loader stages establish their own contract. The
existing platform publication behavior, including the documented residual POSIX empty-directory
rename race, is unchanged.

## Alternatives

- Requiring mutable provisional paths for final replay was rejected because final evaluation would
  depend on external files that can change or disappear.
- Treating a corpus commit pin as a content fingerprint was rejected: a pin identifies a repository
  revision, while the content digest binds the exact cleaned files used by the evaluation index.
- Treating hashes as signatures was rejected because no signing identity or trust infrastructure is
  in scope.
- Enabling the public v2 apply path before the strict finalized loader exists was rejected to keep
  publication closed until the artifact contract is independently consumable.

## Consequences

Finalized v2 structure can be verified from its copied bytes and ledger without mutable source
directories. Full evidence validation still requires the exact local pinned corpus. Hashes provide
integrity checks, not authentication. The large provenance copy increases artifact size but keeps
the lineage independently inspectable. Public v2 publication and loading remain unavailable in
this stage.
