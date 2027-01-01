# ADR 010: Promote reviewed provisional datasets atomically

- Status: accepted
- Context: `eval-prepare` creates a reviewable tuning-only copy, while the existing generation
  finalizer starts from raw candidates, filters again, and writes split files directly. There was
  no supported path to turn reviewed edits into a final held-out dataset without re-running those
  filters or risking the reviewed source.
- Decision: add `eval-promote`, which reads a validated provisional directory and plans an
  approximately 70/30 section-group split. Planning is read-only by default; `--apply` is required
  to publish. Output must be a new versioned directory and is staged beside its destination,
  validated, then atomically renamed into place. The source directory is hashed before planning
  and rechecked before publication. Candidate `9c3c8721ccc37b35b4dc` is always excluded with a
  recorded reason, and additional item IDs can be excluded explicitly.
- Eligibility: at least 200 items after exclusions, at least 60 verified items to preserve the M4
  human-review requirement, and at least 40 verified unanswerable items. A group can enter test
  only when every member is verified. Groups that cannot enter test remain entirely in tuning;
  unverified unanswerables therefore cannot enter test. Empty tuning or test splits refuse
  publication.
- Manifest and seal: `manifest.json` records source file hashes and their aggregate fingerprint,
  source and copied decision-log fingerprints, reviewer names, counts, exclusions and reasons,
  split seed and realized ratio, and hashes of every other output file. `seal_hash` is SHA-256 of
  UTF-8 canonical JSON (`sort_keys=True`, separators `(',', ':')`, `ensure_ascii=False`) of the
  complete manifest object with only the `seal_hash` key omitted. This avoids a circular hash.
  The header continues to hash `tuning.jsonl` and `test.jsonl`. Loaders and final review verify
  file hashes, manifest metadata, counts, verification state, split membership, and the seal.
  Published final datasets are immutable through the review CLI. Corrections require preparing,
  reviewing, and promoting a new dataset version; the existing version's hashes and seal are
  never refreshed. This is an integrity checksum, not a keyed signature against deliberate
  rewriting of both data and hashes.
- Alternatives: rerun generation finalization was rejected because it discards human edits and
  uses raw candidates; editing the provisional directory in place was rejected because it risks
  reviewed data; moving individual unverified records to tuning after splitting was rejected
  because that can leak shared document sections.
- Consequences: existing generation filtering and default `split_by_section` behavior remain
  unchanged. Promotion can produce a test fraction below 30% when verification constraints or
  connected section groups limit eligible groups; the realized ratio is recorded. A dataset that
  misses any gate remains provisional and is not published.
