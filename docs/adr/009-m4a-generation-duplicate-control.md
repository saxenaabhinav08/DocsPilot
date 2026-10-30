# ADR 009: Prevent repeated M4a candidate questions

## Context

The saved raw candidate file contained semantically similar questions across separate generation
batches. Batch prompts carried documentation context but did not tell the provider which questions
had already been asked. The local embedding dedupe filter ran only during finalization, after raw
candidates had already accumulated. Prompt hashes in the saved records do not indicate repeated
batch prompts: items from the same multi-question response share a prompt hash.

## Decision

- Snapshot recent questions from the matching source and category before each batch. Sort the
  exclusions deterministically and bound them by configurable item and estimated-token budgets.
- Seed section choice with the per-stratum batch index, so distinct batches can use different
  sections while a retry before append reproduces the same request and cache key.
- Apply the existing local embedding duplicate filter to each generated batch against saved
  questions in that same source/category. Append only unique new candidates and report drop counts.
  Stop after saving the batch if its duplicate rate exceeds the configurable threshold.
- Append to `raw_candidates.jsonl`; never rewrite existing candidate records during generation.
- Omit generation temperature from the request to use Gemini's provider default, and record
  `null` in `generated_with.temperature` to distinguish that choice from an explicit value.

## Alternatives

- Rely on finalization dedupe: rejected because duplicate records already pollute resumable raw data.
- Make prompts fully deterministic with temperature zero: rejected because the provider default is
  requested and temperature alone does not provide exclusion memory.
- Add a paid dedupe service or remote embedding API: rejected by the zero-cost requirement.

## Consequences

Prompt size grows by a bounded amount, and local question embeddings are computed once per batch
against its matching source/category history. Duplicate batches stop with a resumable error and
cached failed responses are removed when no unique candidate can be appended. Existing saved raw
candidate bytes remain untouched; the finalization dedupe remains as a corpus-wide safety net.
