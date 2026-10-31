# ADR 008: M4a dataset labels, corpus pins, and review boundary

- Status: accepted
- Context: M4 ablates chunking strategy, so labels tied to chunk IDs become invalid when chunk
  boundaries change. Synthetic candidates need reproducible evidence, category/source balance,
  held-out data protection, and explicit human verification while CI remains offline.
- Decision: label evidence at the source-document level as `(source, url, heading_path, quote)`.
  The quote must be a verbatim substring of the pinned page. Retrieval hit matching requires the
  same source and URL plus a contiguous word overlap, so fixed, recursive, and heading chunks can
  all match without depending on chunk IDs. Pin each docs repository by full Git commit SHA in
  `corpus-pins.yaml`; generation creates a separate `.data/eval-corpora/` checkout and never
  updates the ingestion checkout.
- Generation: stratify by both source and category with a fixed seed; call the shared Gemini HTTP
  adapter only after showing an upper-bound call and RPM-floor estimate and receiving `--confirm`.
  Candidate prompts are cached through the shared SQLite cache and written by completed batches
  to JSONL for resume. Apply length, reference-answer, verbatim-evidence, versioned distinctive-
  term triage, and local embedding near-duplicate filters before review. Triage uses page-level
  IDF from the pinned corpus and source-local top-five BM25 pages. Status records are keyed by
  item ID and persisted additively. The three statuses are provisional heuristics, never evidence
  of answerability; only likely-answerable candidates leave the unanswerable pool and remain in
  triage records for review.
- Splits: group items by connected source-document sections (including multi-document evidence),
  then assign groups toward a seeded, approximately 70/30 category/source-stratified split.
  Store tuning and test JSONL separately and hash both in `header.json`. Dataset loaders reject
  test data unless the caller supplies the explicit final authorization flag. Any unanswerable
  item without explicit human verification is forced into tuning before split files are written.
- Review: only an explicit human accept or edit sets `verified`, `verified_by`, and
  `verified_at`. Review changes persist after every action; reject removes an item and skip
  defers it. The stratified queue prioritizes broad coverage early. Test-set review requires
  `--final`.
- Alternatives: chunk IDs would leak chunker-specific labels into M4; a shared mutable source
  checkout would make later generation non-reproducible; remote embeddings or provider SDKs
  would add cost/dependencies and bypass the existing zero-cost adapter.
- Consequences: corpus copies and the generation cache are local ignored files; synthetic
  questions can inherit model/source biases. BM25 screening can miss semantic support or flag
  weak lexical matches, so unanswerable labels are never auto-verified. This dataset-only
  milestone defines no metrics runner, judge, or experiment configuration.
