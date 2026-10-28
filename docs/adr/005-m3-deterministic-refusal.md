# ADR 005: M3 deterministic grounding and refusal

- Status: accepted
- Context: hybrid RRF scores are rank-fusion values, not calibrated relevance probabilities;
  user-approved M3 behavior rules out a runtime judge and inactive numeric gate.
- Decision: refuse immediately on empty usable context, on the model's fixed insufficient-context
  sentinel, or when citation validation leaves no valid cited chunk. Strip unknown/out-of-range
  `[n]` markers while streaming and at final validation. Flag declarative prose lacking a valid
  citation; code blocks are exempt. Resolve citations only through the numbered retrieved chunks
  and emit metadata from our `Chunk` objects. This proves referential integrity, not semantic
  entailment. Log the top dense cosine and optional reranker score for later M4 calibration; do
  not activate a numeric threshold in M3.
- Alternatives: using RRF for a threshold is invalid because it is rank-based; a model judge is
  explicitly excluded by the approved M3 decision. Semantic support classification is deferred.
- Consequences: the deterministic refusal is predictable and offline-testable but may over-refuse
  answers whose generation omits citations. Citation presence does not prove that a claim is
  supported by that source.
