# ADR 002: Multi-source search by source and chunking strategy

## Context

M1 indexes each source into `docspilot_<source>`, while M2 search selects one
`qdrant_collection` setting that defaults to FastAPI. Search therefore omits other
configured corpora. A source collection is also overwritten when it is ingested using a
different chunking strategy, which prevents M4 from selecting and comparing strategies.

## Decision

The retrieval package owns one source registry and collection-name helper. It validates
source names from `sources.yaml` and names each index `docspilot_<source>_<strategy>`.
Both indexing and search call the same helper. Search defaults to all configured sources;
callers may select sources and one explicit strategy. It loads each source/strategy
collection independently and combines per-collection ranks using reciprocal-rank fusion,
so dense and BM25 scores from different collections are never compared directly. All
collections are checked for compatible vector dimensions before search.

## Alternatives

- Keep a single collection per source: this overwrites the strategy under test and can
  silently mix index assumptions during M4 ablations.
- Merge raw scores from different collections: dense similarity and BM25 score scales
  are collection-specific and not comparable.
- Put all chunks in one global collection: this changes the existing per-source indexing
  layout and makes incremental source ingestion and corpus-level attribution less direct.

## Consequences

Chunk IDs already include the source in their UUID5 input, so IDs remain unchanged and
do not collide across sources. Existing `docspilot_<source>` indexes remain untouched,
but cannot be safely assigned a strategy because M1 did not store that information.
Reindex each source once for every strategy that should be searchable; the new indexes
use strategy-qualified collection names. The deprecated single-collection setting is
removed because it cannot represent multi-source search.
