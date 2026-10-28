# ADR 001: Placeholder vectors during M1 ingestion

## Context

M1 requires the ingestion command to create and incrementally maintain Qdrant points. The embedding interface and local embedding model are scoped to M2, and CI and unit tests must remain offline. A Qdrant server may not be running on a developer machine.

## Decision

The CLI uses Qdrant's embedded local storage under ignored `.data/qdrant/`, and stores a one-dimensional placeholder vector for each chunk while preserving its text, provenance, and content hash in payload. M2 must replace this indexing path with the configured local embedder before retrieval is enabled. The library indexer accepts a Qdrant client, so a server-backed client can be substituted without changing ingestion logic.

## Alternatives

- Add the embedding model during M1: this pulls retrieval scope forward and adds large model downloads to ingestion.
- Require the Docker Qdrant service: this makes the acceptance command depend on a running service and prevents local/offline indexing.
- Skip Qdrant writes: this would not satisfy M1 indexing acceptance.

## Consequences

Incremental ingestion and metadata are testable now, but the M1 collection is not semantically searchable. It must be rebuilt with real vectors in M2. The command indexes locally; the existing Docker service remains available for later server-backed use.
