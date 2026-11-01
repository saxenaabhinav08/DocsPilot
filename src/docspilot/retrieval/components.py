"""Local model adapters used by dense retrieval and cross-encoder reranking."""

from collections.abc import Sequence
from importlib import import_module
from typing import Any, Protocol, cast


class Embedder(Protocol):
    """Encode text into dense vectors."""

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension without encoding a corpus."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input text."""


class Reranker(Protocol):
    """Score query and document pairs for relevance."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one relevance score per document."""


class QueryRewriter(Protocol):
    """Rewrite a user query for retrieval."""

    def rewrite(self, query: str) -> str:
        """Return a retrieval-oriented query."""


class SentenceTransformerEmbedder:
    """Embed text with the configured local Sentence Transformers model."""

    def __init__(self, model_name: str, *, local_files_only: bool = False) -> None:
        library: Any = import_module("sentence_transformers")
        model_kwargs = {"local_files_only": True} if local_files_only else {}
        self._model: Any = library.SentenceTransformer(model_name, **model_kwargs)
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            raise ValueError(f"Embedding model {model_name!r} does not expose its vector dimension")
        self.dimension = int(dimension)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts with normalized vectors suitable for cosine search."""
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return cast(list[list[float]], vectors.tolist())


class CrossEncoderReranker:
    """Rerank candidate chunks using a local cross-encoder."""

    def __init__(self, model_name: str) -> None:
        library: Any = import_module("sentence_transformers")
        self._model: Any = library.CrossEncoder(model_name)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score every query/document pair using the cross-encoder."""
        pairs = [(query, document) for document in documents]
        return [float(score) for score in self._model.predict(pairs)]


class BasicQueryRewriter:
    """Remove conversational query prefixes while preserving the information need."""

    _prefixes = ("can you tell me ", "could you explain ", "please explain ", "what is ")

    def rewrite(self, query: str) -> str:
        """Normalize a common conversational form into a retrieval query."""
        rewritten = " ".join(query.strip().split())
        lowered = rewritten.lower()
        for prefix in self._prefixes:
            if lowered.startswith(prefix):
                return rewritten[len(prefix) :].rstrip("? ")
        return rewritten
