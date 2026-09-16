from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Dependency-free lexical embedder for tests and offline baselines."""

    def __init__(self, dimensions: int = 256):
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self.dimensions = dimensions

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(text) for text in texts]

    def _encode_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in TOKEN_PATTERN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest, "big") % self.dimensions
            vector[slot] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


class SentenceTransformerEmbedder:
    """Lazy adapter for the semantic embedder used in the original notebook."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        revision: str | None = None,
        cache_folder: str | None = None,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.revision = revision
        self.cache_folder = cache_folder
        self.device = device
        self._model = None

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                revision=self.revision,
                cache_folder=self.cache_folder,
                device=self.device,
                trust_remote_code=False,
            )
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return vectors.tolist()


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimensions do not match")
    return float(sum(a * b for a, b in zip(left, right, strict=True)))


class InMemoryVectorStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._documents: list[Document] = []
        self._vectors: list[list[float]] = []

    @property
    def document_ids(self) -> frozenset[str]:
        return frozenset(document.id for document in self._documents)

    def add(self, documents: Sequence[Document]) -> None:
        documents = list(documents)
        if not documents:
            return
        known = {document.id for document in self._documents}
        incoming = [document.id for document in documents]
        duplicates = known.intersection(incoming)
        if len(incoming) != len(set(incoming)) or duplicates:
            raise ValueError("document ids must be unique")
        self._vectors.extend(self.embedder.encode([document.text for document in documents]))
        self._documents.extend(documents)

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be at least 1")
        if not self._documents:
            return []
        query_vector = self.embedder.encode([query])[0]
        ranked = sorted(
            (
                SearchResult(document=document, score=cosine_similarity(query_vector, vector))
                for document, vector in zip(self._documents, self._vectors, strict=True)
            ),
            key=lambda result: (-result.score, result.document.id),
        )
        return ranked[:k]
