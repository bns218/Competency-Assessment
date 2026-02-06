from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.document_processing import DocumentChunk


@dataclass
class ScoredChunk:
    chunk: DocumentChunk
    score: float


class TfidfIndex:
    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def build(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
        corpus = [c.text for c in chunks] or [""]
        self._matrix = self._vectorizer.fit_transform(corpus)

    def add(self, chunks: list[DocumentChunk]) -> None:
        self.build(self._chunks + chunks)

    def search(self, query: str, top_k: int = 4) -> list[ScoredChunk]:
        if not self._chunks or self._matrix is None:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results = [ScoredChunk(chunk=self._chunks[idx], score=float(score)) for idx, score in ranked[:top_k]]
        return [r for r in results if r.score > 0]
