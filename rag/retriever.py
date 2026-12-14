"""Hybrid retrieval: Chroma + BM25 fused with RRF.

The role filter runs inside each leg, so hidden chunks are never scored. Results are
checked again before returning and we fail closed if anything slips through.
Ties break on best single-leg rank, then chunk_id, so output is deterministic.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .access import check_role
from .chunking import index_text
from .config import Settings
from .embeddings import Embedder, build_embedder
from .models import Chunk, RetrievedChunk, role_key
from .stores import KeywordHit, KeywordIndex, VectorHit, VectorStore

log = logging.getLogger(__name__)

MODES = ("hybrid", "semantic", "bm25")


class AccessViolation(RuntimeError):
    """A retrieved chunk is not visible to the role. Must never happen; retrieval fails closed."""


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """sentence-transformers cross-encoder, loaded lazily (only when reranking is turned on)."""

    def __init__(self, model_name: str) -> None:
        self.name = model_name
        self._model = None

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.name)
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]                      # final top-k, best first
    semantic_hits: list[VectorHit] = field(default_factory=list)
    bm25_hits: list[KeywordHit] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    mode: str = "hybrid"

    @property
    def top_similarity(self) -> float | None:
        """Best cosine similarity from the semantic leg (None if that leg didn't run)."""
        return max((h.similarity for h in self.semantic_hits), default=None)

    @property
    def top_bm25(self) -> float | None:
        return max((h.score for h in self.bm25_hits), default=None)


def rrf_fuse(semantic: Sequence[VectorHit], bm25: Sequence[KeywordHit], *,
             rrf_k: int, top_n: int) -> list[RetrievedChunk]:
    """Pure RRF over two ranked lists. Keeps each leg's raw score and rank for traces."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    merged: dict[str, RetrievedChunk] = {}
    for h in semantic:
        rc = merged.setdefault(h.chunk.chunk_id, RetrievedChunk(chunk=h.chunk))
        rc.semantic_score, rc.semantic_rank = h.similarity, h.rank
        rc.rrf_score += 1.0 / (rrf_k + h.rank)
    for h in bm25:
        rc = merged.setdefault(h.chunk.chunk_id, RetrievedChunk(chunk=h.chunk))
        rc.bm25_score, rc.bm25_rank = h.score, h.rank
        rc.rrf_score += 1.0 / (rrf_k + h.rank)

    def best_rank(rc: RetrievedChunk) -> int:
        return min(r for r in (rc.semantic_rank, rc.bm25_rank) if r is not None)

    ordered = sorted(merged.values(),
                     key=lambda rc: (-rc.rrf_score, best_rank(rc), rc.chunk.chunk_id))
    return ordered[:max(top_n, 0)]


def _visible(chunk: Chunk, role: str) -> bool:
    return bool(chunk.to_metadata().get(role_key(role)))


class HybridRetriever:
    def __init__(self, settings: Settings, embedder: Embedder, vector_store: VectorStore,
                 keyword_index: KeywordIndex, reranker: Reranker | None = None) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.reranker = reranker

    @classmethod
    def from_settings(cls, settings: Settings, embedder: Embedder | None = None,
                      reranker: Reranker | None = None) -> HybridRetriever:
        """Open the indexes built by `rag_pipeline.py ingest` (raises IndexNotBuiltError if missing)."""
        if reranker is None and settings.use_reranker:
            reranker = CrossEncoderReranker(settings.reranker_model)
        return cls(
            settings,
            embedder or build_embedder(settings),
            VectorStore(settings.chroma_dir, settings.collection_name),
            KeywordIndex.load(settings.bm25_path),
            reranker,
        )

    @property
    def pool_size(self) -> int:
        """Candidates taken from each leg before fusion (more than top_k so RRF has overlap to work with)."""
        return max(self.settings.top_k * 4, 20)

    def retrieve(self, query: str, role: str, *, mode: str = "hybrid",
                 top_k: int | None = None) -> RetrievalResult:
        check_role(role)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        query = (query or "").strip()
        if not query:
            raise ValueError("query is empty")
        k = top_k or self.settings.top_k
        timings: dict[str, float] = {}
        sem: list[VectorHit] = []
        kw: list[KeywordHit] = []

        if mode in ("hybrid", "semantic"):
            t0 = time.perf_counter()
            vec = self.embedder.embed_query(query)
            sem = self.vector_store.query(vec, role, self.pool_size,
                                          embedding_model=self.embedder.name)
            timings["retrieve_semantic"] = (time.perf_counter() - t0) * 1000
        if mode in ("hybrid", "bm25"):
            t0 = time.perf_counter()
            kw = self.keyword_index.search(query, role, self.pool_size)
            timings["retrieve_bm25"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        n_fused = self.pool_size if self.reranker else k
        fused = rrf_fuse(sem, kw, rrf_k=self.settings.rrf_k, top_n=n_fused)
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        if self.reranker and fused:
            t0 = time.perf_counter()
            scores = self.reranker.score(query, [index_text(rc.chunk) for rc in fused])
            for rc, s in zip(fused, scores):
                rc.rerank_score = s
            fused.sort(key=lambda rc: (-(rc.rerank_score or 0.0), -rc.rrf_score, rc.chunk.chunk_id))
            timings["rerank"] = (time.perf_counter() - t0) * 1000
        chunks = fused[:k]

        # Stores already filter; double-check anyway and fail closed.
        for rc in chunks:
            if not _visible(rc.chunk, role):
                log.error("access violation in retrieval: chunk outside role filter")
                raise AccessViolation("retrieval returned a chunk outside the role's access")

        return RetrievalResult(chunks, sem, kw, timings, mode)
