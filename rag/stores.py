"""Vector store (Chroma, cosine) and keyword index (BM25 saved as JSON).

Both filter by role before scoring. BM25 is built per role, so restricted chunks never
skew another role's term stats. Rebuilds replace the index instead of appending.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .access import build_filter, check_role
from .chunking import index_text
from .models import Chunk, DocMeta, role_key

log = logging.getLogger(__name__)

INDEX_FORMAT_VERSION = 1


class IndexNotBuiltError(RuntimeError):
    """The index is missing or was built with a different embedding model / format."""


# --- Chunk <-> metadata --------------------------------------------------------


def chunk_from_metadata(text: str, meta: dict[str, Any]) -> Chunk:
    """Rebuild a `Chunk` from the flat metadata written by `Chunk.to_metadata()`."""
    doc_meta = DocMeta(
        doc_id=meta["doc_id"],
        title=meta["title"],
        department=meta["department"],
        sensitivity=meta["sensitivity"],
        allowed_roles=[r for r in str(meta["allowed_roles"]).split(",") if r],
        doc_type=meta["doc_type"],
        source_path=meta["source_path"],
        owner=meta.get("owner", ""),
        last_updated=meta.get("last_updated", ""),
        access_rule_declared=bool(meta.get("access_rule_declared", True)),
    )
    return Chunk(
        chunk_id=meta["chunk_id"],
        doc_id=meta["doc_id"],
        chunk_index=int(meta["chunk_index"]),
        text=text,
        heading_path=meta.get("heading_path", ""),
        chunk_type=meta["chunk_type"],
        meta=doc_meta,
    )


def _check_unique(chunks: Sequence[Chunk]) -> None:
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate chunk ids: {dupes[:5]}")


# --- Vector store ---------------------------------------------------------------


@dataclass
class VectorHit:
    chunk: Chunk
    similarity: float  # cosine similarity in [-1, 1]
    rank: int          # 1-based


class VectorStore:
    """ChromaDB persistent collection using cosine distance."""

    def __init__(self, path: Path, collection_name: str) -> None:
        import chromadb  # imported here so modules that don't touch the DB stay light

        self.path = Path(path)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=chromadb.Settings(anonymized_telemetry=False, allow_reset=False),
        )

    def rebuild(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]],
                embedding_model: str, batch_size: int = 256) -> int:
        """Drop the collection and write all chunks again. Returns the stored count."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings differ in length")
        _check_unique(chunks)
        existing = {c.name for c in self._client.list_collections()}
        if self.collection_name in existing:
            self._client.delete_collection(self.collection_name)
        col = self._client.create_collection(
            name=self.collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": embedding_model,
                      "format_version": INDEX_FORMAT_VERSION},
            embedding_function=None,  # we always pass our own vectors
        )
        for start in range(0, len(chunks), batch_size):
            part = chunks[start:start + batch_size]
            col.add(
                ids=[c.chunk_id for c in part],
                embeddings=[list(map(float, e)) for e in embeddings[start:start + batch_size]],
                documents=[c.text for c in part],
                metadatas=[c.to_metadata() for c in part],
            )
        return col.count()

    def _collection(self, embedding_model: str | None = None):
        try:
            col = self._client.get_collection(self.collection_name, embedding_function=None)
        except Exception as exc:  # chromadb raises NotFoundError / ValueError by version
            raise IndexNotBuiltError(
                "no index found; run `python rag_pipeline.py ingest` first") from exc
        meta = col.metadata or {}
        if embedding_model and meta.get("embedding_model") != embedding_model:
            raise IndexNotBuiltError(
                f"index was built with {meta.get('embedding_model')!r}, not {embedding_model!r}; "
                "re-run ingest")
        return col

    def count(self) -> int:
        return self._collection().count()

    def query(self, embedding: Sequence[float], role: str, n: int,
              embedding_model: str | None = None) -> list[VectorHit]:
        """Top-n chunks the role may see, by cosine similarity. The filter runs inside Chroma."""
        col = self._collection(embedding_model)
        total = col.count()
        if total == 0 or n <= 0:
            return []
        res = col.query(
            query_embeddings=[list(map(float, embedding))],
            n_results=min(n, total),
            where=build_filter(role),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[VectorHit] = []
        for rank, (text, meta, dist) in enumerate(
                zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1):
            # Defence in depth: never trust a hit whose metadata doesn't grant the role.
            if not meta.get(role_key(role)):
                log.error("vector store returned a chunk outside the role filter; dropped")
                continue
            hits.append(VectorHit(chunk_from_metadata(text, meta), 1.0 - float(dist), rank))
        return hits

    def get_metadata(self, chunk_id: str) -> dict[str, Any] | None:
        """Operator/debug helper: one chunk's stored metadata (no role filter)."""
        res = self._collection().get(ids=[chunk_id], include=["metadatas"])
        return res["metadatas"][0] if res["ids"] else None


# --- Keyword index ----------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
STOPWORDS = frozenset("""
a an and are as at be by can do does for from has have how i in is it its me my of on or
our should the their there this to was we what when where which who why will with you your
""".split())


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stopwords. Keeps '4.2' and "o'brien" as one token."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class KeywordHit:
    chunk: Chunk
    score: float  # raw BM25 score (> 0)
    rank: int     # 1-based


class KeywordIndex:
    """BM25 over chunk `index_text`. Stored as JSON (text + metadata) and re-scored on load,
    so loading the file can never execute code (unlike pickle)."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records
        self._chunks = [chunk_from_metadata(r["text"], r["metadata"]) for r in records]
        self._tokens = [tokenize(index_text(c)) for c in self._chunks]
        self._per_role: dict[str, tuple[list[int], Any]] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    @classmethod
    def from_chunks(cls, chunks: Sequence[Chunk]) -> KeywordIndex:
        _check_unique(chunks)
        return cls([{"text": c.text, "metadata": c.to_metadata()} for c in chunks])

    def save(self, path: Path) -> None:
        """Atomic write: a crash mid-write never leaves a half-written index."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": INDEX_FORMAT_VERSION, "chunks": self._records}
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".bm25-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> KeywordIndex:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise IndexNotBuiltError(
                "no keyword index found; run `python rag_pipeline.py ingest` first") from exc
        if payload.get("format_version") != INDEX_FORMAT_VERSION:
            raise IndexNotBuiltError("keyword index format changed; re-run ingest")
        return cls(payload["chunks"])

    def _bm25_for(self, role: str):
        if role not in self._per_role:
            from rank_bm25 import BM25Okapi

            allowed = [i for i, c in enumerate(self._chunks)
                       if c.to_metadata()[role_key(role)]]
            docs = [self._tokens[i] for i in allowed]
            self._per_role[role] = (allowed, BM25Okapi(docs) if docs else None)
        return self._per_role[role]

    def search(self, query: str, role: str, n: int) -> list[KeywordHit]:
        """Top-n allowed chunks with a BM25 score > 0 (no keyword overlap = no hit)."""
        check_role(role)
        terms = tokenize(query)
        allowed, bm25 = self._bm25_for(role)
        if not terms or bm25 is None or n <= 0:
            return []
        scores = bm25.get_scores(terms)
        order = sorted(range(len(allowed)), key=lambda j: (-scores[j], allowed[j]))
        hits: list[KeywordHit] = []
        for j in order:
            if scores[j] <= 0 or len(hits) >= n:
                break
            hits.append(KeywordHit(self._chunks[allowed[j]], float(scores[j]), len(hits) + 1))
        return hits
