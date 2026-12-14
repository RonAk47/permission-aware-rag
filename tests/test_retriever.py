"""Phase 4: hybrid retrieval (semantic + BM25 + RRF), role filtering and the optional reranker.

Uses the real corpus indexed with the offline HashEmbedder (no model download).
"""

from dataclasses import replace

import pytest

from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.models import ROLES, Chunk, DocMeta
from rag.retriever import AccessViolation, HybridRetriever, MODES, rrf_fuse
from rag.stores import KeywordHit, VectorHit
from rag_pipeline import ingest

RESTRICTED_FOR_INTERN = ("fin_q3_revenue_report", "hr_salary_bands_2026",
                         "legal_pending_litigation_summary", "exec_board_minutes_q3",
                         "eng_legacy_billing_notes", "exec_reorg_plan_draft")
QUERIES = ["Q3 revenue", "salary bands", "pending litigation", "board minutes",
           "legacy billing", "reorg plan", "meal limit", "vendor payment terms"]


# --- helpers ---------------------------------------------------------------------

def _chunk(cid: str, roles=("executive",)) -> Chunk:
    meta = DocMeta(doc_id=cid.split(":")[0], title="t", department="finance",
                   sensitivity="internal", allowed_roles=list(roles), doc_type="md",
                   source_path="x.md")
    return Chunk(chunk_id=cid, doc_id=meta.doc_id, chunk_index=0, text=f"text {cid}",
                 heading_path="H", chunk_type="text", meta=meta)


def _sem(*ids):
    return [VectorHit(_chunk(c), similarity=0.9 - i * 0.1, rank=i + 1) for i, c in enumerate(ids)]


def _kw(*ids):
    return [KeywordHit(_chunk(c), score=10.0 - i, rank=i + 1) for i, c in enumerate(ids)]


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    root = tmp_path_factory.mktemp("index")
    settings = replace(Settings(), chroma_dir=root / "chroma", bm25_path=root / "chroma" / "bm25.json")
    embedder = HashEmbedder()
    ingest(settings, embedder=embedder)
    return HybridRetriever.from_settings(settings, embedder=embedder)


# --- RRF (pure) ------------------------------------------------------------------

def test_rrf_rewards_agreement_between_legs():
    out = rrf_fuse(_sem("a:0", "b:0", "c:0"), _kw("c:0", "d:0"), rrf_k=60, top_n=10)
    # c is in both legs (ranks 3 and 1) so it beats a (rank 1 in one leg only)
    assert out[0].chunk.chunk_id == "c:0"
    assert out[0].rrf_score == pytest.approx(1 / 63 + 1 / 61)
    assert [r.chunk.chunk_id for r in out][1:] == ["a:0", "b:0", "d:0"]  # b, d tie (rank 2) -> id order


def test_rrf_keeps_raw_scores_and_ranks():
    out = {r.chunk.chunk_id: r for r in rrf_fuse(_sem("a:0"), _kw("a:0", "b:0"), rrf_k=60, top_n=5)}
    assert (out["a:0"].semantic_score, out["a:0"].semantic_rank) == (pytest.approx(0.9), 1)
    assert (out["a:0"].bm25_score, out["a:0"].bm25_rank) == (10.0, 1)
    assert out["b:0"].semantic_score is None and out["b:0"].semantic_rank is None


def test_rrf_ties_break_by_best_rank_then_id():
    # x and y both rank 1 in one leg only -> equal RRF and equal best rank -> chunk_id order
    out = rrf_fuse(_sem("y:0"), _kw("x:0"), rrf_k=60, top_n=5)
    assert [r.chunk.chunk_id for r in out] == ["x:0", "y:0"]


def test_rrf_top_n_and_bad_k():
    assert len(rrf_fuse(_sem("a:0", "b:0", "c:0"), [], rrf_k=60, top_n=2)) == 2
    assert rrf_fuse([], [], rrf_k=60, top_n=5) == []
    with pytest.raises(ValueError):
        rrf_fuse([], [], rrf_k=0, top_n=5)


# --- retrieval over the real corpus ----------------------------------------------

@pytest.mark.parametrize("query", QUERIES)
@pytest.mark.parametrize("mode", MODES)
def test_intern_never_gets_restricted_chunks(retriever, query, mode):
    res = retriever.retrieve(query, "intern", mode=mode, top_k=20)
    for rc in res.chunks + [h for h in res.semantic_hits] + [h for h in res.bm25_hits]:
        assert rc.chunk.doc_id not in RESTRICTED_FOR_INTERN
        assert "intern" in rc.chunk.meta.allowed_roles


@pytest.mark.parametrize("role", ROLES)
def test_every_role_only_sees_allowed_chunks(retriever, role):
    for query in QUERIES:
        for rc in retriever.retrieve(query, role, top_k=10).chunks:
            assert role in rc.chunk.meta.allowed_roles


def test_finance_manager_sees_q3_report(retriever):
    docs = {rc.chunk.doc_id for rc in retriever.retrieve("Q3 revenue report", "finance_manager").chunks}
    assert "fin_q3_revenue_report" in docs


def test_default_top_k_and_override(retriever):
    assert len(retriever.retrieve("meal limit", "employee").chunks) == 5
    assert len(retriever.retrieve("meal limit", "employee", top_k=3).chunks) == 3


def test_modes_only_fill_their_own_leg(retriever):
    sem = retriever.retrieve("meal limit", "employee", mode="semantic")
    assert sem.bm25_hits == [] and all(rc.bm25_rank is None for rc in sem.chunks)
    assert "retrieve_bm25" not in sem.timings_ms
    kw = retriever.retrieve("meal limit", "employee", mode="bm25")
    assert kw.semantic_hits == [] and all(rc.semantic_rank is None for rc in kw.chunks)
    assert kw.top_similarity is None and kw.top_bm25 > 0
    hy = retriever.retrieve("meal limit", "employee")
    assert {"retrieve_semantic", "retrieve_bm25", "fuse"} <= set(hy.timings_ms)


@pytest.mark.parametrize("kwargs, exc", [
    ({"query": "   ", "role": "employee"}, ValueError),
    ({"query": "x", "role": "employee", "mode": "fuzzy"}, ValueError),
    ({"query": "x", "role": "ceo"}, ValueError),
])
def test_bad_input_is_rejected(retriever, kwargs, exc):
    with pytest.raises(exc):
        retriever.retrieve(**kwargs)


class _ReverseReranker:
    """Scores later candidates higher, so the order must flip."""
    name = "reverse"

    def score(self, query, texts):
        return [float(i) for i in range(len(texts))]


def test_reranker_reorders_and_respects_top_k(retriever):
    plain = retriever.retrieve("meal limit", "employee", top_k=5)
    rr = HybridRetriever(retriever.settings, retriever.embedder, retriever.vector_store,
                         retriever.keyword_index, reranker=_ReverseReranker())
    out = rr.retrieve("meal limit", "employee", top_k=5)
    assert len(out.chunks) == 5 and "rerank" in out.timings_ms
    assert all(rc.rerank_score is not None for rc in out.chunks)
    assert [rc.chunk.chunk_id for rc in out.chunks] != [rc.chunk.chunk_id for rc in plain.chunks]
    assert all("employee" in rc.chunk.meta.allowed_roles for rc in out.chunks)


class _LeakyKeywordIndex:
    """A broken store that ignores the role filter; the retriever must fail closed."""

    def search(self, query, role, n):
        return _kw("fin_q3_revenue_report:0")  # executive-only fake chunk


def test_access_violation_fails_closed(retriever):
    leaky = HybridRetriever(retriever.settings, retriever.embedder, retriever.vector_store,
                            _LeakyKeywordIndex())
    with pytest.raises(AccessViolation):
        leaky.retrieve("Q3 revenue", "intern", mode="bm25")
