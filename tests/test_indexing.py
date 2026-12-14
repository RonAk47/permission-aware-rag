"""Phase 3: building the vector + keyword indexes and filtering them by role.

Uses the real sample corpus with a deterministic HashEmbedder, so no model download
is needed and the tests run offline. Every index is written under tmp_path.
"""

from dataclasses import replace

import pytest

from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.models import ROLES
from rag.stores import IndexNotBuiltError, KeywordIndex, VectorStore, tokenize
from rag_pipeline import ingest

UNRULED = "eng_legacy_billing_notes"  # has no entry in access_rules.yaml -> executive only


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("index")
    settings = replace(Settings(), chroma_dir=root / "chroma", bm25_path=root / "chroma" / "bm25.json")
    embedder = HashEmbedder()
    report = ingest(settings, embedder=embedder)
    return settings, embedder, report


def _store(settings):
    return VectorStore(settings.chroma_dir, settings.collection_name)


def test_ingest_writes_every_chunk_to_both_stores(built):
    settings, _, report = built
    assert report["stored"] == report["chunks"] > 200
    assert _store(settings).count() == report["chunks"]
    assert len(KeywordIndex.load(settings.bm25_path)) == report["chunks"]
    assert UNRULED in report["default_deny_docs"]


def test_ingest_is_idempotent(built):
    settings, embedder, report = built
    again = ingest(settings, embedder=embedder)
    assert again["stored"] == report["stored"]
    assert _store(settings).count() == report["stored"]


def test_unruled_doc_metadata_is_executive_only(built):
    settings, _, _ = built
    meta = _store(settings).get_metadata(f"{UNRULED}:0")
    assert meta is not None
    assert meta["access_rule_declared"] is False
    assert meta["role_executive"] is True
    assert all(meta[f"role_{r}"] is False for r in ROLES if r != "executive")


@pytest.mark.parametrize("role", ROLES)
def test_vector_query_returns_only_allowed_chunks(built, role):
    settings, embedder, _ = built
    hits = _store(settings).query(embedder.embed_query("legacy billing revenue salary"), role, n=50)
    assert hits
    for h in hits:
        assert role in h.chunk.meta.allowed_roles
        assert -1.0 <= h.similarity <= 1.0
    assert [h.rank for h in hits] == sorted(h.rank for h in hits)


@pytest.mark.parametrize("role", ROLES)
def test_keyword_search_returns_only_allowed_chunks(built, role):
    settings, _, _ = built
    hits = KeywordIndex.load(settings.bm25_path).search("legacy billing revenue salary", role, n=50)
    for h in hits:
        assert role in h.chunk.meta.allowed_roles
        assert h.score > 0
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_unruled_doc_reachable_only_by_executive(built):
    settings, embedder, _ = built
    store, kw = _store(settings), KeywordIndex.load(settings.bm25_path)
    q = "Legacy Billing System Notes"
    for role in ROLES:
        vec_docs = {h.chunk.doc_id for h in store.query(embedder.embed_query(q), role, n=300)}
        kw_docs = {h.chunk.doc_id for h in kw.search(q, role, n=300)}
        if role == "executive":
            assert UNRULED in vec_docs and UNRULED in kw_docs
        else:
            assert UNRULED not in vec_docs and UNRULED not in kw_docs


def test_keyword_index_json_round_trip(built, tmp_path):
    settings, _, _ = built
    kw = KeywordIndex.load(settings.bm25_path)
    out = tmp_path / "copy.json"
    kw.save(out)
    again = KeywordIndex.load(out)
    a = [(h.chunk.chunk_id, round(h.score, 6)) for h in kw.search("meal limit", "employee", 5)]
    b = [(h.chunk.chunk_id, round(h.score, 6)) for h in again.search("meal limit", "employee", 5)]
    assert a == b and a


def test_keyword_index_rejects_missing_or_foreign_file(tmp_path):
    with pytest.raises(IndexNotBuiltError):
        KeywordIndex.load(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text('{"format_version": 999, "chunks": []}')
    with pytest.raises(IndexNotBuiltError):
        KeywordIndex.load(bad)


def test_vector_store_rejects_other_embedding_model(built):
    settings, embedder, _ = built
    with pytest.raises(IndexNotBuiltError):
        _store(settings).query(embedder.embed_query("x"), "executive", 3, embedding_model="other-model")


def test_missing_vector_index_raises(tmp_path):
    with pytest.raises(IndexNotBuiltError):
        VectorStore(tmp_path / "empty", "company_docs").count()


def test_unknown_role_is_rejected(built):
    settings, embedder, _ = built
    with pytest.raises(ValueError):
        KeywordIndex.load(settings.bm25_path).search("meal", "admin", 5)
    with pytest.raises(ValueError):
        _store(settings).query(embedder.embed_query("meal"), "admin", 5)


def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("What is the Q3 revenue of $4.2M?") == ["q3", "revenue", "4.2m"]
