"""Chunking: heading paths, whole tables, size limits, merge rules, fixed baseline, CLI."""

from pathlib import Path

import pytest

import rag_pipeline
from rag.access import AccessRules
from rag.chunking import (MAX_CHARS, PATH_SEP, chunk_corpus, chunk_fixed, chunk_structured,
                          index_text)
from rag.loaders import load_corpus
from rag.models import CHUNK_ID_RE, Block, DocMeta, Document

ROOT = Path(__file__).resolve().parents[1]


def _doc(blocks: list[Block], doc_id: str = "fin_test_doc") -> Document:
    meta = DocMeta(doc_id=doc_id, title="T", department="finance", sensitivity="internal",
                   allowed_roles=["employee", "executive"], doc_type="md", source_path="x.md")
    return Document(meta=meta, blocks=blocks)


def H(text: str, level: int) -> Block:
    return Block("heading", text, level)


def P(text: str) -> Block:
    return Block("paragraph", text)


LONG = "This sentence is padding that makes a section comfortably long. " * 3


@pytest.fixture(scope="module")
def corpus():
    rules = AccessRules.load(ROOT / "data" / "access_rules.yaml")
    return load_corpus(ROOT / "data" / "docs", rules)


# --- structure-aware -------------------------------------------------------


def test_heading_path_tracks_nesting_and_pops():
    doc = _doc([H("Policy", 1), H("1. A", 2), H("1.1 Deep", 3), P(LONG),
                H("2. B", 2), P(LONG)])
    paths = [c.heading_path for c in chunk_structured(doc)]
    assert paths == [PATH_SEP.join(["Policy", "1. A", "1.1 Deep"]),
                     PATH_SEP.join(["Policy", "2. B"])]


def test_real_doc_heading_path_and_table(corpus):
    doc = next(d for d in corpus if d.doc_id == "fin_travel_expense_policy")
    chunks = chunk_structured(doc)
    target = "Travel and Expense Policy > 3. Meals > 3.1 Daily Meal Limits"
    tables = [c for c in chunks if c.chunk_type == "table" and c.heading_path == target]
    assert len(tables) == 1
    assert tables[0].text.startswith("|") and tables[0].text.count("\n") >= 2


def test_tables_kept_whole_even_when_huge():
    rows = "\n".join(f"| row {i} | {'x' * 40} |" for i in range(60))
    table = "| A | B |\n|---|---|\n" + rows
    assert len(table) > MAX_CHARS
    doc = _doc([H("T", 1), H("1. Data", 2), Block("table", table), P(LONG)])
    chunks = chunk_structured(doc)
    t = [c for c in chunks if c.chunk_type == "table"]
    assert len(t) == 1 and t[0].text == table
    assert all(c.chunk_type == "text" for c in chunks if c is not t[0])


def test_every_corpus_table_block_is_one_chunk(corpus):
    for doc in corpus:
        tables = [b.text for b in doc.blocks if b.kind == "table"]
        chunk_tables = [c.text for c in chunk_structured(doc) if c.chunk_type == "table"]
        assert chunk_tables == tables, doc.doc_id


def test_long_section_split_within_limit():
    para = " ".join(f"Sentence number {i} says something useful." for i in range(200))
    doc = _doc([H("T", 1), H("1. Big", 2), P(para)])
    chunks = chunk_structured(doc, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.heading_path == "T > 1. Big" for c in chunks)
    # Nothing lost: every sentence survives the split.
    joined = " ".join(c.text for c in chunks)
    assert "Sentence number 0 " in joined and "Sentence number 199 " in joined


def test_tiny_siblings_merge_with_labels():
    doc = _doc([H("T", 1), H("2. Booking", 2), H("2.1 Air", 3), P("Economy only."),
                H("2.2 Hotels", 3), P(LONG)])
    chunks = chunk_structured(doc)
    assert len(chunks) == 1
    assert chunks[0].heading_path == "T > 2. Booking"
    assert chunks[0].text.startswith("2.1 Air: Economy only.")
    assert "2.2 Hotels: " in chunks[0].text


def test_tiny_sections_never_merge_up_to_title():
    doc = _doc([H("T", 1), H("1. A", 2), P("Short."), H("2. B", 2), P(LONG)])
    chunks = chunk_structured(doc)
    assert [c.heading_path for c in chunks] == ["T > 1. A", "T > 2. B"]
    assert all(c.heading_path != "T" for c in chunks)


def test_ids_sequential_and_valid(corpus):
    for doc in corpus:
        chunks = chunk_structured(doc)
        assert chunks, doc.doc_id
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        for c in chunks:
            assert CHUNK_ID_RE.match(c.chunk_id) and c.chunk_id == f"{doc.doc_id}:{c.chunk_index}"
            assert c.meta is doc.meta


def test_no_text_lost(corpus):
    """Every paragraph's words appear in some chunk (labels may add words, never drop them)."""
    for doc in corpus:
        chunk_words = set(" ".join(c.text for c in chunk_structured(doc)).split())
        for b in doc.blocks:
            if b.kind == "paragraph":
                assert set(b.text.split()) <= chunk_words, doc.doc_id


def test_index_text_prefixes_heading_path():
    doc = _doc([H("T", 1), H("1. A", 2), P(LONG)])
    c = chunk_structured(doc)[0]
    assert index_text(c) == f"T > 1. A\n{c.text}"


def test_bad_limits_rejected():
    with pytest.raises(ValueError):
        chunk_structured(_doc([P(LONG)]), min_chars=500, max_chars=100)


# --- fixed-size baseline -----------------------------------------------------


def test_fixed_respects_size_and_overlap():
    text = " ".join(f"w{i:04d}" for i in range(1000))  # ~6000 chars
    chunks = chunk_fixed(_doc([P(text)]), size=500, overlap=100)
    assert len(chunks) > 10
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(c.heading_path == "" and c.chunk_type == "text" for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert a.text.split()[-1] in b.text  # consecutive windows overlap
    assert chunks[-1].text.endswith("w0999")


def test_fixed_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_fixed(_doc([P(LONG)]), size=100, overlap=100)


def test_chunk_corpus_strategies(corpus):
    structured = chunk_corpus(corpus, "structured")
    fixed = chunk_corpus(corpus, "fixed")
    assert len(structured) > len(fixed) > 0
    assert any(c.chunk_type == "table" for c in structured)
    with pytest.raises(ValueError, match="unknown chunking strategy"):
        chunk_corpus(corpus, "semantic")


# --- CLI -------------------------------------------------------------------


def test_cli_chunk_preview(capsys, clean_env):
    rc = rag_pipeline.main(["chunk", "--preview", "--doc", "fin_travel_expense_policy"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[fin_travel_expense_policy:0]" in out
    assert "3.1 Daily Meal Limits" in out


def test_cli_chunk_unknown_doc(capsys, clean_env):
    assert rag_pipeline.main(["chunk", "--doc", "no_such_doc"]) == 1
