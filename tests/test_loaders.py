"""Loaders + access rules: parsing per format, PDF/DOCX fidelity, default-deny metadata."""

import re
from pathlib import Path

import pytest

from rag.access import AccessRules, AccessRulesError, build_filter, check_role
from rag.loaders import (iter_doc_files, load_corpus, load_document, parse_file,
                         parse_markdown, parse_txt, table_to_markdown)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
SOURCES = ROOT / "data" / "sources"
RULES = ROOT / "data" / "access_rules.yaml"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _blocks_norm(blocks) -> list[tuple[str, str]]:
    return [(b.kind, _norm(b.text)) for b in blocks]


@pytest.fixture(scope="module")
def rules() -> AccessRules:
    return AccessRules.load(RULES)


# --- format parsers --------------------------------------------------------


def test_parse_markdown_headings_paragraphs_tables():
    md = "# Title\n\nIntro line one\ncontinues here.\n\n## Part\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n- item one\n- item two\n"
    blocks = parse_markdown(md)
    kinds = [b.kind for b in blocks]
    assert kinds[0] == "heading" and blocks[0].level == 1 and blocks[0].text == "Title"
    assert ("heading", "Part") in [(b.kind, b.text) for b in blocks]
    table = next(b for b in blocks if b.kind == "table")
    assert "| A | B |" in table.text and "| 1 | 2 |" in table.text
    assert any("Intro line one continues here." == _norm(b.text) for b in blocks)
    assert any("item one" in b.text and "item two" in b.text for b in blocks if b.kind == "paragraph")


def test_parse_txt_detects_headings():
    blocks = parse_txt("ONBOARDING NOTES\n\nFirst paragraph of text that is a sentence.\n")
    assert blocks[0].kind == "heading"
    assert any(b.kind == "paragraph" for b in blocks)


def test_table_to_markdown_shape():
    md = table_to_markdown([["Role", "Limit"], ["Intern", "$50"]])
    lines = md.splitlines()
    assert lines[0] == "| Role | Limit |" and lines[2] == "| Intern | $50 |"
    assert set(lines[1].replace("|", "").replace(" ", "")) == {"-"}


def test_parse_file_rejects_unknown_suffix(tmp_path):
    p = tmp_path / "x.exe"
    p.write_bytes(b"\x00")
    with pytest.raises(ValueError):
        parse_file(p)


def test_docx_roundtrip(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("Doc Title", level=1)
    d.add_paragraph("A body paragraph.")
    t = d.add_table(rows=2, cols=2)
    for r, row in enumerate([["K", "V"], ["a", "1"]]):
        for c, val in enumerate(row):
            t.cell(r, c).text = val
    path = tmp_path / "sample.docx"
    d.save(path)
    blocks = parse_file(path)
    assert ("heading", "Doc Title") in [(b.kind, b.text) for b in blocks]
    assert any(b.kind == "paragraph" and b.text == "A body paragraph." for b in blocks)
    assert any(b.kind == "table" and "| a | 1 |" in b.text for b in blocks)


# --- fidelity: every built PDF/DOCX parses like its markdown source -------


_BINARY = sorted(p for p in DOCS.rglob("*") if p.suffix in (".pdf", ".docx"))


def test_there_are_binary_docs():
    assert len(_BINARY) >= 10


@pytest.mark.parametrize("path", _BINARY, ids=lambda p: p.name)
def test_binary_doc_matches_source(path):
    source = SOURCES / path.parent.name / f"{path.stem}.md"
    assert source.exists(), f"no markdown source for {path.name}"
    expected = _blocks_norm(parse_markdown(source.read_text(encoding="utf-8")))
    assert _blocks_norm(parse_file(path)) == expected


# --- corpus + access metadata ----------------------------------------------


def test_load_corpus_attaches_rule_metadata(rules):
    docs = load_corpus(DOCS, rules)
    assert len(docs) >= 30
    by_id = {d.doc_id: d for d in docs}
    for doc_id, d in by_id.items():
        assert d.blocks, f"{doc_id} parsed to nothing"
        if rules.has_rule(doc_id):
            assert d.meta.allowed_roles == rules.allowed_roles(doc_id)
            assert d.meta.access_rule_declared


def test_unruled_doc_is_default_deny(tmp_path, rules, caplog):
    folder = tmp_path / "finance"
    folder.mkdir()
    p = folder / "fin_unlisted_memo.md"
    p.write_text("# Unlisted Memo\n\nSomething nobody declared.\n", encoding="utf-8")
    doc = load_document(p, rules, tmp_path)
    assert doc.meta.allowed_roles == ["executive"]
    assert doc.meta.sensitivity == "restricted"
    assert doc.meta.access_rule_declared is False
    assert doc.meta.department == "finance"
    assert doc.meta.title == "Unlisted Memo"
    assert "default-deny" in caplog.text


def test_iter_doc_files_skips_dotfiles_and_symlinks(tmp_path):
    (tmp_path / "a.md").write_text("# A\n", encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("# H\n", encoding="utf-8")
    outside = tmp_path.parent / f"{tmp_path.name}_outside.md"
    outside.write_text("# O\n", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(outside)
    assert [p.name for p in iter_doc_files(tmp_path)] == ["a.md"]


def test_duplicate_stems_rejected(tmp_path, rules):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    (tmp_path / "x" / "dup.md").write_text("# D\n", encoding="utf-8")
    (tmp_path / "y" / "dup.txt").write_text("D\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_corpus(tmp_path, rules)


def test_check_role_and_filter():
    assert build_filter("intern") == {"role_intern": True}
    assert check_role("executive") == "executive"
    with pytest.raises(ValueError):
        build_filter("admin")


def test_can_see(rules):
    assert rules.can_see("executive", "eng_legacy_billing_notes")
    assert not rules.can_see("engineer", "eng_legacy_billing_notes")


@pytest.mark.parametrize("content", [
    "- just a list\n",
    "documents: [1, 2]\n",
    "documents:\n  d1:\n    allowed_roles: [superuser]\n",
    "documents:\n  d1:\n    allowed_roles: []\n",
    "documents: {d1: !!python/object/apply:os.system ['true']}\n",
])
def test_bad_rules_rejected(tmp_path, content):
    p = tmp_path / "rules.yaml"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(AccessRulesError):
        AccessRules.load(p)


def test_missing_rules_file(tmp_path):
    with pytest.raises(AccessRulesError):
        AccessRules.load(tmp_path / "nope.yaml")
