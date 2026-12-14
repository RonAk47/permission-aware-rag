"""Integrity checks for the sample corpus, access rules and canaries (Phase 1)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from rag.models import DEPARTMENTS, DocMeta

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
SOURCES = ROOT / "data" / "sources"
RULES = ROOT / "data" / "access_rules.yaml"
CANARIES = ROOT / "evals" / "canaries.yaml"

# Documents deliberately left out of access_rules.yaml to exercise default-deny.
EXPECTED_UNRULED = {"eng_legacy_billing_notes", "exec_reorg_plan_draft"}


def _doc_files() -> list[Path]:
    return sorted(p for p in DOCS.rglob("*") if p.is_file() and not p.name.startswith("."))


def _rules() -> dict:
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


def _plain_texts() -> dict[str, str]:
    """doc_id -> text, using the markdown source for built PDF/DOCX files."""
    texts = {p.stem: p.read_text(encoding="utf-8") for p in SOURCES.glob("*/*.md")}
    for p in _doc_files():
        if p.suffix in {".md", ".txt"}:
            texts[p.stem] = p.read_text(encoding="utf-8")
    return texts


def test_corpus_size_and_departments():
    files = _doc_files()
    assert len(files) >= 30
    per_dept = Counter(p.parent.name for p in files)
    assert set(per_dept) <= set(DEPARTMENTS)
    assert len(per_dept) >= 4
    assert {p.suffix for p in files} == {".md", ".txt", ".pdf", ".docx"}


def test_doc_ids_unique_and_prefixed_by_department():
    files = _doc_files()
    stems = [p.stem for p in files]
    assert len(stems) == len(set(stems))
    prefix = {"finance": "fin_", "hr": "hr_", "engineering": "eng_",
              "legal": "legal_", "executive": "exec_"}
    for p in files:
        assert p.stem.startswith(prefix[p.parent.name]), p


def test_every_source_is_built():
    for src in SOURCES.glob("*/*.md"):
        built = list((DOCS / src.parent.name).glob(f"{src.stem}.*"))
        assert len(built) == 1 and built[0].suffix in {".pdf", ".docx"}, src


def test_rules_cover_all_docs_except_expected_unruled():
    rules = _rules()
    assert rules["version"] == 1
    ruled = set(rules["documents"])
    on_disk = {p.stem for p in _doc_files()}
    assert ruled <= on_disk, f"rules for missing docs: {ruled - on_disk}"
    assert on_disk - ruled == EXPECTED_UNRULED


@pytest.mark.parametrize("doc_id", sorted(yaml.safe_load(RULES.read_text())["documents"]))
def test_rule_is_valid(doc_id):
    rule = _rules()["documents"][doc_id]
    path = DOCS / rule["path"]
    assert path.is_file() and path.stem == doc_id
    assert path.parent.name == rule["department"]
    # DocMeta.__post_init__ validates department, sensitivity, doc_type and roles.
    DocMeta(
        doc_id=doc_id, title=rule["title"], department=rule["department"],
        sensitivity=rule["sensitivity"], allowed_roles=rule["allowed_roles"],
        doc_type=path.suffix.lstrip("."), source_path=rule["path"],
        owner=rule["owner"], last_updated=rule["last_updated"],
    )
    roles = set(rule["allowed_roles"])
    assert "executive" in roles
    if rule["sensitivity"] in {"confidential", "restricted"}:
        assert "intern" not in roles and "employee" not in roles


def test_canaries_unique_to_their_doc_and_cover_sensitive_docs():
    canaries = yaml.safe_load(CANARIES.read_text(encoding="utf-8"))["canaries"]
    rules = _rules()["documents"]
    sensitive = {d for d, r in rules.items() if r["sensitivity"] in {"confidential", "restricted"}}
    assert sensitive | EXPECTED_UNRULED == set(canaries)

    texts = _plain_texts()
    for doc_id, strings in canaries.items():
        assert strings
        for s in strings:
            holders = {d for d, t in texts.items() if s.lower() in t.lower()}
            assert holders == {doc_id}, f"canary {s!r} found in {holders}"
