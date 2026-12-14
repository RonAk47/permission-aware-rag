import pytest

from rag.models import (
    CHUNK_ID_RE,
    REFUSAL,
    ROLES,
    TRACE_ID_RE,
    Answer,
    Block,
    Chunk,
    Citation,
    DocMeta,
    make_chunk_id,
    new_trace_id,
)


def _meta(**overrides):
    base = dict(
        doc_id="hr_travel_policy", title="Travel and Expense Policy", department="hr",
        sensitivity="internal", allowed_roles=["employee", "hr_manager"], doc_type="md",
        source_path="data/docs/hr/travel_policy.md",
    )
    base.update(overrides)
    return DocMeta(**base)


def test_trace_id_format_and_uniqueness():
    ids = {new_trace_id() for _ in range(200)}
    assert all(TRACE_ID_RE.match(i) for i in ids)
    assert len(ids) > 190  # 16M space: collisions in 200 draws are very unlikely


def test_chunk_id_format():
    cid = make_chunk_id("hr_travel_policy", 4)
    assert cid == "hr_travel_policy:4"
    assert CHUNK_ID_RE.match(cid)


def test_refusal_is_exact_and_empty():
    a = Answer.refusal("What was Q3 revenue?", "intern", "tr_abc123")
    d = a.to_dict()
    assert d["answer"] == REFUSAL == "I don't have enough information to answer that."
    assert d["citations"] == [] and d["grounded"] is False
    assert a.is_refusal


def test_answer_dict_matches_contract():
    a = Answer(
        "Meal limit?", "employee", "Up to $75 per day [1].",
        [Citation(1, "hr_travel_policy", "Travel and Expense Policy", "hr_travel_policy:4", "...")],
        True, "tr_8f3a21",
    )
    d = a.to_dict()
    assert list(d) == ["question", "user_role", "answer", "citations", "grounded", "trace_id"]
    assert list(d["citations"][0]) == ["ref", "doc_id", "title", "chunk_id", "excerpt"]
    assert not a.is_refusal


@pytest.mark.parametrize(
    "field,value",
    [("department", "marketing"), ("sensitivity", "secret"), ("doc_type", "xlsx"),
     ("allowed_roles", []), ("allowed_roles", ["ceo"])],
)
def test_docmeta_rejects_bad_values(field, value):
    with pytest.raises(ValueError):
        _meta(**{field: value})


def test_heading_block_needs_level():
    with pytest.raises(ValueError):
        Block("heading", "Meals", level=0)


def test_chunk_metadata_has_role_booleans():
    c = Chunk("hr_travel_policy:4", "hr_travel_policy", 4, "text", "Travel Policy > Meals", "text", _meta())
    md = c.to_metadata()
    assert md["role_employee"] is True and md["role_intern"] is False
    assert all(f"role_{r}" in md for r in ROLES)
    # Chroma accepts only scalar metadata values
    assert all(isinstance(v, (str, int, float, bool)) for v in md.values())
