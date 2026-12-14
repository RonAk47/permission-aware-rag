"""Data classes passed between stages: Document -> Chunk -> RetrievedChunk -> Answer, plus Trace."""

from __future__ import annotations

import re
import secrets
from dataclasses import asdict, dataclass, field
from typing import Any

# --- Fixed vocabularies -------------------------------------------------------

# Same sentence for every refusal, so it never hints a restricted doc exists.
REFUSAL = "I don't have enough information to answer that."

ROLES = (
    "intern",
    "employee",
    "engineer",
    "hr_manager",
    "finance_manager",
    "legal_counsel",
    "executive",
)
SENSITIVITIES = ("public", "internal", "confidential", "restricted")
DEPARTMENTS = ("finance", "hr", "engineering", "legal", "executive")
DOC_TYPES = ("pdf", "docx", "md", "txt")
CHUNK_TYPES = ("text", "table")

# Roles that see a doc with no declared access rule (default-deny).
DEFAULT_DENY_ROLES = ("executive",)

TRACE_ID_RE = re.compile(r"^tr_[0-9a-f]{6}$")
CHUNK_ID_RE = re.compile(r"^[a-z0-9_]+:\d+$")


def new_trace_id() -> str:
    """`tr_` + 6 random hex characters, from a cryptographically secure source."""
    return f"tr_{secrets.token_hex(3)}"


def make_chunk_id(doc_id: str, index: int) -> str:
    return f"{doc_id}:{index}"


def role_key(role: str) -> str:
    """Metadata key used for the access filter, e.g. `role_intern`."""
    return f"role_{role}"


def _check(value: str, allowed: tuple[str, ...], name: str) -> None:
    if value not in allowed:
        raise ValueError(f"invalid {name}: {value!r} (allowed: {', '.join(allowed)})")


# --- Ingestion ----------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """A heading, paragraph or table. `level` is the heading depth (0 for non-headings)."""

    kind: str  # "heading" | "paragraph" | "table"
    text: str
    level: int = 0

    def __post_init__(self) -> None:
        _check(self.kind, ("heading", "paragraph", "table"), "block kind")
        if self.kind == "heading" and self.level < 1:
            raise ValueError("a heading block needs level >= 1")


@dataclass
class DocMeta:
    """Document-level metadata, filled from `access_rules.yaml` (or default-deny)."""

    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list[str]
    doc_type: str
    source_path: str
    owner: str = ""
    last_updated: str = ""  # ISO date, e.g. "2026-03-01"
    access_rule_declared: bool = True

    def __post_init__(self) -> None:
        _check(self.department, DEPARTMENTS, "department")
        _check(self.sensitivity, SENSITIVITIES, "sensitivity")
        _check(self.doc_type, DOC_TYPES, "doc_type")
        if not self.allowed_roles:
            raise ValueError(f"{self.doc_id}: allowed_roles must not be empty")
        for role in self.allowed_roles:
            _check(role, ROLES, "role")


@dataclass
class Document:
    meta: DocMeta
    blocks: list[Block] = field(default_factory=list)

    @property
    def doc_id(self) -> str:
        return self.meta.doc_id


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    heading_path: str
    chunk_type: str
    meta: DocMeta

    def __post_init__(self) -> None:
        _check(self.chunk_type, CHUNK_TYPES, "chunk_type")

    def to_metadata(self) -> dict[str, Any]:
        """Flat metadata for ChromaDB (scalars only; roles become booleans)."""
        m = self.meta
        flat: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": m.title,
            "department": m.department,
            "sensitivity": m.sensitivity,
            "allowed_roles": ",".join(m.allowed_roles),  # readable copy; filtering uses role_* keys
            "heading_path": self.heading_path,
            "chunk_type": self.chunk_type,
            "doc_type": m.doc_type,
            "source_path": m.source_path,
            "chunk_index": self.chunk_index,
            "owner": m.owner,
            "last_updated": m.last_updated,
            "access_rule_declared": m.access_rule_declared,
        }
        for role in ROLES:
            flat[role_key(role)] = role in m.allowed_roles
        return flat


# --- Retrieval ----------------------------------------------------------------


@dataclass
class RetrievedChunk:
    """A chunk with the scores from each retrieval leg (kept for traces and evals)."""

    chunk: Chunk
    rrf_score: float = 0.0
    semantic_score: float | None = None  # cosine similarity
    semantic_rank: int | None = None     # 1-based, None if not found by this leg
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None

    def to_trace(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "heading_path": self.chunk.heading_path,
            "rrf_score": self.rrf_score,
            "semantic_score": self.semantic_score,
            "semantic_rank": self.semantic_rank,
            "bm25_score": self.bm25_score,
            "bm25_rank": self.bm25_rank,
            "rerank_score": self.rerank_score,
        }


# --- Answer (the public output contract) --------------------------------------


@dataclass(frozen=True)
class Citation:
    ref: int
    doc_id: str
    title: str
    chunk_id: str
    excerpt: str


@dataclass
class Answer:
    question: str
    user_role: str
    answer: str
    citations: list[Citation]
    grounded: bool
    trace_id: str

    @classmethod
    def refusal(cls, question: str, role: str, trace_id: str) -> Answer:
        """The only way to build a refusal, so every refusal is identical in shape."""
        return cls(question, role, REFUSAL, [], False, trace_id)

    @property
    def is_refusal(self) -> bool:
        return self.answer == REFUSAL and not self.citations and not self.grounded

    def to_dict(self) -> dict[str, Any]:
        """Exactly the keys and order required by the spec."""
        return {
            "question": self.question,
            "user_role": self.user_role,
            "answer": self.answer,
            "citations": [asdict(c) for c in self.citations],
            "grounded": self.grounded,
            "trace_id": self.trace_id,
        }


# --- Tracing ------------------------------------------------------------------


@dataclass
class Trace:
    """One record per `ask()` call. Internal only: never returned to the user."""

    trace_id: str
    question: str
    role: str
    timestamp: str  # ISO-8601 UTC
    filters: dict[str, Any] = field(default_factory=dict)
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    prompt: str = ""
    answer: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    grounded: bool = False
    refusal_reason: str = ""  # internal reason (e.g. "no_relevant_chunks"); never shown to the user
    latencies_ms: dict[str, float] = field(default_factory=dict)
    skipped_stages: list[str] = field(default_factory=list)
    llm: dict[str, Any] = field(default_factory=dict)  # provider, model, token usage
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
