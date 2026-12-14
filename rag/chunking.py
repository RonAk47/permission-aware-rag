"""Split documents into chunks.

chunk_structured (default): one chunk per heading section, tables kept whole, tiny
sections merged, big ones split on paragraphs/sentences.
chunk_fixed: plain fixed-size windows with overlap, used as the notebook baseline.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from rag.models import Block, Chunk, Document, make_chunk_id

PATH_SEP = " > "

# Char budgets, ~50-300 tokens (MiniLM reads up to 256 word pieces).
MIN_CHARS = 60    # a section shorter than this is merged with a sibling (see _merge_path)
MAX_CHARS = 1200  # a section longer than this is split
FIXED_SIZE = 800
FIXED_OVERLAP = 100

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def index_text(chunk: Chunk) -> str:
    """Text that gets embedded / BM25-indexed: the heading path gives the chunk its context."""
    return f"{chunk.heading_path}\n{chunk.text}" if chunk.heading_path else chunk.text


# --- Structure-aware ----------------------------------------------------------


@dataclass
class _Section:
    path: list[str]
    parts: list[str]
    kind: str = "text"  # "text" | "table"

    @property
    def text(self) -> str:
        return "\n\n".join(self.parts)


def _common_prefix(a: list[str], b: list[str]) -> list[str]:
    out = []
    for x, y in zip(a, b):
        if x != y:
            break
        out.append(x)
    return out


def _sections(blocks: Iterable[Block]) -> list[_Section]:
    """Group blocks under their heading path. Each table becomes its own section."""
    stack: list[tuple[int, str]] = []  # (level, heading text)
    sections: list[_Section] = []
    current: _Section | None = None

    def path() -> list[str]:
        return [text for _, text in stack]

    for block in blocks:
        if block.kind == "heading":
            current = None
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text.strip()))
        elif block.kind == "table":
            sections.append(_Section(path(), [block.text], kind="table"))
            current = None
        else:
            text = block.text.strip()
            if not text:
                continue
            if current is None:
                current = _Section(path(), [])
                sections.append(current)
            current.parts.append(text)
    return sections


def _merge_path(a: _Section, b: _Section) -> list[str] | None:
    """Shared heading path if a and b can merge, else None.
    Only siblings or parent/child under a common sub-heading merge, never at title level.
    """
    common = _common_prefix(a.path, b.path)
    if len(common) < 2 or len(common) < max(len(a.path), len(b.path)) - 1:
        return None
    return common


def _merge_tiny(sections: list[_Section], min_chars: int, max_chars: int) -> list[_Section]:
    """Fold short text sections into the next one when it fits. Tables never merge."""
    out: list[_Section] = []
    pending: _Section | None = None
    for sec in sections:
        if sec.kind == "table":
            if pending:
                out.append(pending)
                pending = None
            out.append(sec)
            continue
        if pending is not None:
            common = _merge_path(pending, sec)
            merged_parts = _label(pending, common or []) + _label(sec, common or [])
            if common and len("\n\n".join(merged_parts)) <= max_chars:
                sec = _Section(common, merged_parts)
            else:
                out.append(pending)
            pending = None
        if len(sec.text) < min_chars:
            pending = sec
        else:
            out.append(sec)
    if pending is not None:
        # A tiny last section joins the previous text chunk of the same parent when it fits.
        prev = out[-1] if out else None
        common = _merge_path(prev, pending) if prev and prev.kind == "text" else None
        if prev is not None and common and len(prev.text) + len(pending.text) + 2 <= max_chars:
            out[-1] = _Section(common, _label(prev, common) + _label(pending, common))
        else:
            out.append(pending)
    return out


def _label(sec: _Section, common: list[str]) -> list[str]:
    """Prefix a section's first part with the heading names that the merged path drops."""
    extra = sec.path[len(common):]
    if not extra or not sec.parts:
        return list(sec.parts)
    return [f"{PATH_SEP.join(extra)}: {sec.parts[0]}", *sec.parts[1:]]


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split on paragraph boundaries, then sentences, then (last resort) words."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    for para in text.split("\n\n"):
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        units = _SENTENCE_END.split(para) if "\n" not in para else para.split("\n")
        for unit in units:
            while len(unit) > max_chars:  # a single huge sentence
                cut = unit.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                pieces.append(unit[:cut])
                unit = unit[cut:].lstrip()
            if unit:
                pieces.append(unit)
    # Greedily pack the pieces back up to max_chars.
    out: list[str] = []
    buf = ""
    for piece in pieces:
        candidate = f"{buf}\n\n{piece}" if buf else piece
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            out.append(buf)
            buf = piece
    if buf:
        out.append(buf)
    return out


def chunk_structured(doc: Document, *, min_chars: int = MIN_CHARS,
                     max_chars: int = MAX_CHARS) -> list[Chunk]:
    if not 0 <= min_chars < max_chars:
        raise ValueError("need 0 <= min_chars < max_chars")
    chunks: list[Chunk] = []
    for sec in _merge_tiny(_sections(doc.blocks), min_chars, max_chars):
        path = PATH_SEP.join(sec.path)
        texts = [sec.text] if sec.kind == "table" else _split_long(sec.text, max_chars)
        for text in texts:
            idx = len(chunks)
            chunks.append(Chunk(make_chunk_id(doc.doc_id, idx), doc.doc_id, idx, text,
                                path, sec.kind, doc.meta))
    return chunks


# --- Fixed-size baseline --------------------------------------------------------


def chunk_fixed(doc: Document, *, size: int = FIXED_SIZE,
                overlap: int = FIXED_OVERLAP) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    text = "\n".join(b.text.strip() for b in doc.blocks if b.text.strip())
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # end on whitespace so words are not cut
            space = text.rfind(" ", start + size // 2, end)
            end = space if space > 0 else end
        piece = text[start:end].strip()
        if piece:
            idx = len(chunks)
            chunks.append(Chunk(make_chunk_id(doc.doc_id, idx), doc.doc_id, idx, piece,
                                "", "text", doc.meta))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


CHUNKERS = {"structured": chunk_structured, "fixed": chunk_fixed}


def chunk_corpus(docs: Iterable[Document], strategy: str = "structured") -> list[Chunk]:
    try:
        chunker = CHUNKERS[strategy]
    except KeyError:
        raise ValueError(f"unknown chunking strategy {strategy!r} "
                         f"(choose from {', '.join(CHUNKERS)})") from None
    return [c for doc in docs for c in chunker(doc)]
