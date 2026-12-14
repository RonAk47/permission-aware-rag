"""Load PDF, DOCX, Markdown and TXT files into a flat list of blocks.

Tables become one markdown block so they never get split.
PDF: text-based only (no OCR); heading levels come from font size.
DOCX: Title / Heading N styles are headings, List styles are bullets.
TXT: blocks split on blank lines; a short line with no full stop starts a section.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

from .access import AccessRules
from .models import Block, Document

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".pdf", ".docx", ".md", ".txt")


# --------------------------------------------------------------------------- helpers
def table_to_markdown(rows: list[list[str]]) -> str:
    """Rows of cells -> markdown table text (first row is the header)."""
    rows = [[" ".join(c.split()).replace("|", "/") for c in r] for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _flush_para(buf: list[str], blocks: list[Block], sep: str = " ") -> None:
    text = sep.join(s.strip() for s in buf if s.strip())
    if text:
        blocks.append(Block("paragraph", text))
    buf.clear()


# --------------------------------------------------------------------------- markdown
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def _split_md_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_markdown(text: str) -> list[Block]:
    blocks: list[Block] = []
    para: list[str] = []
    bullets: list[str] = []
    lines = text.splitlines()
    i = 0

    def flush() -> None:
        _flush_para(para, blocks)
        _flush_para(bullets, blocks, sep="\n")

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        m = _MD_HEADING.match(stripped)
        if m:
            flush()
            blocks.append(Block("heading", m.group(2).strip(), min(len(m.group(1)), 6)))
        elif (stripped.startswith("|") and i + 1 < len(lines)
              and _MD_TABLE_SEP.match(lines[i + 1].strip())):
            flush()
            rows = [_split_md_row(stripped)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_md_row(lines[i]))
                i += 1
            blocks.append(Block("table", table_to_markdown(rows)))
            continue
        elif _BULLET.match(line):
            _flush_para(para, blocks)
            bullets.append("- " + _BULLET.sub("", line, count=1).strip())
        elif not stripped:
            flush()
        elif bullets and line[:1].isspace():  # wrapped bullet continuation
            bullets[-1] += " " + stripped
        else:
            _flush_para(bullets, blocks, sep="\n")
            para.append(stripped)
        i += 1
    flush()
    return blocks


# --------------------------------------------------------------------------- txt
_TXT_HEADING_MAX = 60


def _looks_like_txt_heading(line: str) -> bool:
    line = line.strip()
    return 0 < len(line) <= _TXT_HEADING_MAX and not line.endswith((".", ",", ";", ":"))


def parse_txt(text: str) -> list[Block]:
    blocks: list[Block] = []
    raw_blocks = [b for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if b.strip()]
    for n, raw in enumerate(raw_blocks):
        lines = [ln.rstrip() for ln in raw.strip().split("\n")]
        if n == 0 and len(lines) == 1 and _looks_like_txt_heading(lines[0]):
            blocks.append(Block("heading", lines[0].strip(), 1))
            continue
        if len(lines) > 1 and _looks_like_txt_heading(lines[0]):
            blocks.append(Block("heading", lines[0].strip(), 2))
            lines = lines[1:]
        if all(_BULLET.match(ln) for ln in lines):
            blocks.append(Block("paragraph", "\n".join("- " + _BULLET.sub("", ln, count=1).strip() for ln in lines)))
        else:
            blocks.append(Block("paragraph", " ".join(ln.strip() for ln in lines)))
    return blocks


# --------------------------------------------------------------------------- docx
def parse_docx(path: Path) -> list[Block]:
    import docx  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[Block] = []
    bullets: list[str] = []
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "tbl":
            _flush_para(bullets, blocks, sep="\n")
            table = Table(child, document)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            md = table_to_markdown(rows)
            if md:
                blocks.append(Block("table", md))
            continue
        if tag != "p":
            continue
        para = Paragraph(child, document)
        text = " ".join(para.text.split())
        if not text:
            continue
        style = (para.style.name if para.style is not None else "") or ""
        level = 0
        if style == "Title":
            level = 1
        elif m := re.match(r"Heading (\d)", style):
            level = int(m.group(1))
        if level:
            _flush_para(bullets, blocks, sep="\n")
            blocks.append(Block("heading", text, level))
        elif style.startswith("List"):
            bullets.append("- " + text)
        else:
            _flush_para(bullets, blocks, sep="\n")
            blocks.append(Block("paragraph", text))
    _flush_para(bullets, blocks, sep="\n")
    return blocks


# --------------------------------------------------------------------------- pdf
_PDF_Y_TOL = 1.0     # runs within this many points share a line
_PDF_X_TOL = 3.0     # x tolerance when matching a table column
_PARA_GAP = 1.3      # line gap > 1.3 * body size starts a new paragraph


def _pdf_lines(path: Path) -> list[dict]:
    """All text lines, top-to-bottom per page: {page, y, size, bold, runs:[(x, text)]}."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    lines: list[dict] = []
    for page_no, page in enumerate(reader.pages):
        runs: list[tuple[float, float, float, str, str]] = []

        def visit(text, cm, tm, font_dict, font_size, _runs=runs):
            if not text or not text.strip():
                return
            font = str(font_dict.get("/BaseFont", "")) if font_dict else ""
            scale = abs(tm[3] * cm[3]) or 1.0
            _runs.append((tm[5] + cm[5], tm[4] + cm[4], round(font_size * scale, 1), font, text.strip()))

        page.extract_text(visitor_text=visit)
        by_y: dict[float, list] = defaultdict(list)
        for y, x, size, font, text in runs:
            key = next((k for k in by_y if abs(k - y) <= _PDF_Y_TOL), y)
            by_y[key].append((x, size, font, text))
        for y in sorted(by_y, reverse=True):
            parts = sorted(by_y[y])
            sizes = Counter(p[1] for p in parts)
            lines.append({
                "page": page_no, "y": y, "size": sizes.most_common(1)[0][0],
                "bold": all("Bold" in p[2] for p in parts),
                "runs": [(p[0], p[3]) for p in parts],
            })
    return lines


def parse_pdf(path: Path) -> list[Block]:
    lines = _pdf_lines(path)
    if not lines:
        return []
    weights = Counter()
    for ln in lines:
        weights[ln["size"]] += sum(len(t) for _, t in ln["runs"])
    body = weights.most_common(1)[0][0]
    heading_sizes = sorted({ln["size"] for ln in lines if ln["size"] > body + 0.5}, reverse=True)
    level_of = {s: min(i + 1, 3) for i, s in enumerate(heading_sizes)}
    body_x = Counter(round(ln["runs"][0][0]) for ln in lines
                     if ln["size"] == body and len(ln["runs"]) == 1).most_common(1)
    body_x = body_x[0][0] if body_x else None

    blocks: list[Block] = []
    para: list[str] = []
    table: list[list[str]] | None = None
    cols: list[float] = []
    prev: dict | None = None

    def flush_table() -> None:
        nonlocal table, cols
        if table:
            blocks.append(Block("table", table_to_markdown(table)))
        table, cols = None, []

    for ln in lines:
        runs = ln["runs"]
        text = " ".join(t for _, t in runs)
        if ln["size"] in level_of:
            _flush_para(para, blocks)
            flush_table()
            # A heading wrapped over two lines continues the previous heading block.
            if (prev is not None and prev["size"] == ln["size"] and blocks
                    and blocks[-1].kind == "heading" and prev["page"] == ln["page"]):
                last = blocks.pop()
                blocks.append(Block("heading", f"{last.text} {text}", last.level))
            else:
                blocks.append(Block("heading", text, level_of[ln["size"]]))
        elif len(runs) >= 2:  # table row: several cells on one line
            _flush_para(para, blocks)
            if table is None:
                table, cols = [], [x for x, _ in runs]
            row = [""] * len(cols)
            for x, t in runs:
                idx = min(range(len(cols)), key=lambda i: abs(cols[i] - x))
                row[idx] = f"{row[idx]} {t}".strip()
            table.append(row)
        elif table is not None and any(abs(c - runs[0][0]) <= _PDF_X_TOL for c in cols[1:]) \
                and (body_x is None or abs(runs[0][0] - body_x) > _PDF_X_TOL):
            idx = min(range(len(cols)), key=lambda i: abs(cols[i] - runs[0][0]))
            table[-1][idx] = f"{table[-1][idx]} {text}".strip()  # wrapped cell
        else:
            flush_table()
            new_para = (prev is None or prev["page"] != ln["page"]
                        or prev["size"] != body or abs(prev["y"] - ln["y"]) > _PARA_GAP * body)
            if new_para:
                _flush_para(para, blocks)
            para.append(text)
        prev = ln
    _flush_para(para, blocks)
    flush_table()
    return blocks


# --------------------------------------------------------------------------- registry
_PARSERS: dict[str, Callable[[Path], list[Block]]] = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".md": lambda p: parse_markdown(p.read_text(encoding="utf-8")),
    ".txt": lambda p: parse_txt(p.read_text(encoding="utf-8")),
}


def parse_file(path: Path) -> list[Block]:
    parser = _PARSERS.get(path.suffix.lower())
    if parser is None:
        raise ValueError(f"unsupported file type: {path.suffix}")
    return parser(path)


def load_document(path: Path, rules: AccessRules, docs_root: Path | None = None) -> Document:
    """Parse one file and attach its access metadata (default-deny if it has no rule)."""
    path = Path(path)
    blocks = parse_file(path)
    first_heading = next((b.text for b in blocks if b.kind == "heading"), "")
    source = path.relative_to(docs_root).as_posix() if docs_root else path.name
    meta = rules.meta_for(
        path.stem,
        doc_type=path.suffix.lower().lstrip("."),
        source_path=source,
        folder=path.parent.name,
        fallback_title=first_heading,
    )
    return Document(meta=meta, blocks=blocks)


def iter_doc_files(docs_dir: Path) -> Iterator[Path]:
    """Supported files under docs_dir, sorted; symlinks or paths escaping docs_dir are skipped."""
    root = Path(docs_dir).resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            log.warning("skipping %s: symlink or outside the docs folder", p.name)
            continue
        yield p


def load_corpus(docs_dir: Path, rules: AccessRules) -> list[Document]:
    root = Path(docs_dir).resolve()
    docs: list[Document] = []
    seen: set[str] = set()
    for path in iter_doc_files(root):
        if path.stem in seen:
            raise ValueError(f"duplicate doc_id {path.stem!r}: file stems must be unique")
        seen.add(path.stem)
        try:
            docs.append(load_document(path, rules, root))
        except Exception:
            log.exception("failed to load %s; skipping", path.name)
    return docs
