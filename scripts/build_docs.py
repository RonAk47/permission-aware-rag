"""Build the sample PDFs and DOCX files from the markdown in data/sources.

Supports #/##/### headings, paragraphs, "- " bullets and pipe tables.
FORMATS below picks the output type per doc. Output is reproducible.

    python scripts/build_docs.py
"""

from __future__ import annotations

import datetime as dt
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources"
DOCS = ROOT / "data" / "docs"

# doc_id -> output format. Every source file must be listed here.
FORMATS: dict[str, str] = {
    "fin_q3_revenue_report": "pdf",
    "hr_salary_bands_2026": "pdf",
    "eng_architecture_overview": "pdf",
    "legal_pending_litigation_summary": "pdf",
    "fin_annual_budget_fy2027": "docx",
    "fin_corporate_card_policy": "docx",
    "hr_performance_review_process": "docx",
    "eng_security_standards": "docx",
    "legal_contract_approval_matrix": "docx",
    "exec_board_minutes_q3": "docx",
}

FIXED_DATE = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)


# ---------------------------------------------------------------- parsing ---

@dataclass
class Block:
    kind: str                      # "heading" | "para" | "bullet" | "table"
    text: str = ""
    level: int = 0                 # heading level 1-3
    rows: list[list[str]] = field(default_factory=list)  # table rows, header first


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator(line: str) -> bool:
    cells = _split_row(line)
    return bool(cells) and all(c and set(c) <= set("-: ") for c in cells)


def parse(text: str) -> list[Block]:
    """Parse the markdown subset into blocks. Raises ValueError on malformed tables."""
    blocks: list[Block] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("#"):
            hashes = len(line) - len(line.lstrip("#"))
            if not 1 <= hashes <= 3 or line[hashes:hashes + 1] != " ":
                raise ValueError(f"unsupported heading: {line!r}")
            blocks.append(Block("heading", line[hashes + 1:].strip(), level=hashes))
        elif line.startswith("- "):
            blocks.append(Block("bullet", line[2:].strip()))
        elif line.startswith("|"):
            rows = [_split_row(line)]
            if i + 1 >= len(lines) or not _is_separator(lines[i + 1]):
                raise ValueError(f"table without separator row at line {i + 1}")
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                row = _split_row(lines[i])
                if len(row) != len(rows[0]):
                    raise ValueError(f"table row has wrong cell count at line {i + 1}")
                rows.append(row)
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        else:
            blocks.append(Block("para", line.strip()))
        i += 1
    return blocks


# ------------------------------------------------------------------- DOCX ---

def write_docx(blocks: list[Block], out: Path) -> None:
    from docx import Document

    doc = Document()
    props = doc.core_properties
    props.author = "Lumora Systems (sample data)"
    props.created = props.modified = FIXED_DATE.replace(tzinfo=None)
    props.last_modified_by = props.author
    props.revision = 1
    for b in blocks:
        if b.kind == "heading":
            if b.level == 1:
                props.title = props.title or b.text
            doc.add_heading(b.text, level=b.level)
        elif b.kind == "para":
            doc.add_paragraph(b.text)
        elif b.kind == "bullet":
            doc.add_paragraph(b.text, style="List Bullet")
        elif b.kind == "table":
            table = doc.add_table(rows=len(b.rows), cols=len(b.rows[0]))
            table.style = "Table Grid"
            for r, row in enumerate(b.rows):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = cell
                    if r == 0:
                        for run in table.cell(r, c).paragraphs[0].runs:
                            run.bold = True
    doc.save(out)


# -------------------------------------------------------------------- PDF ---

def write_pdf(blocks: list[Block], out: Path) -> None:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (ListFlowable, ListItem, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    styles = getSampleStyleSheet()
    heading_style = {1: styles["Heading1"], 2: styles["Heading2"], 3: styles["Heading3"]}
    title = next((b.text for b in blocks if b.kind == "heading" and b.level == 1), out.stem)

    story = []
    bullets: list = []

    def flush_bullets() -> None:
        if bullets:
            story.append(ListFlowable(list(bullets), bulletType="bullet"))
            bullets.clear()

    for b in blocks:
        if b.kind != "bullet":
            flush_bullets()
        if b.kind == "heading":
            story.append(Paragraph(escape(b.text), heading_style[b.level]))
        elif b.kind == "para":
            story.append(Paragraph(escape(b.text), styles["BodyText"]))
        elif b.kind == "bullet":
            bullets.append(ListItem(Paragraph(escape(b.text), styles["BodyText"])))
        elif b.kind == "table":
            data = [[Paragraph(escape(c), styles["BodyText"]) for c in row] for row in b.rows]
            table = Table(data, hAlign="LEFT", repeatRows=1)
            table.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(table)
            story.append(Spacer(1, 8))
    flush_bullets()

    doc = SimpleDocTemplate(
        str(out), pagesize=A4, title=title,
        author="Lumora Systems (sample data)", invariant=1,
    )
    doc.build(story)


# ------------------------------------------------------------------- main ---

def main() -> int:
    sources = sorted(SOURCES.glob("*/*.md"))
    seen = {p.stem for p in sources}
    missing = set(FORMATS) - seen
    unlisted = seen - set(FORMATS)
    if missing or unlisted:
        print(f"error: missing sources {sorted(missing)}, unlisted sources {sorted(unlisted)}",
              file=sys.stderr)
        return 1

    for src in sources:
        fmt = FORMATS[src.stem]
        out_dir = DOCS / src.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{src.stem}.{fmt}"
        blocks = parse(src.read_text(encoding="utf-8"))
        (write_pdf if fmt == "pdf" else write_docx)(blocks, out)
        print(f"built {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
