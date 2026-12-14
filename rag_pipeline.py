"""Part A: docs folder -> chunks -> index.

    python rag_pipeline.py chunk [DOCS_DIR] --preview [--strategy structured|fixed] [--doc DOC_ID]
    python rag_pipeline.py ingest [DOCS_DIR] [--strategy structured|fixed]
    python rag_pipeline.py inspect CHUNK_ID
    python rag_pipeline.py search "QUERY" --role ROLE [--mode hybrid|semantic|bm25] [--top-k N]

`chunk --preview` prints raw doc text. It's an operator tool, not role-filtered.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from rag.access import AccessRules
from rag.chunking import CHUNKERS, chunk_corpus, index_text
from rag.config import Settings, load_settings
from rag.embeddings import Embedder, build_embedder
from rag.loaders import load_corpus
from rag.models import ROLES, Chunk, Document
from rag.retriever import MODES, HybridRetriever
from rag.stores import KeywordIndex, VectorStore

log = logging.getLogger("rag_pipeline")


def _shorten(text: str, width: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def cmd_chunk(args: argparse.Namespace) -> int:
    settings = load_settings()
    docs_dir = Path(args.docs_dir) if args.docs_dir else settings.docs_dir
    rules = AccessRules.load(settings.access_rules_path)
    docs = load_corpus(docs_dir, rules)
    if args.doc:
        docs = [d for d in docs if d.doc_id == args.doc]
        if not docs:
            print(f"no document with id {args.doc!r}", file=sys.stderr)
            return 1
    chunks = chunk_corpus(docs, args.strategy)

    if args.preview:
        for c in chunks:
            print(f"[{c.chunk_id}] ({c.chunk_type}, {len(c.text)} chars) {c.heading_path or '-'}")
            print(f"    {_shorten(c.text, args.width)}")
    kinds = Counter(c.chunk_type for c in chunks)
    sizes = sorted(len(c.text) for c in chunks) or [0]
    print(f"\n{len(docs)} docs -> {len(chunks)} chunks ({args.strategy}); "
          f"text={kinds['text']} table={kinds['table']}; "
          f"chars min/median/max = {sizes[0]}/{sizes[len(sizes) // 2]}/{sizes[-1]}")
    return 0


def summarize(docs: list[Document], chunks: list[Chunk]) -> dict:
    """Counts for the ingest report. Contains ids and numbers only, never document text."""
    return {
        "documents": len(docs),
        "chunks": len(chunks),
        "chunk_types": dict(Counter(c.chunk_type for c in chunks)),
        "chunks_per_role": {r: sum(r in c.meta.allowed_roles for c in chunks) for r in ROLES},
        "default_deny_docs": sorted(d.doc_id for d in docs if not d.meta.access_rule_declared),
    }


def ingest(settings: Settings, docs_dir: Path | None = None, *,
           strategy: str = "structured", embedder: Embedder | None = None) -> dict:
    """Load, chunk, embed and rebuild both indexes.
    Embeddings are computed first, so a failure leaves the old index intact.
    """
    t0 = time.perf_counter()
    docs_dir = docs_dir or settings.docs_dir
    rules = AccessRules.load(settings.access_rules_path)
    docs = load_corpus(docs_dir, rules)
    chunks = chunk_corpus(docs, strategy)
    if not chunks:
        raise ValueError(f"no chunks produced from {docs_dir}")
    embedder = embedder or build_embedder(settings)
    vectors = embedder.embed_documents([index_text(c) for c in chunks])
    stored = VectorStore(settings.chroma_dir, settings.collection_name).rebuild(
        chunks, vectors, embedding_model=embedder.name)
    KeywordIndex.from_chunks(chunks).save(settings.bm25_path)
    report = summarize(docs, chunks)
    report.update(stored=stored, strategy=strategy, embedding_model=embedder.name,
                  seconds=round(time.perf_counter() - t0, 2))
    return report


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = load_settings()
    report = ingest(settings, Path(args.docs_dir) if args.docs_dir else None,
                    strategy=args.strategy)
    print(f"Indexed {report['stored']} chunks from {report['documents']} documents "
          f"({report['strategy']}, {report['embedding_model']}) in {report['seconds']}s")
    print(f"  chunk types: {report['chunk_types']}")
    print(f"  visible chunks per role: {report['chunks_per_role']}")
    if report["default_deny_docs"]:
        print(f"  default-deny (no access rule, executive only): "
              f"{', '.join(report['default_deny_docs'])}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    settings = load_settings()
    meta = VectorStore(settings.chroma_dir, settings.collection_name).get_metadata(args.chunk_id)
    if meta is None:
        print(f"no chunk with id {args.chunk_id!r}", file=sys.stderr)
        return 1
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def cmd_search(args: argparse.Namespace) -> int:
    """Role-filtered retrieval only (no LLM). Shows each leg's score/rank and the RRF score."""
    settings = load_settings()
    retriever = HybridRetriever.from_settings(settings)
    result = retriever.retrieve(args.query, args.role, mode=args.mode, top_k=args.top_k)
    print(f"{len(result.chunks)} chunks for role={args.role} mode={result.mode} "
          f"(top similarity {_fmt(result.top_similarity)}, top BM25 {_fmt(result.top_bm25, 2)})")
    print(f"{'#':>2}  {'rrf':>6}  {'sim':>6} {'s#':>3}  {'bm25':>6} {'b#':>3}  chunk_id / heading")
    for i, rc in enumerate(result.chunks, start=1):
        sr = "-" if rc.semantic_rank is None else str(rc.semantic_rank)
        br = "-" if rc.bm25_rank is None else str(rc.bm25_rank)
        print(f"{i:>2}  {rc.rrf_score:.4f}  {_fmt(rc.semantic_score):>6} {sr:>3}  "
              f"{_fmt(rc.bm25_score, 2):>6} {br:>3}  {rc.chunk.chunk_id}  "
              f"[{rc.chunk.heading_path}]")
        if args.show_text:
            print(f"     {_shorten(rc.chunk.text, args.width)}")
    timings = ", ".join(f"{k} {v:.1f} ms" for k, v in result.timings_ms.items())
    print(f"timings: {timings}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lumora RAG ingestion pipeline")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chunk = sub.add_parser("chunk", help="load and chunk documents (no index is written)")
    p_chunk.add_argument("docs_dir", nargs="?", help="documents folder (default: settings)")
    p_chunk.add_argument("--preview", action="store_true", help="print every chunk")
    p_chunk.add_argument("--strategy", choices=sorted(CHUNKERS), default="structured")
    p_chunk.add_argument("--doc", help="only this doc_id")
    p_chunk.add_argument("--width", type=int, default=110, help="preview text width")
    p_chunk.set_defaults(func=cmd_chunk)

    p_ingest = sub.add_parser("ingest", help="build the vector + keyword indexes (idempotent)")
    p_ingest.add_argument("docs_dir", nargs="?", help="documents folder (default: settings)")
    p_ingest.add_argument("--strategy", choices=sorted(CHUNKERS), default="structured")
    p_ingest.set_defaults(func=cmd_ingest)

    p_inspect = sub.add_parser("inspect", help="print one indexed chunk's metadata")
    p_inspect.add_argument("chunk_id")
    p_inspect.set_defaults(func=cmd_inspect)

    p_search = sub.add_parser("search", help="role-filtered hybrid retrieval (no LLM)")
    p_search.add_argument("query")
    p_search.add_argument("--role", required=True, choices=ROLES)
    p_search.add_argument("--mode", choices=MODES, default="hybrid")
    p_search.add_argument("--top-k", type=int, default=None, help="default: TOP_K setting")
    p_search.add_argument("--show-text", action="store_true", help="print a snippet of each chunk")
    p_search.add_argument("--width", type=int, default=110)
    p_search.set_defaults(func=cmd_search)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    # Model downloads/checks are noisy at INFO; keep them out of the report.
    for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
