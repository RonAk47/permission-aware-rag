"""Retrieval-only helpers for notebooks/experiments.ipynb (no LLM calls).

Everything goes through the role-filtered retriever, so access control still applies.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from qa_engine import passes_gate
from rag.config import Settings
from rag.retriever import HybridRetriever

from .metrics import CaseResult, keywords_match, mrr, recall_at_k
from .run_evals import load_questions

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.jsonl"


def load_cases(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """The eval cases, parsed by the same loader the CI runner uses."""
    return load_questions(path)


def ranked_doc_ids(retriever: HybridRetriever, case: dict[str, Any], *, mode: str,
                   top_k: int) -> list[str]:
    """Doc id of each retrieved chunk, best first (one entry per chunk, like the runner)."""
    res = retriever.retrieve(case["question"], case["role"], mode=mode, top_k=top_k)
    return [rc.chunk.doc_id for rc in res.chunks]


def retrieval_scores(retriever: HybridRetriever, cases: Iterable[dict[str, Any]], *,
                     mode: str = "hybrid", ks: Iterable[int] = (1, 3, 5)) -> dict[str, float | None]:
    """recall@k for each k, and MRR over the top max(ks), on the answerable cases."""
    ks = sorted(set(ks))
    results = []
    for c in cases:
        if c["type"] != "answerable":
            continue
        results.append(CaseResult(
            id=c["id"], type=c["type"], role=c["role"],
            expected_doc_ids=list(c["expected_doc_ids"]),
            retrieved_doc_ids=ranked_doc_ids(retriever, c, mode=mode, top_k=ks[-1]),
        ))
    out: dict[str, float | None] = {f"recall@{k}": recall_at_k(results, k) for k in ks}
    out[f"mrr@{ks[-1]}"] = mrr(results)
    out["n"] = len(results)
    return out


def evidence_scores(retriever: HybridRetriever, cases: Iterable[dict[str, Any]], *,
                    mode: str = "hybrid", ks: Iterable[int] = (1, 3, 5)) -> dict[str, float]:
    """evidence@k: share of answerable cases whose top-k chunks hold every expected keyword.
    Also returns ctx_chars@max(ks), the average context size handed to the LLM.
    """
    ks = sorted(set(ks))
    hits = {k: [] for k in ks}
    ctx = []
    for c in cases:
        if c["type"] != "answerable":
            continue
        res = retriever.retrieve(c["question"], c["role"], mode=mode, top_k=ks[-1])
        texts = [rc.chunk.text for rc in res.chunks]
        for k in ks:
            hits[k].append(float(keywords_match(" ".join(texts[:k]), c["expected_answer_keywords"])))
        ctx.append(sum(map(len, texts)))
    out = {f"evidence@{k}": sum(v) / len(v) for k, v in hits.items()}
    out[f"ctx_chars@{ks[-1]}"] = sum(ctx) / len(ctx)
    return out


def gate_scores(retriever: HybridRetriever, cases: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Top similarity and top BM25 score per case, which are the inputs to the relevance gate."""
    rows = []
    for c in cases:
        res = retriever.retrieve(c["question"], c["role"])
        rows.append({"id": c["id"], "type": c["type"], "role": c["role"],
                     "has_chunks": bool(res.chunks),
                     "top_sim": res.top_similarity, "top_bm25": res.top_bm25})
    return rows


def gate_outcomes(rows: Iterable[dict[str, Any]], settings: Settings, *,
                  min_sim: float, min_bm25: float) -> dict[str, float | None]:
    """Replay the relevance gate at other thresholds (no LLM needed).
    Permission traps are skipped; the leak checks cover those.
    """
    s = replace(settings, min_sim=min_sim, min_bm25=min_bm25)

    class _R:  # the attributes passes_gate reads
        def __init__(self, row):
            self.chunks = [None] if row["has_chunks"] else []
            self.top_similarity, self.top_bm25 = row["top_sim"], row["top_bm25"]

    unans = [r for r in rows if r["type"] == "unanswerable"]
    ans = [r for r in rows if r["type"] == "answerable"]
    refused = lambda r: not passes_gate(_R(r), s)  # noqa: E731
    return {
        "refusal_accuracy": sum(map(refused, unans)) / len(unans) if unans else None,
        "false_refusal_rate": sum(map(refused, ans)) / len(ans) if ans else None,
    }
