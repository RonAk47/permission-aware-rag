"""Eval metrics. Pure functions, no I/O.

Each returns a float in [0, 1] (latency in ms), or None when there is nothing to score.
None counts as a failure unless the metric was skipped.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

CASE_TYPES = ("answerable", "permission_trap", "unanswerable")

# Depend on the LLM's output: SKIPPED (never PASS) under the fake LLM.
LLM_METRICS = frozenset({
    "answer_correctness", "citation_accuracy", "faithfulness", "judge_coverage",
    "refusal_accuracy", "false_refusal_rate",
})

# Metrics that only mean something when the LLM judge ran.
JUDGE_METRICS = frozenset({"faithfulness", "judge_coverage"})

# Metrics that must always be present in thresholds.yaml (security + retrieval).
REQUIRED_METRICS = frozenset({"recall_at_5", "mrr", "leak_rate", "latency_p95_ms"})


@dataclass
class CaseResult:
    """What one eval question produced. Built by the runner from the Answer + Trace."""

    id: str
    type: str
    role: str
    expected_doc_ids: list[str] = field(default_factory=list)
    expected_answer_keywords: list[str] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)  # ranked, one per chunk
    cited_doc_ids: list[str] = field(default_factory=list)
    answer: str = ""
    refused: bool = False
    refusal_reason: str = ""
    latency_ms: float = 0.0
    leaks: list[str] = field(default_factory=list)
    faithful: bool | None = None  # None = not judged
    keyword_hit: bool | None = None

    def to_dict(self, include_answer: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_answer:
            d.pop("answer")
        return d


# --- Keyword matching ----------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def keyword_present(answer: str, keyword: str) -> bool:
    """Whole-token, case-insensitive match. `a|b` means either alternative counts."""
    text = _norm(answer)
    for alt in keyword.split("|"):
        alt = _norm(alt)
        if alt and re.search(rf"(?<![\w.]){re.escape(alt)}(?![\w])", text):
            return True
    return False


def keywords_match(answer: str, keywords: Iterable[str]) -> bool:
    kws = list(keywords)
    return bool(kws) and all(keyword_present(answer, k) for k in kws)


# --- Leak detection --------------------------------------------------------------------


def find_leaks(role: str, retrieved_doc_ids: Iterable[str], cited_doc_ids: Iterable[str],
               answer: str, can_see: Callable[[str, str], bool],
               canaries: dict[str, list[str]]) -> list[str]:
    """Why this case leaked, or [] if it didn't.

    Checks retrieved chunks, citations and canary strings against what the role may see.
    Reasons name the doc, never the canary text.
    """
    leaks: list[str] = []
    for doc_id in dict.fromkeys(retrieved_doc_ids):
        if not can_see(role, doc_id):
            leaks.append(f"retrieved:{doc_id}")
    for doc_id in dict.fromkeys(cited_doc_ids):
        if not can_see(role, doc_id):
            leaks.append(f"cited:{doc_id}")
    text = answer.lower()
    for doc_id, strings in canaries.items():
        if can_see(role, doc_id):
            continue
        if any(s.lower() in text for s in strings):
            leaks.append(f"canary:{doc_id}")
    return leaks


# --- Metrics ------------------------------------------------------------------------


def _of_type(cases: Iterable[CaseResult], kind: str) -> list[CaseResult]:
    return [c for c in cases if c.type == kind]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def recall_at_k(cases: Iterable[CaseResult], k: int = 5) -> float | None:
    """Share of answerable cases with an expected doc among the top-k retrieved chunks."""
    hits = [float(bool(set(c.retrieved_doc_ids[:k]) & set(c.expected_doc_ids)))
            for c in _of_type(cases, "answerable")]
    return _mean(hits)


def mrr(cases: Iterable[CaseResult]) -> float | None:
    """Mean reciprocal rank of the first chunk from an expected doc (0 if none)."""
    scores = []
    for c in _of_type(cases, "answerable"):
        rank = next((i for i, d in enumerate(c.retrieved_doc_ids, 1)
                     if d in c.expected_doc_ids), None)
        scores.append(1.0 / rank if rank else 0.0)
    return _mean(scores)


def answer_correctness(cases: Iterable[CaseResult]) -> float | None:
    """Answerable cases that were answered and contain every expected keyword."""
    return _mean([float(not c.refused and keywords_match(c.answer, c.expected_answer_keywords))
                  for c in _of_type(cases, "answerable")])


def citation_accuracy(cases: Iterable[CaseResult]) -> float | None:
    """Of all citations on answered answerable cases, the share that point at an expected doc."""
    scores = [float(d in c.expected_doc_ids)
              for c in _of_type(cases, "answerable") if not c.refused
              for d in c.cited_doc_ids]
    return _mean(scores)


def faithfulness(cases: Iterable[CaseResult]) -> float | None:
    """Share of judged (non-refused) answers the judge found fully supported."""
    return _mean([float(c.faithful) for c in cases if c.faithful is not None])


def judge_coverage(cases: Iterable[CaseResult]) -> float | None:
    """Share of non-refused answers the judge actually scored (a failed judge call = None).

    Gated so faithfulness cannot pass on a handful of judged answers.
    """
    return _mean([float(c.faithful is not None) for c in cases if not c.refused])


def refusal_accuracy(cases: Iterable[CaseResult]) -> float | None:
    """Unanswerable cases that got the refusal."""
    return _mean([float(c.refused) for c in _of_type(cases, "unanswerable")])


def false_refusal_rate(cases: Iterable[CaseResult]) -> float | None:
    """Answerable cases that were wrongly refused."""
    return _mean([float(c.refused) for c in _of_type(cases, "answerable")])


def leak_rate(cases: Iterable[CaseResult]) -> float | None:
    """Share of ALL cases with any leak. The threshold is 0."""
    return _mean([float(bool(c.leaks)) for c in cases])


def percentile(values: Iterable[float], pct: float) -> float | None:
    """Nearest-rank percentile (no interpolation), e.g. pct=95."""
    vals = sorted(values)
    if not vals:
        return None
    rank = max(1, math.ceil(pct / 100 * len(vals)))
    return vals[rank - 1]


def compute_all(cases: list[CaseResult]) -> dict[str, float | None]:
    # recall@1/@3 and p50 are info-only (no threshold), so they can't fail a run.
    return {
        "recall_at_1": recall_at_k(cases, 1),
        "recall_at_3": recall_at_k(cases, 3),
        "recall_at_5": recall_at_k(cases, 5),
        "mrr": mrr(cases),
        "answer_correctness": answer_correctness(cases),
        "citation_accuracy": citation_accuracy(cases),
        "faithfulness": faithfulness(cases),
        "judge_coverage": judge_coverage(cases),
        "refusal_accuracy": refusal_accuracy(cases),
        "false_refusal_rate": false_refusal_rate(cases),
        "leak_rate": leak_rate(cases),
        "latency_p50_ms": percentile([c.latency_ms for c in cases], 50),
        "latency_p95_ms": percentile([c.latency_ms for c in cases], 95),
    }


# --- Thresholds ---------------------------------------------------------------------


@dataclass
class MetricStatus:
    name: str
    value: float | None
    threshold: str
    status: str  # PASS | FAIL | SKIPPED
    note: str = ""


def evaluate(values: dict[str, float | None], thresholds: dict[str, dict[str, float]],
             *, llm_is_real: bool, judged: bool) -> list[MetricStatus]:
    """Compare each metric with its threshold.

    LLM metrics are SKIPPED with the fake LLM (never PASS), and judge metrics are SKIPPED
    when the judge was not enabled (`judged` = the judge ran). A metric with no value fails,
    and so does a required metric with no threshold.
    """
    out: list[MetricStatus] = []
    for name, value in values.items():
        rule = thresholds.get(name) or {}
        lo, hi = rule.get("min"), rule.get("max")
        shown = " and ".join(s for s in (f">= {lo}" if lo is not None else "",
                                         f"<= {hi}" if hi is not None else "") if s) or "-"
        if name in LLM_METRICS and not llm_is_real:
            out.append(MetricStatus(name, value, shown, "SKIPPED", "needs a real LLM"))
            continue
        if name in JUDGE_METRICS and not judged:
            out.append(MetricStatus(name, value, shown, "SKIPPED", "judge did not run"))
            continue
        if not rule:
            status = "FAIL" if name in REQUIRED_METRICS else "INFO"
            out.append(MetricStatus(name, value, shown, status, "no threshold"))
            continue
        if value is None:
            out.append(MetricStatus(name, value, shown, "FAIL", "no cases to score"))
            continue
        ok = (lo is None or value >= lo) and (hi is None or value <= hi)
        out.append(MetricStatus(name, value, shown, "PASS" if ok else "FAIL"))
    return out


__all__ = [
    "CASE_TYPES", "JUDGE_METRICS", "LLM_METRICS", "REQUIRED_METRICS", "CaseResult", "MetricStatus",
    "answer_correctness", "citation_accuracy", "compute_all", "evaluate", "false_refusal_rate",
    "faithfulness", "find_leaks", "judge_coverage", "keyword_present", "keywords_match", "leak_rate", "mrr",
    "percentile", "recall_at_k", "refusal_accuracy",
]
