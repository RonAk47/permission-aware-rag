"""Part B: question + role -> cited JSON answer, or the fixed refusal.

    python qa_engine.py ask "QUESTION" --role ROLE [--provider fake|openrouter|gemini|groq]
    python qa_engine.py trace TRACE_ID

Flow: validate -> retrieve (role-filtered) -> relevance gate -> prompt -> LLM -> citation check.
Every call writes one trace. Every refusal is the same sentence, so it never hints that a
restricted doc exists.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import replace
from typing import Any

from rag.access import build_filter, check_role
from rag.config import ConfigError, Settings, load_settings
from rag.llm import LLMClient, LLMError, build_llm
from rag.models import REFUSAL, ROLES, Answer, Citation, RetrievedChunk, Trace, new_trace_id
from rag.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.retriever import HybridRetriever, RetrievalResult
from rag.stores import IndexNotBuiltError
from rag.tracing import StageTimer, Tracer, now_iso

log = logging.getLogger("qa_engine")

EXCERPT_CHARS = 200

# "[1]", "[1, 2]", "[1,2,3]"
_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A "sentence" that is only markers, e.g. the "[2]." left over in "…revenue. [2]."
_ONLY_MARKERS_RE = re.compile(r"^(?:\[\d+(?:\s*,\s*\d+)*\]\s*)+[.!?]?$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# Words ending in "." that do not end a sentence ("Halvard v. Lumora", "Acme Inc. signed").
# Splitting there would drop the uncited first half and keep a meaningless fragment.
_ABBREV_END_RE = re.compile(
    r"(?:\b(?i:v|vs|e\.g|i\.e|inc|ltd|corp|llc|approx|mr|mrs|ms|dr|jr|sr)"
    r"|(?<![\w.])[A-Z])\.$"  # the bare initial is case-sensitive: "J. Smith", not "plan a."
)
# Sent once when a reply has no usable citation markers; the retry is still post-checked.
_CITATION_REMINDER = (
    "\n\nYour previous reply was discarded because it had no valid citation markers. "
    "Answer again, ending every sentence with the [n] id of the source that supports it."
)


class QuestionError(ValueError):
    """The question or role was rejected before retrieval. Message is safe to show."""


# --- Post-check (pure functions, unit-tested directly) --------------------------


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    merged: list[str] = []
    for p in parts:
        if merged and (_ONLY_MARKERS_RE.match(p) or _ABBREV_END_RE.search(merged[-1])):
            # re-attach a trailing marker, or the rest of a sentence cut at an abbreviation
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


def _refs_in(sentence: str) -> list[int]:
    return [int(n) for group in _MARKER_RE.findall(sentence) for n in group.split(",")]


def postcheck(raw: str, n_sources: int) -> tuple[str, list[int]] | None:
    """Enforce the citation rules on a model reply.

    Drops invalid refs and any sentence left without one, then renumbers refs 1..k.
    Returns (text, used_refs), where used_refs[i] is the original source of ref i+1,
    or None if the reply should become a refusal.
    """
    text = raw.strip()
    if not text or REFUSAL.rstrip(".").lower() in text.lower():
        return None  # partial answers next to a refusal are not allowed

    kept: list[tuple[str, list[int]]] = []
    for sentence in split_sentences(text):
        valid = [r for r in dict.fromkeys(_refs_in(sentence)) if 1 <= r <= n_sources]
        if not valid:
            continue
        body = _MARKER_RE.sub("", sentence)
        body = re.sub(r"\s+([.!?,;:])", r"\1", re.sub(r"\s{2,}", " ", body)).strip()
        if not re.search(r"\w", body):
            continue  # nothing but markers
        kept.append((body, valid))
    if not kept:
        return None

    order: dict[int, int] = {}
    out: list[str] = []
    for body, refs in kept:
        for r in refs:
            order.setdefault(r, len(order) + 1)
        markers = "".join(f"[{order[r]}]" for r in refs)
        end = body[-1] if body[-1] in ".!?" else "."
        core = body[:-1] if body[-1] in ".!?" else body
        out.append(f"{core.rstrip()} {markers}{end}")
    return " ".join(out), list(order)


def make_excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0]
    return cut + "…"


def passes_gate(result: RetrievalResult, settings: Settings) -> bool:
    """True if at least one retrieved chunk looks relevant enough to send to the LLM."""
    if not result.chunks:
        return False
    sim, bm25 = result.top_similarity, result.top_bm25
    return (sim is not None and sim >= settings.min_sim) or (
        bm25 is not None and bm25 > settings.min_bm25
    )


# --- Engine ------------------------------------------------------------------------


class QAEngine:
    def __init__(self, retriever: HybridRetriever, llm: LLMClient, settings: Settings,
                 tracer: Tracer | None = None) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings
        self.tracer = tracer if tracer is not None else Tracer(settings.traces_path)

    @classmethod
    def from_settings(cls, settings: Settings, *, llm: LLMClient | None = None,
                      tracer: Tracer | None = None, **retriever_kwargs: Any) -> QAEngine:
        retriever = HybridRetriever.from_settings(settings, **retriever_kwargs)
        return cls(retriever, llm or build_llm(settings), settings, tracer)

    def validate(self, question: str, role: str) -> str:
        try:
            check_role(role)
        except ValueError as exc:
            raise QuestionError(str(exc)) from None
        if not isinstance(question, str) or not question.strip():
            raise QuestionError("question must be a non-empty string")
        q = " ".join(question.split())
        if len(q) > self.settings.max_question_chars:
            raise QuestionError(
                f"question is longer than {self.settings.max_question_chars} characters")
        return q

    def ask(self, question: str, role: str) -> Answer:
        """Answer `question` as `role`. Raises QuestionError only for invalid input."""
        q = self.validate(question, role)
        trace_id = new_trace_id()
        timer = StageTimer()
        t0 = time.perf_counter()
        trace = Trace(trace_id=trace_id, question=q, role=role, timestamp=now_iso(),
                      filters=build_filter(role),
                      llm={"provider": self.llm.provider, "model": self.llm.model})
        try:
            answer = self._answer(q, role, trace, timer)
        except Exception as exc:  # never crash the caller; refuse and record why
            log.exception("ask failed (trace %s)", trace_id)
            trace.error = type(exc).__name__
            trace.refusal_reason = trace.refusal_reason or "internal_error"
            answer = Answer.refusal(q, role, trace_id)
        trace.latencies_ms = {**timer.ms, "total": round((time.perf_counter() - t0) * 1000, 2)}
        trace.answer = answer.answer
        trace.grounded = answer.grounded
        trace.citations = answer.to_dict()["citations"]
        self.tracer.record(trace)
        return answer

    def _refuse(self, q: str, role: str, trace: Trace, reason: str,
                skipped: list[str]) -> Answer:
        trace.refusal_reason = reason
        trace.skipped_stages = skipped
        return Answer.refusal(q, role, trace.trace_id)

    def _answer(self, q: str, role: str, trace: Trace, timer: StageTimer) -> Answer:
        result = self.retriever.retrieve(q, role, top_k=self.settings.top_k)
        timer.ms.update(result.timings_ms)
        trace.retrieved = [rc.to_trace() for rc in result.chunks]

        if not passes_gate(result, self.settings):
            return self._refuse(q, role, trace, "no_relevant_chunks", ["generate", "postcheck"])

        chunks: list[RetrievedChunk] = result.chunks
        trace.prompt = build_user_prompt(q, chunks)
        try:
            with timer.stage("generate"):
                resp = self.llm.generate(SYSTEM_PROMPT, trace.prompt)
        except LLMError as exc:
            trace.error = str(exc)
            return self._refuse(q, role, trace, "llm_error", ["postcheck"])
        trace.llm = {"provider": resp.provider, "model": resp.model, "usage": resp.usage,
                     "raw_answer": resp.text}

        with timer.stage("postcheck"):
            checked = postcheck(resp.text, len(chunks))
        if checked is None and resp.text and \
                REFUSAL.rstrip(".").lower() not in resp.text.lower():
            # The model answered but cited nothing usable (small models sometimes drop the
            # markers). Ask once more; the retry goes through the same post-check, so an
            # uncited answer is still refused.
            trace.llm["citation_retry"] = {"first_raw_answer": resp.text}
            try:
                with timer.stage("generate_retry"):
                    resp = self.llm.generate(SYSTEM_PROMPT, trace.prompt + _CITATION_REMINDER)
            except LLMError as exc:
                trace.error = str(exc)
                return self._refuse(q, role, trace, "no_valid_citations", [])
            trace.llm.update({"model": resp.model, "usage": resp.usage, "raw_answer": resp.text})
            checked = postcheck(resp.text, len(chunks))
        if checked is None:
            reason = "model_refused" if REFUSAL.rstrip(".").lower() in resp.text.lower() \
                else "no_valid_citations"
            return self._refuse(q, role, trace, reason, [])

        text, used = checked
        citations = []
        for new_ref, old_ref in enumerate(used, start=1):
            c = chunks[old_ref - 1].chunk
            citations.append(Citation(ref=new_ref, doc_id=c.doc_id, title=c.meta.title,
                                      chunk_id=c.chunk_id, excerpt=make_excerpt(c.text)))
        return Answer(question=q, user_role=role, answer=text, citations=citations,
                      grounded=True, trace_id=trace.trace_id)


# --- CLI ----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Role-aware, cited Q&A over company docs.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer one question as a role")
    a.add_argument("question")
    a.add_argument("--role", required=True, choices=ROLES)
    a.add_argument("--provider", choices=("openrouter", "gemini", "groq", "fake"),
                   help="override LLM_PROVIDER for this call")
    t = sub.add_parser("trace", help="print the stored trace for a trace_id")
    t.add_argument("trace_id")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
        if args.cmd == "trace":
            found = Tracer(settings.traces_path).find(args.trace_id)
            if found is None:
                print("trace not found", file=sys.stderr)
                return 1
            print(json.dumps(found, indent=2, ensure_ascii=False))
            return 0
        if args.provider:
            settings = replace(settings, llm_provider=args.provider)
        engine = QAEngine.from_settings(settings)
        answer = engine.ask(args.question, args.role)
    except (ConfigError, QuestionError, IndexNotBuiltError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
