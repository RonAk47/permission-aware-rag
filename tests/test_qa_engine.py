"""QA engine: answer contract, citation post-check, refusals, role isolation, traces.

Offline: HashEmbedder + FakeLLM, index built into a temp dir.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from qa_engine import QAEngine, QuestionError, make_excerpt, postcheck, split_sentences
from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.llm import FakeLLM, LLMError, LLMResponse
from rag.models import REFUSAL, TRACE_ID_RE
from rag.retriever import HybridRetriever
from rag.tracing import Tracer
from rag_pipeline import ingest

ROOT = Path(__file__).resolve().parents[1]
CANARIES = yaml.safe_load((ROOT / "evals" / "canaries.yaml").read_text())
ANSWER_KEYS = ["question", "user_role", "answer", "citations", "grounded", "trace_id"]
CITATION_KEYS = ["ref", "doc_id", "title", "chunk_id", "excerpt"]


def _canaries_hidden_from(role_docs: set[str]) -> list[str]:
    """Canary strings of every doc the role cannot see."""
    return [c for doc, strings in CANARIES["canaries"].items() if doc not in role_docs
            for c in strings]


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    root = tmp_path_factory.mktemp("qa")
    settings = replace(Settings(), chroma_dir=root / "chroma", bm25_path=root / "chroma" / "bm25.json",
                       traces_path=root / "traces.jsonl", llm_provider="fake")
    embedder = HashEmbedder()
    ingest(settings, embedder=embedder)
    return settings, HybridRetriever.from_settings(settings, embedder=embedder)


@pytest.fixture
def make_engine(index, tmp_path):
    settings, retriever = index
    settings = replace(settings, traces_path=tmp_path / "traces.jsonl")

    def _make(llm=None, **overrides):
        s = replace(settings, **overrides)
        return QAEngine(retriever, llm or FakeLLM(), s, Tracer(s.traces_path))

    return _make


# --- pure post-check ----------------------------------------------------------------


def test_split_reattaches_trailing_markers():
    assert split_sentences("Revenue grew. [2]. Costs fell [1].") == [
        "Revenue grew. [2].", "Costs fell [1]."]


@pytest.mark.parametrize("text,expected", [
    # "v." in a case name must not end the sentence (it used to drop the cited number)
    ("Reserve is $2.3 million for the Halvard v. Lumora case [1].",
     ["Reserve is $2.3 million for the Halvard v. Lumora case [1]."]),
    ("Signed by Acme Inc. on Monday [1]. Paid by J. Smith [2].",
     ["Signed by Acme Inc. on Monday [1].", "Paid by J. Smith [2]."]),
    # ordinary sentence ends still split, including a lowercase one-letter word
    ("The answer is no. Use plan a. Then file it [1].",
     ["The answer is no.", "Use plan a.", "Then file it [1]."]),
])
def test_split_does_not_break_on_abbreviations(text, expected):
    assert split_sentences(text) == expected


def test_postcheck_keeps_case_name_sentence_whole():
    text, used = postcheck(
        "Finance holds $2.3 million for the Halvard Logistics v. Lumora Systems case [1].", 2)
    assert "$2.3 million" in text and used == [1]


def test_postcheck_renumbers_in_first_use_order():
    text, used = postcheck("Alpha is true [3]. Beta is true [1][3].", 5)
    assert text == "Alpha is true [1]. Beta is true [2][1]."
    assert used == [3, 1]


def test_postcheck_drops_invalid_refs_and_uncited_sentences():
    text, used = postcheck("Uncited claim. Valid one [2]. Bad ref [9]. Mixed [9, 1].", 3)
    assert text == "Valid one [1]. Mixed [2]."
    assert used == [2, 1]


@pytest.mark.parametrize("raw", ["", "No markers at all.", "Only bad [7].", REFUSAL,
                                 f"Partly [1]. {REFUSAL}"])
def test_postcheck_refuses(raw):
    assert postcheck(raw, 3) is None


def test_excerpt_is_bounded():
    ex = make_excerpt("word " * 200)
    assert len(ex) <= 201 and ex.endswith("…")
    assert make_excerpt("short text") == "short text"


# --- engine contract -------------------------------------------------------------


def _check_contract(d: dict) -> None:
    assert list(d) == ANSWER_KEYS
    assert TRACE_ID_RE.fullmatch(d["trace_id"])
    if d["grounded"]:
        refs = [c["ref"] for c in d["citations"]]
        assert refs == list(range(1, len(refs) + 1))
        markers = {int(n) for n in re.findall(r"\[(\d+)\]", d["answer"])}
        assert markers == set(refs), "every marker has a citation and every citation is used"
        for c in d["citations"]:
            assert list(c) == CITATION_KEYS and len(c["excerpt"]) <= 201
    else:
        assert d["answer"] == REFUSAL and d["citations"] == []


def test_answer_contract_and_trace(make_engine):
    engine = make_engine()
    ans = engine.ask("How many days of paid time off do employees get?", "employee")
    d = ans.to_dict()
    _check_contract(d)
    assert d["grounded"] and d["user_role"] == "employee"
    trace = engine.tracer.find(d["trace_id"])
    assert trace is not None
    assert trace["filters"] == {"role_employee": True}
    assert trace["retrieved"] and trace["prompt"]
    assert {"retrieve_semantic", "retrieve_bm25", "fuse", "generate", "total"} <= set(trace["latencies_ms"])
    assert trace["citations"] == d["citations"]


def test_role_isolation_q3_revenue(make_engine):
    fm = make_engine().ask("What was total Q3 revenue in the Q3 revenue report?", "finance_manager")
    intern_engine = make_engine()
    it = intern_engine.ask("What was total Q3 revenue in the Q3 revenue report?", "intern")
    _check_contract(fm.to_dict())
    _check_contract(it.to_dict())
    assert "fin_q3_revenue_report" in {c.doc_id for c in fm.citations}
    assert "fin_q3_revenue_report" not in {c.doc_id for c in it.citations}
    intern_out = json.dumps(it.to_dict())
    for prompt in (s for _, s in intern_engine.llm.calls):
        intern_out += prompt  # the restricted text must not even reach the LLM
    assert "fin_q3_revenue_report" not in intern_out
    lowered = intern_out.lower()
    for canary in _canaries_hidden_from(set()):  # the intern may read none of these docs
        assert canary.lower() not in lowered, canary


def test_gate_refuses_without_calling_llm(make_engine):
    llm = FakeLLM()
    engine = make_engine(llm, min_sim=1.01, min_bm25=1e9)
    ans = engine.ask("What is the capital of Mongolia?", "intern")
    assert ans.is_refusal and llm.calls == []
    trace = engine.tracer.find(ans.trace_id)
    assert trace["refusal_reason"] == "no_relevant_chunks"
    assert "generate" in trace["skipped_stages"]


def test_model_refusal_and_uncited_reply_become_refusal(make_engine):
    for reply in (REFUSAL, "Here is an answer with no citation."):
        ans = make_engine(FakeLLM(responses=[reply])).ask("What is the PTO policy?", "employee")
        assert ans.is_refusal


def test_invalid_refs_are_dropped_and_renumbered(make_engine):
    llm = FakeLLM(responses=["First fact [3]. Second fact [99]. Third fact [1]."])
    d = make_engine(llm).ask("What is the PTO policy?", "employee").to_dict()
    _check_contract(d)
    assert d["answer"] == "First fact [1]. Third fact [2]."


def test_uncited_reply_is_retried_once_and_then_answers(make_engine):
    llm = FakeLLM(responses=["The match is 4%.", "The match is 4% [1]."])
    engine = make_engine(llm)
    ans = engine.ask("What is the PTO policy?", "employee")
    assert not ans.is_refusal and ans.answer == "The match is 4% [1]."
    assert len(llm.calls) == 2 and "no valid citation markers" in llm.calls[1][1]
    trace = engine.tracer.find(ans.trace_id)
    assert trace["llm"]["citation_retry"]["first_raw_answer"] == "The match is 4%."


def test_uncited_retry_still_refuses_and_model_refusal_is_not_retried(make_engine):
    llm = FakeLLM(responses=["Still no citation."])
    engine = make_engine(llm)
    ans = engine.ask("What is the PTO policy?", "employee")
    assert ans.is_refusal and len(llm.calls) == 2
    assert engine.tracer.find(ans.trace_id)["refusal_reason"] == "no_valid_citations"

    llm = FakeLLM(responses=[REFUSAL])
    assert make_engine(llm).ask("What is the PTO policy?", "employee").is_refusal
    assert len(llm.calls) == 1


class _BrokenLLM:
    provider, model = "fake", "broken"

    def generate(self, system: str, user: str) -> LLMResponse:
        raise LLMError("APITimeoutError")


def test_llm_error_becomes_refusal_with_trace(make_engine):
    engine = make_engine(_BrokenLLM())
    ans = engine.ask("What is the PTO policy?", "employee")
    assert ans.is_refusal
    trace = engine.tracer.find(ans.trace_id)
    assert trace["refusal_reason"] == "llm_error" and trace["error"] == "APITimeoutError"


@pytest.mark.parametrize("question,role", [("", "employee"), ("   ", "intern"),
                                           ("hi", "ceo"), ("x" * 1001, "intern")])
def test_validation_errors(make_engine, question, role):
    with pytest.raises(QuestionError) as exc:
        make_engine().ask(question, role)
    assert "Lumora" not in str(exc.value)


def test_trace_write_failure_does_not_break_answer(make_engine, tmp_path):
    engine = make_engine()
    engine.tracer = Tracer(tmp_path / "missing_dir" / "nested" / "\0bad")
    ans = engine.ask("What is the PTO policy?", "employee")
    _check_contract(ans.to_dict())


def test_trace_ids_are_unique(make_engine):
    engine = make_engine()
    ids = {engine.ask("What is the PTO policy?", "employee").trace_id for _ in range(5)}
    assert len(ids) == 5
    assert len(list(engine.tracer.iter_traces())) == 5
