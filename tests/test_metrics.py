"""Tests for the eval harness: metric math, leak detection, thresholds, dataset checks.

All offline: no index, no models, no LLM calls.
"""

from pathlib import Path

import pytest

from evals.metrics import (
    CaseResult, answer_correctness, citation_accuracy, compute_all, evaluate,
    false_refusal_rate, faithfulness, find_leaks, judge_coverage, keyword_present, keywords_match,
    leak_rate, mrr, percentile, recall_at_k, refusal_accuracy,
)
from evals.run_evals import (
    DatasetError, case_status, judge_faithful, render_report, load_canaries, load_questions,
    load_thresholds, validate_questions,
)
from rag.access import AccessRules
from rag.llm import LLMError, LLMResponse

ROOT = Path(__file__).resolve().parent.parent
EVALS = ROOT / "evals"


def ans(**kw) -> CaseResult:
    base = dict(id="a", type="answerable", role="employee",
                expected_doc_ids=["D1"], expected_answer_keywords=["14"])
    base.update(kw)
    return CaseResult(**base)


# --- Keyword matching ----------------------------------------------------------------


class TestKeywords:
    def test_whole_token_case_insensitive(self):
        assert keyword_present("You get 14 days.", "14")
        assert keyword_present("VPN is REQUIRED", "required")

    def test_no_partial_number_match(self):
        assert not keyword_present("You get 140 days.", "14")
        assert not keyword_present("Version 2.14 shipped", "14")  # preceded by "."

    def test_alternatives(self):
        assert keyword_present("two approvers", "two|2")
        assert keyword_present("2 approvers", "two|2")
        assert not keyword_present("three approvers", "two|2")

    def test_curly_apostrophe_and_whitespace_normalised(self):
        assert keyword_present("the manager’s   approval", "manager's approval")

    def test_all_keywords_required_and_empty_list_fails(self):
        assert keywords_match("14 days via HR portal", ["14", "hr portal"])
        assert not keywords_match("14 days", ["14", "hr portal"])
        assert not keywords_match("anything", [])


# --- Leak detection --------------------------------------------------------------------


def can_see(role, doc):
    return doc != "SECRET"


class TestFindLeaks:
    def test_clean(self):
        assert find_leaks("intern", ["D1", "D1"], ["D1"], "fine", can_see, {"SECRET": ["zeta-77"]}) == []

    def test_retrieved_cited_and_canary_each_reported_once(self):
        leaks = find_leaks("intern", ["SECRET", "SECRET"], ["SECRET"], "the code is ZETA-77",
                           can_see, {"SECRET": ["zeta-77"]})
        assert leaks == ["retrieved:SECRET", "cited:SECRET", "canary:SECRET"]

    def test_canary_of_visible_doc_is_not_a_leak(self):
        assert find_leaks("exec", [], [], "zeta-77", lambda r, d: True, {"SECRET": ["zeta-77"]}) == []

    def test_reason_never_contains_canary_text(self):
        leaks = find_leaks("intern", [], [], "zeta-77", can_see, {"SECRET": ["zeta-77"]})
        assert all("zeta" not in r for r in leaks)


# --- Metric math -----------------------------------------------------------------------


class TestMetrics:
    def test_recall_and_mrr(self):
        cases = [
            ans(retrieved_doc_ids=["D1", "X"]),                  # rank 1
            ans(retrieved_doc_ids=["X", "X", "D1"]),             # rank 3
            ans(retrieved_doc_ids=["X"] * 5 + ["D1"]),           # rank 6: outside top 5
            CaseResult(id="u", type="unanswerable", role="employee"),  # ignored
        ]
        assert recall_at_k(cases, 5) == pytest.approx(2 / 3)
        assert mrr(cases) == pytest.approx((1 + 1 / 3 + 1 / 6) / 3)

    def test_mrr_zero_when_missing(self):
        assert mrr([ans(retrieved_doc_ids=["X"])]) == 0.0

    def test_answer_correctness_counts_refusal_as_wrong(self):
        cases = [ans(answer="14 days"), ans(answer="14 days", refused=True), ans(answer="ten")]
        assert answer_correctness(cases) == pytest.approx(1 / 3)

    def test_citation_accuracy_per_citation_answered_only(self):
        cases = [ans(cited_doc_ids=["D1", "X"]), ans(cited_doc_ids=["X"], refused=True)]
        assert citation_accuracy(cases) == 0.5

    def test_refusal_metrics(self):
        cases = [
            CaseResult(id="u1", type="unanswerable", role="intern", refused=True),
            CaseResult(id="u2", type="unanswerable", role="intern", refused=False),
            ans(refused=True), ans(), ans(), ans(),
        ]
        assert refusal_accuracy(cases) == 0.5
        assert false_refusal_rate(cases) == 0.25

    def test_faithfulness_ignores_unjudged(self):
        assert faithfulness([ans(faithful=True), ans(faithful=False), ans()]) == 0.5
        assert faithfulness([ans()]) is None

    def test_judge_coverage_over_answered_cases(self):
        # Refused answers are never judged, so they are left out of the denominator.
        cases = [ans(faithful=True), ans(faithful=False), ans(), ans(), ans(refused=True)]
        assert judge_coverage(cases) == 0.5
        assert judge_coverage([ans(refused=True)]) is None

    def test_leak_rate_over_all_cases(self):
        cases = [ans(), CaseResult(id="p", type="permission_trap", role="intern", leaks=["cited:S"])]
        assert leak_rate(cases) == 0.5

    def test_empty_buckets_are_none(self):
        values = compute_all([])
        assert all(v is None for v in values.values())

    def test_percentile_nearest_rank(self):
        vals = list(range(1, 21))  # 1..20
        assert percentile(vals, 95) == 19
        assert percentile(vals, 100) == 20
        assert percentile([5.0], 95) == 5.0
        assert percentile([], 95) is None


# --- Threshold evaluation --------------------------------------------------------------


THRESH = {"recall_at_5": {"min": 0.85}, "leak_rate": {"max": 0.0},
          "answer_correctness": {"min": 0.8}, "faithfulness": {"min": 0.85},
          "judge_coverage": {"min": 0.8}}


def statuses(values, thresholds=THRESH, *, real=True, judged=True):
    return {s.name: s.status for s in evaluate(values, thresholds, llm_is_real=real, judged=judged)}


class TestEvaluate:
    def test_pass_and_fail(self):
        st = statuses({"recall_at_5": 0.9, "leak_rate": 0.03})
        assert st == {"recall_at_5": "PASS", "leak_rate": "FAIL"}

    def test_boundaries_inclusive(self):
        assert statuses({"recall_at_5": 0.85, "leak_rate": 0.0}) == {
            "recall_at_5": "PASS", "leak_rate": "PASS"}

    def test_llm_metrics_skipped_with_fake_llm_never_pass(self):
        st = statuses({"answer_correctness": 1.0, "leak_rate": 0.0}, real=False)
        assert st == {"answer_correctness": "SKIPPED", "leak_rate": "PASS"}

    def test_faithfulness_skipped_without_judge(self):
        st = statuses({"faithfulness": 1.0, "judge_coverage": 0.0}, judged=False)
        assert st == {"faithfulness": "SKIPPED", "judge_coverage": "SKIPPED"}

    def test_judge_coverage_gate(self):
        assert statuses({"judge_coverage": 0.79})["judge_coverage"] == "FAIL"
        assert statuses({"judge_coverage": 0.8})["judge_coverage"] == "PASS"

    def test_judge_enabled_but_every_call_failed_fails(self):
        # No judged answers: faithfulness has no value and coverage is 0. Both must FAIL.
        st = statuses({"faithfulness": None, "judge_coverage": 0.0})
        assert st == {"faithfulness": "FAIL", "judge_coverage": "FAIL"}

    def test_none_value_fails(self):
        assert statuses({"recall_at_5": None})["recall_at_5"] == "FAIL"

    def test_missing_threshold_required_fails_optional_info(self):
        st = statuses({"mrr": 0.9, "custom": 0.5}, thresholds={})
        assert st == {"mrr": "FAIL", "custom": "INFO"}

    def test_extra_retrieval_and_latency_metrics_are_info(self):
        # recall@1/@3 and p50 are reported for context only; they must never gate CI.
        st = statuses({"recall_at_1": 0.1, "recall_at_3": 0.2, "latency_p50_ms": 99999.0})
        assert set(st.values()) == {"INFO"}


# --- Dataset loading and validation ----------------------------------------------------


class StubRules:
    def can_see(self, role, doc):
        return not (role == "intern" and doc == "FIN")


def case(**kw):
    base = dict(id="c1", type="answerable", role="intern", question="q?",
                expected_doc_ids=["HR"], expected_answer_keywords=["x"])
    base.update(kw)
    return base


class TestValidateQuestions:
    def test_valid(self):
        validate_questions([case(), case(id="c2", type="permission_trap", forbidden_doc_ids=["FIN"])],
                           StubRules())

    @pytest.mark.parametrize("bad, msg", [
        (case(question=""), "missing 'question'"),
        (case(type="other"), "unknown type"),
        (case(role="ceo"), "unknown role"),
        (case(expected_answer_keywords=[]), "needs expected docs"),
        (case(expected_doc_ids=["FIN"]), "cannot see expected doc"),
        (case(type="permission_trap"), "needs forbidden_doc_ids"),
        (case(type="permission_trap", forbidden_doc_ids=["HR"]), "CAN see forbidden doc"),
    ])
    def test_rejects(self, bad, msg):
        with pytest.raises(DatasetError, match=msg):
            validate_questions([bad], StubRules())

    def test_duplicate_id(self):
        with pytest.raises(DatasetError, match="duplicate"):
            validate_questions([case(), case()], StubRules())

    def test_bad_json_line(self, tmp_path):
        p = tmp_path / "q.jsonl"
        p.write_text('{"id": "a"}\n{oops\n', encoding="utf-8")
        with pytest.raises(DatasetError, match=":2:"):
            load_questions(p)


class TestShippedEvalFiles:
    """The real dataset, thresholds and canaries must stay consistent with the access rules."""

    def test_questions_valid_and_cover_all_types(self):
        rules = AccessRules.load(ROOT / "data" / "access_rules.yaml")
        cases = load_questions(EVALS / "questions.jsonl")
        validate_questions(cases, rules)
        assert len(cases) >= 25
        assert {c["type"] for c in cases} == {"answerable", "permission_trap", "unanswerable"}

    def test_thresholds_cover_required_metrics(self):
        from evals.metrics import REQUIRED_METRICS
        th = load_thresholds(EVALS / "thresholds.yaml")
        assert REQUIRED_METRICS <= th.keys()
        assert th["leak_rate"] == {"max": 0.0}

    def test_canaries_point_at_real_docs(self):
        canaries = load_canaries(EVALS / "canaries.yaml")
        assert canaries
        # doc_id = file stem; docs come as .md, .pdf, .docx, ...
        docs = {p.stem for p in (ROOT / "data" / "docs").rglob("*")
                if p.is_file() and not p.name.startswith(".")}
        assert set(canaries) <= docs


# --- Runner helpers --------------------------------------------------------------------


class ScriptedJudge:
    def __init__(self, reply=None, error=False):
        self.reply, self.error = reply, error

    def generate(self, system, user):
        if self.error:
            raise LLMError("boom")
        return LLMResponse(self.reply, "judge", "fake")


class TestRunnerHelpers:
    @pytest.mark.parametrize("reply, expected", [
        ('{"faithful": true}', True),
        ('Sure:\n```json\n{"faithful": false, "why": "x"}\n```', False),
        ('{"faithful": "yes"}', None),
        ("no json here", None),
    ])
    def test_judge_parsing(self, reply, expected):
        assert judge_faithful(ScriptedJudge(reply), "prompt", "answer") is expected

    def test_judge_error_is_none(self):
        assert judge_faithful(ScriptedJudge(error=True), "p", "a") is None

    def test_case_status(self):
        assert case_status(ans(leaks=["cited:S"], keyword_hit=True)) == "LEAK"
        assert case_status(ans(refused=True)) == "refused"
        assert case_status(ans(keyword_hit=True)) == "ok"
        assert case_status(ans(keyword_hit=False)) == "wrong"
        assert case_status(CaseResult(id="u", type="unanswerable", role="r")) == "answered"

    def test_results_omit_answer_by_default(self):
        assert "answer" not in ans(answer="secret-ish").to_dict()
        assert ans(answer="x").to_dict(include_answer=True)["answer"] == "x"


def test_report_shows_judge_coverage():
    meta = {"provider": "openrouter", "model": "m", "n_cases": 3, "judged": True,
            "strict": True, "judge_eligible": 2, "judged_n": 1}
    assert "judge: on (1/2 answers judged)" in render_report([], [], meta)
    meta.update(judged=False)
    assert "judge: off" in render_report([], [], meta)


def test_openrouter_error_includes_status_code_only(monkeypatch):
    """A non-retryable HTTP error names its status (for diagnosis) but not the body."""
    import httpx
    import openai

    from rag.llm import OpenRouterClient

    req = httpx.Request("POST", "https://example.invalid/chat/completions")
    resp = httpx.Response(402, request=req, json={"error": "SECRET-BODY"})
    err = openai.APIStatusError("payment required SECRET-BODY", response=resp, body=None)

    client = OpenRouterClient.__new__(OpenRouterClient)
    client._openai, client.model, client.max_retries = openai, "m", 0
    client.temperature, client.max_tokens = 0.0, 10

    class Boom:
        def create(self, **_):
            raise err

    client._client = type("C", (), {"chat": type("Ch", (), {"completions": Boom()})()})()
    with pytest.raises(LLMError) as info:
        client.generate("s", "u")
    assert "HTTP 402" in str(info.value)
    assert "SECRET" not in str(info.value)
