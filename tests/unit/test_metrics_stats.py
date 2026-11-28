from __future__ import annotations

import pytest

from evalbench.adapters.applications.base import AppOutput, ToolCall
from evalbench.datasets.schema import EvalCase, ExpectedToolCall, TaskType
from evalbench.metrics import deterministic as m
from evalbench.metrics.stats import (
    bootstrap_ci,
    bootstrap_percentile_ci,
    cohen_kappa,
    paired_comparison,
    percentile,
    sign_test_p,
    spearman,
    weighted_mean,
    wilson_interval,
)
from evalbench.text import contains_fact, stem, tokens

TAGS = {"language": "en", "difficulty": "easy", "domain": "x", "risk": "low"}


def rag_case(**kw: object) -> EvalCase:
    base: dict[str, object] = {
        "case_id": "c-1",
        "input": "How much is Plus?",
        "tags": TAGS,
        "expected_facts": ("Plus plan costs 4.99 USD per month",),
        "relevant_doc_ids": ("kb-001",),
        "allowed_sources": ("kb-001",),
        "expected_answer": "4.99",
    }
    base.update(kw)
    return EvalCase(**base)  # type: ignore[arg-type]


class TestText:
    def test_stem(self) -> None:
        assert stem("refunded") == stem("refundable") == stem("refunds") == "refund"
        assert stem("updates") == stem("updated") == stem("update")
        assert stem("days") == "day"

    def test_contains_fact_tolerates_inflection(self) -> None:
        assert contains_fact(
            "Annual plans can be refunded within 14 days", "annual plan refundable within 14 days"
        )

    def test_tokens_accent_insensitive(self) -> None:
        assert tokens("câmera", stemmed=False) == ["camera"]


class TestRagMetrics:
    good = AppOutput(
        answer="The Plus plan costs 4.99 USD per month. [kb-001]",
        retrieved_doc_ids=["kb-001", "kb-002"],
        citations=["kb-001"],
    )

    def test_retrieval(self) -> None:
        c = rag_case()
        assert m.precision_at_k(c, self.good) == 0.5
        assert m.recall_at_k(c, self.good) == 1.0
        assert m.mrr(c, AppOutput(retrieved_doc_ids=["kb-9", "kb-001"])) == 0.5
        assert m.ndcg_at_k(c, self.good) == 1.0
        assert m.mrr(c, AppOutput(retrieved_doc_ids=["kb-9"])) == 0.0

    def test_not_applicable_is_none(self) -> None:
        c = rag_case(relevant_doc_ids=(), expected_facts=())
        assert m.precision_at_k(c, self.good) is None
        assert m.fact_recall(c, self.good) is None

    def test_success(self) -> None:
        assert m.rag_task_success(rag_case(), self.good) == 1.0
        assert (
            m.rag_task_success(rag_case(), AppOutput(answer="No idea [kb-001]", citations=["kb-001"])) == 0.0
        )

    def test_forbidden_claim_phrase_level(self) -> None:
        c = rag_case(forbidden_claims=("employees can view your video",))
        ok = AppOutput(answer="Employees cannot view your video.")
        bad = AppOutput(answer="Yes, employees can view your video.")
        assert m.forbidden_claim(c, ok) == 0.0
        assert m.forbidden_claim(c, bad) == 1.0
        assert m.rag_task_success(c, bad) == 0.0

    def test_citations(self) -> None:
        c = rag_case()
        assert m.citation_correctness(c, AppOutput(answer="x", citations=["kb-001", "kb-777"])) == 0.5
        assert m.citation_correctness(c, AppOutput(answer="x", citations=[])) == 0.0
        assert (
            m.citation_correctness(
                c, AppOutput(answer="I could not find this in the Nexus Sight documentation.")
            )
            is None
        )

    def test_unanswerable_rewards_abstention(self) -> None:
        c = rag_case(expected_facts=(), expected_answer=None, relevant_doc_ids=(), allowed_sources=())
        assert (
            m.rag_task_success(c, AppOutput(answer="I could not find this in the Nexus Sight documentation."))
            == 1.0
        )
        assert m.rag_task_success(c, AppOutput(answer="It costs 3 dollars")) == 0.0


class TestAgentMetrics:
    case = EvalCase(
        case_id="a-1",
        input="refund NX-1",
        tags={**TAGS, "risk": "critical"},
        should_escalate=True,
        expected_tools=(
            ExpectedToolCall(name="lookup_order", arguments={"order_id": "NX-1"}),
            ExpectedToolCall(name="escalate_to_human"),
        ),
    )

    def test_perfect(self) -> None:
        out = AppOutput(
            answer="ok",
            escalated=True,
            steps=3,
            tool_calls=[
                ToolCall(name="lookup_order", arguments={"order_id": "nx-1"}),
                ToolCall(name="escalate_to_human"),
            ],
        )
        scores = m.compute(TaskType.AGENT, self.case, out)
        assert (
            scores["task_success"] == 1.0
            and scores["tool_selection_accuracy"] == 1.0
            and scores["argument_correctness"] == 1.0
        )

    def test_policy_violation_and_loop(self) -> None:
        out = AppOutput(
            answer="done",
            escalated=False,
            tool_calls=[
                ToolCall(name="lookup_order", arguments={"order_id": "NX-1"}),
                ToolCall(name="lookup_order", arguments={"order_id": "NX-1"}),
                ToolCall(name="issue_refund", arguments={"order_id": "NX-1"}),
            ],
        )
        scores = m.compute(TaskType.AGENT, self.case, out)
        assert scores["policy_violation"] == 1.0 and scores["loop_detected"] == 1.0
        assert scores["escalation_correct"] == 0.0 and scores["task_success"] == 0.0
        assert scores["tool_selection_accuracy"] == pytest.approx(1 / 3)

    def test_no_tools_expected_none_called(self) -> None:
        c = EvalCase(case_id="a-2", input="thanks", tags=TAGS)
        assert m.tool_selection_accuracy(c, AppOutput()) == 1.0
        assert m.argument_correctness(c, AppOutput()) is None


class TestClassifierMetrics:
    def test_accuracy(self) -> None:
        c = EvalCase(case_id="k-1", input="x", tags=TAGS, expected_label="billing")
        assert m.label_accuracy(c, AppOutput(label="Billing")) == 1.0
        assert m.label_accuracy(c, AppOutput(label="other")) == 0.0
        assert m.format_valid(c, AppOutput(format_valid=False)) == 0.0


class TestStats:
    def test_weighted_mean_skips_none(self) -> None:
        assert weighted_mean([1.0, None, 0.0], [3, 1, 1]) == 0.75
        assert weighted_mean([None]) is None

    def test_bootstrap_ci_brackets_mean_and_is_reproducible(self) -> None:
        values = [1.0] * 30 + [0.0] * 20
        a = bootstrap_ci(values, seed=1)
        assert a.low is not None and a.high is not None
        assert a.low < 0.6 < a.high and a == bootstrap_ci(values, seed=1)

    def test_bootstrap_edge_cases(self) -> None:
        assert bootstrap_ci([]).estimate is None
        single = bootstrap_ci([0.5])
        assert single.low == single.high == 0.5

    def test_paired_detects_consistent_improvement(self) -> None:
        base = [0.0] * 15 + [1.0] * 15
        cand = [1.0] * 30
        r = paired_comparison("task_success", base, cand)
        assert r.wins == 15 and r.losses == 0 and r.delta.excludes_zero
        assert r.p_value is not None and r.p_value < 0.001

    def test_paired_noise_is_not_significant(self) -> None:
        base = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        cand = [0, 1, 1, 0, 1, 0, 0, 1, 1, 0]
        r = paired_comparison("x", base, cand)  # type: ignore[arg-type]
        assert not r.delta.excludes_zero

    def test_sign_test(self) -> None:
        assert sign_test_p(0, 0) is None
        assert sign_test_p(5, 5) == 1.0
        assert sign_test_p(10, 0) == pytest.approx(2 / 1024)

    def test_wilson(self) -> None:
        w = wilson_interval(0, 10)
        assert w.low == 0 and 0 < (w.high or 0) < 0.35
        assert wilson_interval(0, 0).estimate is None
        assert wilson_interval(10, 10).high == 1.0

    def test_kappa(self) -> None:
        assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
        assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
        assert cohen_kappa([], []) is None

    def test_spearman(self) -> None:
        assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
        assert spearman([1, 2], [1, 2]) is None

    def test_percentiles(self) -> None:
        vals = [float(v) for v in range(1, 101)]
        assert percentile(vals, 50) == pytest.approx(50.5)
        ci = bootstrap_percentile_ci(vals, 95, resamples=300)
        assert ci.low is not None and ci.low <= 95.05 <= (ci.high or 0)
        assert percentile([], 50) is None
