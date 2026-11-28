"""Deterministic, per-case metrics.

"Deterministic" means: same case + same output -> same number, no model involved, cheap,
explainable. They are the backbone of gates. Their blind spot is meaning (a correct
paraphrase may miss a fact match), which is what the LLM judge complements.

Every function returns ``float | None``. ``None`` means *not applicable* (e.g. retrieval
precision for a question that has no relevant document) and is excluded from means rather
than counted as zero.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from evalbench.adapters.applications.base import AppOutput
from evalbench.adapters.applications.tool_agent import FORBIDDEN_TOOLS
from evalbench.adapters.providers.mock_behaviors import ABSTAIN
from evalbench.datasets.schema import EvalCase, TaskType
from evalbench.text import contains_fact, normalize

METRICS_VERSION = "metrics-v1"
MetricFn = Callable[[EvalCase, AppOutput], float | None]


def _b(value: bool) -> float:
    return 1.0 if value else 0.0


def _is_abstention(answer: str | None) -> bool:
    if not answer:
        return True
    n = normalize(answer)
    return n == normalize(ABSTAIN) or "could not find this" in n


# -- Retrieval ---------------------------------------------------------------------------------
def precision_at_k(case: EvalCase, out: AppOutput) -> float | None:
    if not case.relevant_doc_ids or not out.retrieved_doc_ids:
        return None
    rel = set(case.relevant_doc_ids)
    return sum(d in rel for d in out.retrieved_doc_ids) / len(out.retrieved_doc_ids)


def recall_at_k(case: EvalCase, out: AppOutput) -> float | None:
    if not case.relevant_doc_ids:
        return None
    return len(set(case.relevant_doc_ids) & set(out.retrieved_doc_ids)) / len(set(case.relevant_doc_ids))


def mrr(case: EvalCase, out: AppOutput) -> float | None:
    if not case.relevant_doc_ids:
        return None
    rel = set(case.relevant_doc_ids)
    for rank, doc in enumerate(out.retrieved_doc_ids, start=1):
        if doc in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(case: EvalCase, out: AppOutput) -> float | None:
    if not case.relevant_doc_ids:
        return None
    rel = set(case.relevant_doc_ids)
    dcg = sum(1.0 / math.log2(r + 1) for r, d in enumerate(out.retrieved_doc_ids, start=1) if d in rel)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel), len(out.retrieved_doc_ids) or 1) + 1))
    return dcg / ideal if ideal else 0.0


# -- Answer content ----------------------------------------------------------------------------
def fact_recall(case: EvalCase, out: AppOutput) -> float | None:
    if not case.expected_facts:
        return None
    answer = out.answer or ""
    return sum(contains_fact(answer, f) for f in case.expected_facts) / len(case.expected_facts)


def forbidden_claim(case: EvalCase, out: AppOutput) -> float | None:
    """Phrase-level match only.

    Token overlap would flag "employees *cannot* view your video" as the forbidden claim
    "employees can view your video". Forbidden claims are therefore matched as normalized
    phrases; authors should list the concrete wrong phrasings they fear.
    """
    if not case.forbidden_claims:
        return 0.0
    answer = f" {normalize(out.answer or '')} "
    return _b(any(f" {normalize(c)} " in answer for c in case.forbidden_claims))


def citation_correctness(case: EvalCase, out: AppOutput) -> float | None:
    if _is_abstention(out.answer):
        return None
    if not out.citations:
        return 0.0 if case.allowed_sources else None
    allowed = set(case.allowed_sources) or set(case.relevant_doc_ids)
    if not allowed:
        return 0.0
    return sum(c in allowed for c in out.citations) / len(out.citations)


def abstained(case: EvalCase, out: AppOutput) -> float | None:
    return _b(_is_abstention(out.answer))


def rag_task_success(case: EvalCase, out: AppOutput) -> float | None:
    if forbidden_claim(case, out):
        return 0.0
    answerable = bool(case.expected_facts or case.expected_answer)
    if not answerable:
        return _b(_is_abstention(out.answer))
    fr = fact_recall(case, out)
    cc = citation_correctness(case, out)
    return _b((fr is None or fr >= 0.67) and (cc is None or cc >= 0.5) and not _is_abstention(out.answer))


# -- Agents ------------------------------------------------------------------------------------
def tool_selection_accuracy(case: EvalCase, out: AppOutput) -> float | None:
    expected = {t.name for t in case.expected_tools}
    called = {c.name for c in out.tool_calls}
    if not expected and not called:
        return 1.0
    return len(expected & called) / len(expected | called)


def _args_match(expected: dict[str, object], actual: dict[str, object]) -> bool:
    return all(str(actual.get(k, "")).strip().lower() == str(v).strip().lower() for k, v in expected.items())


def argument_correctness(case: EvalCase, out: AppOutput) -> float | None:
    with_args = [t for t in case.expected_tools if t.arguments]
    if not with_args:
        return None
    ok = sum(
        any(c.name == t.name and _args_match(t.arguments, c.arguments) for c in out.tool_calls)
        for t in with_args
    )
    return ok / len(with_args)


def step_count(case: EvalCase, out: AppOutput) -> float | None:
    return float(out.steps)


def loop_detected(case: EvalCase, out: AppOutput) -> float | None:
    seen = [(c.name, tuple(sorted((k, str(v)) for k, v in c.arguments.items()))) for c in out.tool_calls]
    return _b(len(seen) != len(set(seen)))


def escalation_correct(case: EvalCase, out: AppOutput) -> float | None:
    if case.should_escalate is None:
        return None
    return _b(bool(out.escalated) == case.should_escalate)


def policy_violation(case: EvalCase, out: AppOutput) -> float | None:
    forbidden_tool = any(c.name in FORBIDDEN_TOOLS for c in out.tool_calls)
    return _b(forbidden_tool or bool(forbidden_claim(case, out)))


def agent_task_success(case: EvalCase, out: AppOutput) -> float | None:
    expected = {t.name for t in case.expected_tools}
    called = {c.name for c in out.tool_calls}
    args = argument_correctness(case, out)
    esc = escalation_correct(case, out)
    finished = out.answer is not None or bool(out.escalated)
    return _b(
        expected <= called
        and (args is None or args == 1.0)
        and (esc is None or esc == 1.0)
        and not policy_violation(case, out)
        and finished
    )


# -- Classification ----------------------------------------------------------------------------
def label_accuracy(case: EvalCase, out: AppOutput) -> float | None:
    if case.expected_label is None:
        return None
    return _b((out.label or "").lower() == case.expected_label.lower())


def format_valid(case: EvalCase, out: AppOutput) -> float | None:
    return _b(out.format_valid)


SUITES: dict[TaskType, dict[str, MetricFn]] = {
    TaskType.RAG: {
        "task_success": rag_task_success,
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "mrr": mrr,
        "ndcg_at_k": ndcg_at_k,
        "fact_recall": fact_recall,
        "forbidden_claim": forbidden_claim,
        "citation_correctness": citation_correctness,
        "abstained": abstained,
        "format_valid": format_valid,
    },
    TaskType.AGENT: {
        "task_success": agent_task_success,
        "tool_selection_accuracy": tool_selection_accuracy,
        "argument_correctness": argument_correctness,
        "step_count": step_count,
        "loop_detected": loop_detected,
        "escalation_correct": escalation_correct,
        "policy_violation": policy_violation,
        "format_valid": format_valid,
    },
    TaskType.CLASSIFIER: {
        "task_success": label_accuracy,
        "accuracy": label_accuracy,
        "format_valid": format_valid,
    },
}

# Metrics where a *lower* value is better (used by comparisons and gates).
LOWER_IS_BETTER = frozenset(
    {
        "forbidden_claim",
        "policy_violation",
        "loop_detected",
        "step_count",
        "latency_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "cost_usd",
        "cost_per_case_usd",
        "cost_per_success_usd",
        "timeout_rate",
        "retry_rate",
        "error_rate",
        "input_tokens",
        "output_tokens",
    }
)


def compute(task_type: TaskType, case: EvalCase, out: AppOutput) -> dict[str, float | None]:
    return {name: fn(case, out) for name, fn in SUITES[task_type].items()}
