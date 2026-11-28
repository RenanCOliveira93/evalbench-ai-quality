"""Blind pairwise judging with randomized order and a position-bias check.

Pairwise ("which answer is better?") is more sensitive than two independent pointwise scores,
but LLM judges tend to prefer the first (or second) slot. Mitigations:

1. the judge sees "Response 1" / "Response 2", never "A"/"B" or a version name;
2. the order is randomized per case with a seeded RNG (reproducible);
3. with ``swap_check`` the pair is judged in *both* orders. If the mapped winners disagree the
   verdict is ``tie`` and flagged ``consistent=False``. The share of inconsistent pairs is the
   measured position-bias rate reported next to the win rate.
"""

from __future__ import annotations

import random
from typing import Literal

from pydantic import BaseModel

from evalbench.adapters.applications.base import AppOutput
from evalbench.adapters.providers.base import ChatMessage, CompletionRequest, ModelProvider
from evalbench.datasets.schema import EvalCase
from evalbench.errors import OutputParseError
from evalbench.hashing import sha256_hex
from evalbench.judges.judge import parse_json_object, render_rubric
from evalbench.judges.rubric import Rubric
from evalbench.tracing import otel

Winner = Literal["A", "B", "tie"]


class PairwiseVerdict(BaseModel):
    case_id: str
    winner: Winner
    order: Literal["AB", "BA"]
    consistent: bool | None = None
    rationale: str = ""
    uncertainty: float = 0.5
    rubric_version: str
    judge_model: str


class PairwiseJudge:
    def __init__(
        self, provider: ModelProvider, model: str, *, temperature: float = 0.0, seed: int = 42
    ) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.seed = seed

    def order_for(self, case_id: str) -> Literal["AB", "BA"]:
        rng = random.Random(int(sha256_hex([self.seed, case_id])[:12], 16))
        return "AB" if rng.random() < 0.5 else "BA"

    async def _judge_once(
        self, rubric: Rubric, case: EvalCase, first: AppOutput, second: AppOutput
    ) -> tuple[str, str, float]:
        facts = "\n".join(f"- {f}" for f in case.expected_facts) or "(none)"
        request = CompletionRequest(
            model=self.model,
            temperature=self.temperature,
            max_tokens=300,
            json_output=True,
            messages=[
                ChatMessage(
                    role="system",
                    content=(
                        "Compare two answers to the same question. Ignore their order and length. "
                        'Reply JSON {"winner": "1"|"2"|"tie", "rationale": str, "uncertainty": 0..1}.\n\n'
                        + render_rubric(rubric)
                    ),
                ),
                ChatMessage(
                    role="user",
                    content=(
                        f"Question:\n{case.input}\n\nRequired facts:\n{facts}\n\n"
                        f"Response 1:\n{first.answer or '(empty)'}\n\n"
                        f"Response 2:\n{second.answer or '(empty)'}"
                    ),
                ),
            ],
            metadata={
                "task": "judge_pairwise",
                "question": case.input,
                "reference": case.expected_answer,
                "expected_facts": list(case.expected_facts),
                "response_1": first.answer or "",
                "response_2": second.answer or "",
            },
        )
        response = await self.provider.complete(request)
        data = parse_json_object(response.text)
        winner = str(data.get("winner", "")).strip().lower()
        if winner not in {"1", "2", "tie"}:
            raise OutputParseError(f"pairwise winner must be 1, 2 or tie, got {winner!r}")
        unc = data.get("uncertainty", 0.5)
        return winner, str(data.get("rationale", "")), float(unc) if isinstance(unc, int | float) else 0.5

    @staticmethod
    def _map(slot: str, order: str) -> Winner:
        if slot == "tie":
            return "tie"
        first_is_a = order == "AB"
        return "A" if (slot == "1") == first_is_a else "B"

    async def compare(
        self, rubric: Rubric, case: EvalCase, out_a: AppOutput, out_b: AppOutput, *, swap_check: bool = True
    ) -> PairwiseVerdict:
        order = self.order_for(case.case_id)
        first, second = (out_a, out_b) if order == "AB" else (out_b, out_a)
        with otel.span("judge pairwise", "judge", **{"judge.rubric": rubric.ref, "judge.order": order}):
            slot, rationale, unc = await self._judge_once(rubric, case, first, second)
            winner = self._map(slot, order)
            consistent: bool | None = None
            if swap_check:
                swapped = "BA" if order == "AB" else "AB"
                slot2, _, unc2 = await self._judge_once(rubric, case, second, first)
                consistent = self._map(slot2, swapped) == winner
                unc = max(unc, unc2)
                if not consistent:
                    winner = "tie"
        return PairwiseVerdict(
            case_id=case.case_id,
            winner=winner,
            order=order,
            consistent=consistent,
            rationale=rationale,
            uncertainty=unc,
            rubric_version=rubric.ref,
            judge_model=self.model,
        )
