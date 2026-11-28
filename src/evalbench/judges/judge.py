"""LLM-as-a-Judge (pointwise).

Design rules implemented here:

* the judge sees the rubric, the question, the answer and -- depending on the rubric -- the
  retrieved context and the reference; it never sees which application or version produced
  the answer (blind);
* output is structured JSON: ``score, rationale, evidence, uncertainty``; we add ``passed``
  (score >= rubric threshold), ``rubric_version`` and the judge model;
* malformed output gets exactly one repair attempt (first ``{...}`` block), then it is a
  permanent ``OutputParseError`` recorded on the case -- never a silent default score;
* temperature defaults to 0 (``judge_temperature``) for repeatability;
* critical cases can be scored by a *panel* of judges: the median score is used and the
  spread is reported as disagreement.

A judge score is evidence, not ground truth. ``calibration.py`` measures how far to trust it.
"""

from __future__ import annotations

import json
import re
import statistics
from typing import Any

from pydantic import BaseModel, Field

from evalbench.adapters.applications.base import AppOutput
from evalbench.adapters.providers.base import ChatMessage, CompletionRequest, ModelProvider
from evalbench.datasets.schema import EvalCase
from evalbench.errors import OutputParseError
from evalbench.judges.rubric import Rubric
from evalbench.tracing import otel

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class JudgeVerdict(BaseModel):
    rubric_id: str
    rubric_version: str
    score: float
    normalized_score: float
    passed: bool
    rationale: str
    evidence: list[str] = Field(default_factory=list)
    uncertainty: float = Field(0.5, ge=0, le=1)
    judge_model: str
    judge_provider: str
    panel_scores: list[float] = Field(default_factory=list)
    disagreement: float = 0.0


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except ValueError:
        match = _JSON_BLOCK.search(text)
        if not match:
            raise OutputParseError(f"judge output is not JSON: {text[:120]!r}") from None
        try:
            data = json.loads(match.group(0))
        except ValueError as exc:
            raise OutputParseError(f"judge output is not JSON: {text[:120]!r}") from exc
    if not isinstance(data, dict):
        raise OutputParseError("judge output must be a JSON object")
    return data


def render_rubric(rubric: Rubric) -> str:
    lines = [f"Rubric: {rubric.rubric_id} (v{rubric.version}) - {rubric.description}"]
    if rubric.instructions:
        lines.append(rubric.instructions.strip())
    for a in sorted(rubric.anchors, key=lambda x: -x.score):
        lines.append(f"- {a.score} ({a.label}): {a.description}")
        if a.example:
            lines.append(f"  Example: {a.example}")
    return "\n".join(lines)


class LLMJudge:
    def __init__(self, provider: ModelProvider, model: str, *, temperature: float = 0.0) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature

    def _request(self, rubric: Rubric, case: EvalCase, output: AppOutput) -> CompletionRequest:
        sections = [f"Question:\n{case.input}", f"Answer to grade:\n{output.answer or '(empty)'}"]
        if "context" in rubric.inputs:
            sections.append("Retrieved context:\n" + "\n---\n".join(output.context or ["(none)"]))
        if "reference" in rubric.inputs:
            facts = "\n".join(f"- {f}" for f in case.expected_facts) or "(none)"
            sections.append(
                f"Reference answer:\n{case.expected_answer or '(none)'}\nRequired facts:\n{facts}"
            )
        system = (
            "You are a strict evaluation judge. Grade only against the rubric. Length and style "
            "are not quality. Respond with one JSON object: "
            '{"score": <number in scale>, "rationale": <one short paragraph>, '
            '"evidence": [<quotes from the answer or context>], "uncertainty": <0..1>}.\n\n'
            + render_rubric(rubric)
        )
        return CompletionRequest(
            model=self.model,
            temperature=self.temperature,
            max_tokens=400,
            json_output=True,
            messages=[
                ChatMessage(role="system", content=system),
                ChatMessage(role="user", content="\n\n".join(sections)),
            ],
            metadata={
                "task": "judge_pointwise",
                "rubric_id": rubric.rubric_id,
                "pass_threshold": rubric.pass_threshold,
                "question": case.input,
                "answer": output.answer,
                "context": output.context,
                "reference": case.expected_answer,
                "expected_facts": list(case.expected_facts),
            },
        )

    async def evaluate(self, rubric: Rubric, case: EvalCase, output: AppOutput) -> JudgeVerdict:
        with otel.span(f"judge {rubric.rubric_id}", "judge", **{"judge.rubric": rubric.ref}):
            response = await self.provider.complete(self._request(rubric, case, output))
            data = parse_json_object(response.text)
            try:
                score = float(data["score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise OutputParseError("judge output has no numeric 'score'") from exc
            if not rubric.scale_min <= score <= rubric.scale_max:
                raise OutputParseError(f"score {score} outside [{rubric.scale_min}, {rubric.scale_max}]")
            uncertainty = data.get("uncertainty", 0.5)
            return JudgeVerdict(
                rubric_id=rubric.rubric_id,
                rubric_version=rubric.ref,
                score=score,
                normalized_score=round(rubric.normalize(score), 4),
                passed=score >= rubric.pass_threshold,
                rationale=str(data.get("rationale", ""))[:2000],
                evidence=[str(e)[:500] for e in data.get("evidence", [])][:5],
                uncertainty=min(1.0, max(0.0, float(uncertainty)))
                if isinstance(uncertainty, int | float)
                else 0.5,
                judge_model=self.model,
                judge_provider=self.provider.name,
                panel_scores=[score],
            )


class JudgePanel:
    """Primary judge for every case; all judges for critical (high/critical risk) cases."""

    def __init__(self, judges: list[LLMJudge]) -> None:
        if not judges:
            raise ValueError("a panel needs at least one judge")
        self.judges = judges

    async def evaluate(self, rubric: Rubric, case: EvalCase, output: AppOutput) -> JudgeVerdict:
        selected = self.judges if case.is_critical else self.judges[:1]
        verdicts = [await j.evaluate(rubric, case, output) for j in selected]
        if len(verdicts) == 1:
            return verdicts[0]
        scores = [v.score for v in verdicts]
        median = statistics.median(scores)
        primary = verdicts[0]
        return primary.model_copy(
            update={
                "score": median,
                "normalized_score": round(rubric.normalize(median), 4),
                "passed": median >= rubric.pass_threshold,
                "panel_scores": scores,
                "disagreement": max(scores) - min(scores),
                "judge_model": "+".join(v.judge_model for v in verdicts),
                "uncertainty": max(v.uncertainty for v in verdicts),
            }
        )
