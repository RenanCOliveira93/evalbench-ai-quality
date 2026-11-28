"""Blind human review and adjudication.

Why blind: a reviewer who knows "B is the new version" or "the judge gave 4/5" is anchored.
Each review item therefore has two halves:

* ``blind_item`` -- what the reviewer sees: question, reference facts, and either one answer
  (pointwise) or two answers labelled "Response 1/2" in random order (pairwise);
* ``sealed_key`` -- what is hidden until the batch is complete: case id, which version wrote
  each response, the judge's verdict.

Workflow: ``create_batch`` (stratified sample: critical-risk cases first) -> two independent
``submit_label`` per item -> disagreements become ``needs_adjudication`` -> ``adjudicate`` ->
``reveal`` (unblinded rows used by ``calibration.py``). Reviewers can also work offline via
JSONL export/import.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.engine import Engine

from evalbench.datasets.schema import EvalCase
from evalbench.db import HumanReviewRow, make_session_factory
from evalbench.hashing import short_hash
from evalbench.runners.models import CaseResult

Mode = Literal["pointwise", "pairwise"]
REQUIRED_REVIEWERS = 2


class ReviewLabel(BaseModel):
    reviewer: str
    value: str = Field(description="'1' | '2' | 'tie' for pairwise; '1'..'5' for pointwise")
    comment: str = ""


class ReviewItem(BaseModel):
    review_id: str
    batch_id: str
    status: Literal["pending", "needs_adjudication", "complete"]
    blind_item: dict[str, Any]
    labels: list[ReviewLabel] = Field(default_factory=list)
    adjudication: dict[str, Any] | None = None


class RevealedReview(BaseModel):
    review_id: str
    case_id: str
    mode: Mode
    final_label: str
    labels: list[ReviewLabel]
    sealed_key: dict[str, Any]


def stratified_sample(results: Sequence[CaseResult], size: int, seed: int) -> list[CaseResult]:
    """Critical cases first (up to half the sample), then a seeded random draw of the rest."""
    rng = random.Random(seed)
    critical = [r for r in results if r.critical]
    rest = [r for r in results if not r.critical]
    rng.shuffle(critical)
    rng.shuffle(rest)
    take_crit = critical[: max(1, size // 2)] if critical else []
    picked = take_crit + rest[: size - len(take_crit)]
    if len(picked) < size:
        picked += critical[len(take_crit) : len(take_crit) + size - len(picked)]
    return sorted(picked, key=lambda r: r.case_id)


class HumanReviewService:
    def __init__(self, engine: Engine) -> None:
        self._sessions = make_session_factory(engine)

    # -- creation -------------------------------------------------------------------------------
    def create_batch(
        self,
        *,
        cases: dict[str, EvalCase],
        baseline: Sequence[CaseResult],
        candidate: Sequence[CaseResult] | None = None,
        size: int = 20,
        seed: int = 42,
        labels: dict[str, str] | None = None,
    ) -> str:
        """Pairwise when ``candidate`` is given, pointwise otherwise. Returns the batch id."""
        mode: Mode = "pairwise" if candidate is not None else "pointwise"
        cand_by_id = {r.case_id: r for r in candidate or []}
        eligible = [
            r
            for r in baseline
            if r.output and (mode == "pointwise" or (cand_by_id.get(r.case_id) or r).output)
        ]
        sample = stratified_sample(eligible, size, seed)
        batch_id = short_hash([mode, seed, [r.run_key for r in sample[:1]], [r.case_id for r in sample]])
        rng = random.Random(seed)
        with self._sessions.begin() as s:
            for r in sample:
                case = cases[r.case_id]
                blind: dict[str, Any] = {
                    "mode": mode,
                    "question": case.input,
                    "reference_facts": list(case.expected_facts),
                    "reference_answer": case.expected_answer,
                }
                sealed: dict[str, Any] = {
                    "case_id": r.case_id,
                    "baseline_run_key": r.run_key,
                    **(labels or {}),
                }
                if mode == "pairwise":
                    c = cand_by_id[r.case_id]
                    order = "AB" if rng.random() < 0.5 else "BA"
                    first, second = (r, c) if order == "AB" else (c, r)
                    blind["response_1"] = first.output.answer if first.output else ""
                    blind["response_2"] = second.output.answer if second.output else ""
                    sealed.update({"order": order, "candidate_run_key": c.run_key})
                else:
                    blind["response"] = r.output.answer if r.output else ""
                    blind["context"] = r.output.context if r.output else []
                    sealed["judge"] = [j.model_dump(mode="json") for j in r.judgments]
                    sealed["answer"] = blind["response"]
                review_id = short_hash([batch_id, r.case_id])
                if s.get(HumanReviewRow, review_id) is None:
                    s.add(
                        HumanReviewRow(
                            review_id=review_id,
                            batch_id=batch_id,
                            status="pending",
                            blind_item=blind,
                            sealed_key=sealed,
                            labels=[],
                        )
                    )
        return batch_id

    # -- reviewing ------------------------------------------------------------------------------
    @staticmethod
    def _item(row: HumanReviewRow) -> ReviewItem:
        return ReviewItem(
            review_id=row.review_id,
            batch_id=row.batch_id,
            status=row.status,
            blind_item=row.blind_item,
            labels=[ReviewLabel.model_validate(x) for x in row.labels],
            adjudication=row.adjudication,
        )

    def items(self, batch_id: str) -> list[ReviewItem]:
        with self._sessions() as s:
            rows = s.scalars(select(HumanReviewRow).where(HumanReviewRow.batch_id == batch_id))
            return [self._item(r) for r in rows]

    def next_for(self, batch_id: str, reviewer: str) -> ReviewItem | None:
        """Next pending item this reviewer has not labelled. Other reviewers' labels stay hidden."""
        for item in self.items(batch_id):
            if item.status == "pending" and all(lbl.reviewer != reviewer for lbl in item.labels):
                return item.model_copy(update={"labels": []})
        return None

    def submit_label(self, review_id: str, label: ReviewLabel) -> ReviewItem:
        with self._sessions.begin() as s:
            row = s.get(HumanReviewRow, review_id)
            if row is None:
                raise KeyError(review_id)
            mode = row.blind_item["mode"]
            allowed = {"1", "2", "tie"} if mode == "pairwise" else {"1", "2", "3", "4", "5"}
            if label.value not in allowed:
                raise ValueError(f"label must be one of {sorted(allowed)}")
            if row.status != "pending":
                raise ValueError(f"item is {row.status}")
            if any(x["reviewer"] == label.reviewer for x in row.labels):
                raise ValueError("reviewer already labelled this item")
            labels = [*row.labels, label.model_dump()]
            row.labels = labels
            if len(labels) >= REQUIRED_REVIEWERS:
                values = {x["value"] for x in labels}
                row.status = "complete" if len(values) == 1 else "needs_adjudication"
            return self._item(row)

    def adjudicate(self, review_id: str, adjudicator: str, value: str, rationale: str) -> ReviewItem:
        with self._sessions.begin() as s:
            row = s.get(HumanReviewRow, review_id)
            if row is None:
                raise KeyError(review_id)
            if row.status != "needs_adjudication":
                raise ValueError("only disputed items can be adjudicated")
            if any(x["reviewer"] == adjudicator for x in row.labels):
                raise ValueError("the adjudicator must not be one of the original reviewers")
            row.adjudication = {"adjudicator": adjudicator, "value": value, "rationale": rationale}
            row.status = "complete"
            return self._item(row)

    def reveal(self, batch_id: str) -> list[RevealedReview]:
        """Unblind a batch. Refused while any item is still pending or disputed."""
        with self._sessions() as s:
            rows = list(s.scalars(select(HumanReviewRow).where(HumanReviewRow.batch_id == batch_id)))
        if not rows:
            raise KeyError(batch_id)
        open_items = [r.review_id for r in rows if r.status != "complete"]
        if open_items:
            raise ValueError(f"batch not complete; open items: {open_items}")
        out = []
        for r in rows:
            final = r.adjudication["value"] if r.adjudication else r.labels[0]["value"]
            out.append(
                RevealedReview(
                    review_id=r.review_id,
                    case_id=r.sealed_key["case_id"],
                    mode=r.blind_item["mode"],
                    final_label=final,
                    labels=[ReviewLabel.model_validate(x) for x in r.labels],
                    sealed_key=r.sealed_key,
                )
            )
        return out

    # -- offline review -------------------------------------------------------------------------
    def export_jsonl(self, batch_id: str) -> str:
        return "\n".join(
            json.dumps({"review_id": i.review_id, **i.blind_item}, ensure_ascii=False)
            for i in self.items(batch_id)
        )

    def import_jsonl(self, text: str) -> int:
        """Lines: ``{"review_id", "reviewer", "value", "comment"?}``."""
        count = 0
        for line in text.splitlines():
            if line.strip():
                raw = json.loads(line)
                label = ReviewLabel(
                    reviewer=raw["reviewer"], value=str(raw["value"]), comment=raw.get("comment", "")
                )
                self.submit_label(raw["review_id"], label)
                count += 1
        return count
