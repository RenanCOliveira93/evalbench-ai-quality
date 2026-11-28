"""Judge calibration: how much should we trust the LLM judge?

Measured against adjudicated human labels from blind review:

* **inter-annotator agreement** (Cohen's kappa between the two humans) -- the ceiling: a
  judge cannot be expected to agree with humans more than humans agree with each other;
* **judge-human agreement** -- kappa on pass/fail (pointwise) or on the winner (pairwise),
  plus Spearman correlation of scores;
* **position bias** -- share of pairwise verdicts that flip when the order is swapped;
* **verbosity bias** -- correlation of judge score with answer length minus the same
  correlation for human scores (positive = the judge rewards length more than humans do).

Policy used by this repository (``docs/calibration.md``): a rubric may drive a *blocking*
gate only when judge-human kappa >= 0.6 on >= 30 adjudicated items and position bias
<= 10%; otherwise it is reported as advisory.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from evalbench.judges.human_review import RevealedReview
from evalbench.judges.pairwise import PairwiseVerdict
from evalbench.metrics.stats import cohen_kappa, spearman

MIN_ITEMS_FOR_GATING = 30
MIN_KAPPA_FOR_GATING = 0.6
MAX_POSITION_BIAS = 0.10


class CalibrationReport(BaseModel):
    rubric_id: str
    n_items: int
    inter_annotator_kappa: float | None
    judge_human_kappa: float | None
    judge_human_accuracy: float | None
    score_spearman: float | None
    position_bias_rate: float | None
    verbosity_bias: float | None
    gating_allowed: bool
    reasons: list[str]


def _kappa_label(k: float | None) -> str:
    if k is None:
        return "n/a"
    bands = [(0.8, "almost perfect"), (0.6, "substantial"), (0.4, "moderate"), (0.2, "fair"), (0.0, "slight")]
    return next((name for cut, name in bands if k >= cut), "worse than chance")


def calibrate_pointwise(
    rubric_id: str, reviews: Sequence[RevealedReview], pass_threshold: float = 4.0
) -> CalibrationReport:
    rows = []
    for r in reviews:
        verdict = next((j for j in r.sealed_key.get("judge", []) if j["rubric_id"] == rubric_id), None)
        if verdict is None or len(r.labels) < 2:
            continue
        rows.append((r, verdict))
    h1 = [str(int(r.labels[0].value) >= pass_threshold) for r, _ in rows]
    h2 = [str(int(r.labels[1].value) >= pass_threshold) for r, _ in rows]
    human_pass = [str(int(r.final_label) >= pass_threshold) for r, _ in rows]
    judge_pass = [str(bool(v["passed"])) for _, v in rows]
    human_scores = [float(r.final_label) for r, _ in rows]
    judge_scores = [float(v["score"]) for _, v in rows]
    lengths = [float(len(r.sealed_key.get("answer", "") or "")) for r, _ in rows]
    verbosity = None
    if any(lengths):
        js, hs = spearman(lengths, judge_scores), spearman(lengths, human_scores)
        verbosity = (js - hs) if js is not None and hs is not None else None
    return _finish(
        rubric_id,
        len(rows),
        cohen_kappa(h1, h2),
        cohen_kappa(judge_pass, human_pass),
        (sum(a == b for a, b in zip(judge_pass, human_pass, strict=True)) / len(rows)) if rows else None,
        spearman(judge_scores, human_scores),
        None,
        verbosity,
    )


def calibrate_pairwise(
    rubric_id: str, reviews: Sequence[RevealedReview], verdicts: Sequence[PairwiseVerdict]
) -> CalibrationReport:
    by_case = {v.case_id: v for v in verdicts}

    def to_version(slot: str, order: str) -> str:
        if slot == "tie":
            return "tie"
        return "A" if (slot == "1") == (order == "AB") else "B"

    rows = [(r, by_case[r.case_id]) for r in reviews if r.case_id in by_case and len(r.labels) >= 2]
    h1 = [to_version(r.labels[0].value, r.sealed_key["order"]) for r, _ in rows]
    h2 = [to_version(r.labels[1].value, r.sealed_key["order"]) for r, _ in rows]
    human = [to_version(r.final_label, r.sealed_key["order"]) for r, _ in rows]
    judge = [v.winner for _, v in rows]
    checked = [v for v in verdicts if v.consistent is not None]
    bias = (sum(v.consistent is False for v in checked) / len(checked)) if checked else None
    return _finish(
        rubric_id,
        len(rows),
        cohen_kappa(h1, h2),
        cohen_kappa(judge, human),
        (sum(a == b for a, b in zip(judge, human, strict=True)) / len(rows)) if rows else None,
        None,
        bias,
        None,
    )


def _finish(
    rubric_id: str,
    n: int,
    iaa: float | None,
    kappa: float | None,
    acc: float | None,
    rho: float | None,
    bias: float | None,
    verbosity: float | None,
) -> CalibrationReport:
    reasons = []
    if n < MIN_ITEMS_FOR_GATING:
        reasons.append(f"only {n} adjudicated items (< {MIN_ITEMS_FOR_GATING})")
    if kappa is None or kappa < MIN_KAPPA_FOR_GATING:
        shown = kappa if kappa is None else round(kappa, 3)
        reasons.append(f"judge-human kappa {shown} ({_kappa_label(kappa)}) < {MIN_KAPPA_FOR_GATING}")
    if bias is not None and bias > MAX_POSITION_BIAS:
        reasons.append(f"position bias {bias:.0%} > {MAX_POSITION_BIAS:.0%}")
    if iaa is not None and kappa is not None and kappa > iaa + 0.15:
        reasons.append("judge agrees with humans more than humans agree with each other: check for leakage")
    return CalibrationReport(
        rubric_id=rubric_id,
        n_items=n,
        inter_annotator_kappa=iaa,
        judge_human_kappa=kappa,
        judge_human_accuracy=acc,
        score_spearman=rho,
        position_bias_rate=bias,
        verbosity_bias=verbosity,
        gating_allowed=not reasons,
        reasons=reasons,
    )


def calibrate_batch(
    rubric_id: str, pass_threshold: float, reviews: Sequence[RevealedReview]
) -> CalibrationReport:
    """Calibrate a pointwise judge rubric on a revealed (complete) pointwise review batch.

    Pairwise batches need the judge's pairwise verdicts, which are produced by a comparison;
    use :func:`calibrate_pairwise` with those verdicts instead.
    """
    if any(r.mode != "pointwise" for r in reviews):
        raise ValueError("calibrate_batch supports pointwise batches; use calibrate_pairwise for pairwise")
    return calibrate_pointwise(rubric_id, reviews, pass_threshold=pass_threshold)
