"""Segmentation by tags.

An aggregate can hide a regression: B may win overall while losing every Portuguese or every
critical-risk case. We therefore repeat the paired comparison inside each tag value
(``language=pt``, ``risk=critical``...). Small segments get wide intervals; segments below
``min_segment_size`` are reported but flagged ``small_sample`` and never gate on their own.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel

from evalbench.metrics.stats import PairedResult, paired_comparison
from evalbench.runners.models import CaseResult

DEFAULT_SEGMENT_KEYS = ("language", "difficulty", "domain", "risk")


class SegmentComparison(BaseModel):
    key: str
    value: str
    n: int
    small_sample: bool
    result: PairedResult


def compare_segments(
    baseline: Sequence[CaseResult],
    candidate: Sequence[CaseResult],
    metric: str,
    *,
    keys: Sequence[str] = DEFAULT_SEGMENT_KEYS,
    min_size: int = 5,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
) -> list[SegmentComparison]:
    cand = {r.case_id: r for r in candidate}
    pairs = [(b, cand[b.case_id]) for b in baseline if b.case_id in cand]
    out: list[SegmentComparison] = []
    for key in keys:
        groups: dict[str, list[tuple[CaseResult, CaseResult]]] = defaultdict(list)
        for b, c in pairs:
            if key in b.tags:
                groups[b.tags[key]].append((b, c))
        for value, members in sorted(groups.items()):
            result = paired_comparison(
                metric,
                [b.metrics.get(metric) for b, _ in members],
                [c.metrics.get(metric) for _, c in members],
                [b.weight for b, _ in members],
                confidence=confidence,
                resamples=resamples,
                seed=seed,
            )
            out.append(
                SegmentComparison(
                    key=key, value=value, n=len(members), small_sample=len(members) < min_size, result=result
                )
            )
    return out
