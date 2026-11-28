"""Statistics for "is B really better than A, or did it just look better on a few examples?"

* **Weighted mean** -- cases carry a ``weight`` (importance). ``None`` values are skipped.
* **Bootstrap confidence interval** -- resample cases with replacement many times, recompute
  the statistic, take the percentiles. No normality assumption; works for rates, scores and
  latencies alike. Seeded, therefore reproducible.
* **Paired comparison** -- A and B answer the *same* cases, so we analyse per-case
  differences ``d_i = B_i - A_i``. Pairing removes case-difficulty variance and gives much
  tighter intervals than comparing two independent means.
* **Exact sign test / McNemar** -- for binary metrics: among discordant pairs (one version
  right, the other wrong), is the split more lopsided than a coin flip?
* **Wilson interval** -- a well-behaved CI for a single proportion, even near 0 or 1.

Interpretation rule used in reports: an effect is *significant* when its CI excludes 0. With
small datasets CIs are wide -- that is the honest answer, not a bug.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel


class Interval(BaseModel):
    estimate: float | None
    low: float | None
    high: float | None
    n: int

    @property
    def excludes_zero(self) -> bool:
        return self.low is not None and self.high is not None and (self.low > 0 or self.high < 0)


def weighted_mean(values: Sequence[float | None], weights: Sequence[float] | None = None) -> float | None:
    pairs = [(v, w) for v, w in zip(values, weights or [1.0] * len(values), strict=True) if v is not None]
    if not pairs:
        return None
    total_w = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total_w if total_w else None


def bootstrap_ci(
    values: Sequence[float | None],
    weights: Sequence[float] | None = None,
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
) -> Interval:
    pairs = [(v, w) for v, w in zip(values, weights or [1.0] * len(values), strict=True) if v is not None]
    n = len(pairs)
    if n == 0:
        return Interval(estimate=None, low=None, high=None, n=0)
    v = np.array([p[0] for p in pairs], dtype=float)
    w = np.array([p[1] for p in pairs], dtype=float)
    estimate = float(np.average(v, weights=w))
    if n == 1:
        return Interval(estimate=estimate, low=estimate, high=estimate, n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    stats = (v[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(stats, [alpha, 1 - alpha])
    return Interval(estimate=estimate, low=float(low), high=float(high), n=n)


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.array(values, dtype=float), q, method="linear"))


def bootstrap_percentile_ci(
    values: Sequence[float], q: float, *, confidence: float = 0.95, resamples: int = 2000, seed: int = 42
) -> Interval:
    if not values:
        return Interval(estimate=None, low=None, high=None, n=0)
    arr = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    stats = np.percentile(arr[idx], q, axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(stats, [alpha, 1 - alpha])
    return Interval(estimate=percentile(values, q), low=float(low), high=float(high), n=len(arr))


class PairedResult(BaseModel):
    metric: str
    baseline: float | None
    candidate: float | None
    delta: Interval
    relative_change: float | None
    wins: int
    losses: int
    ties: int
    p_value: float | None
    test: str


def sign_test_p(wins: int, losses: int) -> float | None:
    """Two-sided exact binomial test on discordant pairs (McNemar exact for binary data)."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def paired_comparison(
    metric: str,
    baseline: Sequence[float | None],
    candidate: Sequence[float | None],
    weights: Sequence[float] | None = None,
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
    tie_tolerance: float = 1e-9,
) -> PairedResult:
    weights = weights or [1.0] * len(baseline)
    triples = [
        (a, b, w)
        for a, b, w in zip(baseline, candidate, weights, strict=True)
        if a is not None and b is not None
    ]
    diffs = [b - a for a, b, _ in triples]
    ws = [w for _, _, w in triples]
    delta = bootstrap_ci(diffs, ws, confidence=confidence, resamples=resamples, seed=seed)
    wins = sum(d > tie_tolerance for d in diffs)
    losses = sum(d < -tie_tolerance for d in diffs)
    base_mean = weighted_mean([a for a, _, _ in triples], ws)
    cand_mean = weighted_mean([b for _, b, _ in triples], ws)
    rel = (cand_mean - base_mean) / abs(base_mean) if base_mean and cand_mean is not None else None
    return PairedResult(
        metric=metric,
        baseline=base_mean,
        candidate=cand_mean,
        delta=delta,
        relative_change=rel,
        wins=wins,
        losses=losses,
        ties=len(diffs) - wins - losses,
        p_value=sign_test_p(wins, losses),
        test="exact sign test on discordant pairs",
    )


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Interval:
    if n == 0:
        return Interval(estimate=None, low=None, high=None, n=0)
    z = _z(confidence)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # At the edges the bound is exactly 0 (or 1); computing centre - margin there leaves
    # platform-dependent rounding residue (~1e-17), so use the closed form.
    low = 0.0 if successes == 0 else max(0.0, centre - margin)
    high = 1.0 if successes == n else min(1.0, centre + margin)
    return Interval(estimate=p, low=low, high=high, n=n)


def _z(confidence: float) -> float:
    # Inverse normal CDF via Acklam-free bisection on erf (no SciPy dependency).
    target = 1 - (1 - confidence) / 2
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Agreement beyond chance between two raters (1 = perfect, 0 = chance level)."""
    if len(a) != len(b) or not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(lbl) / n) * (b.count(lbl) / n) for lbl in labels)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y) or len(x) < 3:
        return None

    def ranks(v: Sequence[float]) -> np.ndarray:
        arr = np.array(v, dtype=float)
        order = arr.argsort(kind="stable")
        r = np.empty(len(arr))
        r[order] = np.arange(len(arr))
        for val in np.unique(arr):  # average ranks for ties
            mask = arr == val
            r[mask] = r[mask].mean()
        return r

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])
