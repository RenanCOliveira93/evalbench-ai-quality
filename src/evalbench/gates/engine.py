"""Quality gates: turn a comparison into PASS / WARN / BLOCK with reasons.

Rules live in ``config/gates.yaml`` (see that file for the rule types and decision modes).
Overrides for a single run come from the CLI (``--threshold rule_id=value``) or Jenkins
parameters, and every override is written into the report so a loosened gate is visible.

Safety defaults:

* a blocking rule whose metric is *missing* (e.g. latency when every call came from cache,
  cost when the model has no price) blocks -- missing evidence is not a pass;
* waivers apply only to rules marked ``waivable`` and require a written justification;
* rules marked ``overridable: false`` (zero-tolerance safety rules) reject threshold
  overrides: relaxing them requires a reviewed change to ``config/gates.yaml``;
* segment rules skip segments smaller than ``min_segment_size`` (reported, not gated).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from evalbench.metrics.deterministic import LOWER_IS_BETTER
from evalbench.metrics.segmentation import SegmentComparison
from evalbench.metrics.stats import Interval

RuleType = Literal["max_drop", "min_value", "max_value", "max_relative_increase"]
Decision = Literal["point", "strict", "lenient"]
Status = Literal["pass", "fail", "waived", "not_applicable", "missing_data"]


class GateRule(BaseModel):
    id: str
    metric: str
    type: RuleType
    threshold: float | None = None
    decision: Decision = "point"
    severity: Literal["block", "warn"] = "block"
    applies_to: list[str] | None = None
    per_segment: list[str] | None = None
    waivable: bool = False
    overridable: bool = True


class GateConfig(BaseModel):
    profile: str = "default"
    rules: list[GateRule]

    @classmethod
    def load(
        cls, path: Path, *, default_threshold: float, overrides: dict[str, float] | None = None
    ) -> GateConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = cls.model_validate(raw)
        for rule in config.rules:
            if rule.threshold is None:
                rule.threshold = default_threshold
        for rule_id, value in (overrides or {}).items():
            matches = [r for r in config.rules if r.id == rule_id]
            if not matches:
                raise ValueError(f"unknown gate rule {rule_id!r}")
            if not matches[0].overridable:
                raise ValueError(
                    f"gate rule {rule_id!r} is not overridable; change config/gates.yaml in a reviewed commit"
                )
            matches[0].threshold = value
        return config


class RuleResult(BaseModel):
    rule_id: str
    metric: str
    severity: str
    status: Status
    threshold: float | None
    observed: float | None = None
    baseline: float | None = None
    segment: str | None = None
    message: str


class GateResult(BaseModel):
    profile: str
    decision: Literal["pass", "warn", "block"]
    results: list[RuleResult]
    overrides: dict[str, float] = Field(default_factory=dict)
    waivers: dict[str, str] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.decision != "block"

    @property
    def blocking(self) -> list[RuleResult]:
        return [r for r in self.results if r.status in ("fail", "missing_data") and r.severity == "block"]


class GateInputs(BaseModel):
    task_type: str
    baseline: dict[str, float | None]
    candidate: dict[str, float | None]
    deltas: dict[str, Interval] = Field(default_factory=dict)
    candidate_ci: dict[str, Interval] = Field(default_factory=dict)
    segments: list[SegmentComparison] = Field(default_factory=list)
    min_segment_size: int = 5
    cost_unknown_cases: int = 0


def _pick(interval: Interval, decision: Decision, bad_low: bool) -> float | None:
    if decision == "point":
        return interval.estimate
    worst, best = (interval.low, interval.high) if bad_low else (interval.high, interval.low)
    return worst if decision == "strict" else best


def _check_drop(rule: GateRule, delta: Interval, segment: str | None = None) -> RuleResult:
    threshold = float(rule.threshold or 0.0)
    lower_better = rule.metric in LOWER_IS_BETTER
    # For higher-is-better metrics a drop is a negative delta; for lower-is-better a positive one.
    value = _pick(delta, rule.decision, bad_low=not lower_better)
    if value is None:
        return RuleResult(
            rule_id=rule.id,
            metric=rule.metric,
            severity=rule.severity,
            status="missing_data",
            threshold=threshold,
            segment=segment,
            message="no paired values to compare",
        )
    regression = value if lower_better else -value
    failed = regression > threshold + 1e-12
    where = f" [{segment}]" if segment else ""
    msg = (
        f"{rule.metric}{where} changed by {value:+.4f} ({rule.decision}); "
        f"tolerated regression is {threshold:.4f}"
    )
    return RuleResult(
        rule_id=rule.id,
        metric=rule.metric,
        severity=rule.severity,
        status="fail" if failed else "pass",
        threshold=threshold,
        observed=value,
        segment=segment,
        message=msg,
    )


def _check_relative(
    rule: GateRule, inputs: GateInputs, observed: float, base: float | None, threshold: float
) -> RuleResult:
    common = {
        "rule_id": rule.id,
        "metric": rule.metric,
        "severity": rule.severity,
        "threshold": threshold,
        "observed": observed,
        "baseline": base,
    }
    if rule.metric.startswith("cost") and inputs.cost_unknown_cases:
        n = inputs.cost_unknown_cases
        return RuleResult(**common, status="missing_data", message=f"{n} case(s) used an unpriced model")
    if not base:
        return RuleResult(**common, status="not_applicable", message="baseline is zero or missing")
    rel = (observed - base) / abs(base)
    status: Status = "pass" if rel <= threshold else "fail"
    message = f"{rule.metric} {base:.6g} -> {observed:.6g} ({rel:+.1%}); max allowed +{threshold:.0%}"
    return RuleResult(**common, status=status, message=message)


def evaluate_gates(
    config: GateConfig,
    inputs: GateInputs,
    *,
    waivers: dict[str, str] | None = None,
    overrides: dict[str, float] | None = None,
) -> GateResult:
    waivers = waivers or {}
    results: list[RuleResult] = []
    for rule in config.rules:
        if rule.applies_to and inputs.task_type not in rule.applies_to:
            results.append(
                RuleResult(
                    rule_id=rule.id,
                    metric=rule.metric,
                    severity=rule.severity,
                    status="not_applicable",
                    threshold=rule.threshold,
                    message=f"rule applies to {rule.applies_to}",
                )
            )
            continue
        threshold = float(rule.threshold or 0.0)
        if rule.per_segment:
            for seg in inputs.segments:
                if seg.key not in rule.per_segment or seg.result.metric != rule.metric:
                    continue
                label = f"{seg.key}={seg.value}"
                if seg.small_sample:
                    results.append(
                        RuleResult(
                            rule_id=rule.id,
                            metric=rule.metric,
                            severity=rule.severity,
                            status="not_applicable",
                            threshold=threshold,
                            segment=label,
                            message=f"n={seg.n} < min_segment_size={inputs.min_segment_size}; reported only",
                        )
                    )
                    continue
                results.append(_check_drop(rule, seg.result.delta, label))
            continue
        if rule.type == "max_drop":
            delta = inputs.deltas.get(rule.metric)
            result = (
                _check_drop(rule, delta)
                if delta is not None
                else RuleResult(
                    rule_id=rule.id,
                    metric=rule.metric,
                    severity=rule.severity,
                    status="missing_data",
                    threshold=threshold,
                    message=f"metric {rule.metric} not present in both runs",
                )
            )
        else:
            observed = inputs.candidate.get(rule.metric)
            base = inputs.baseline.get(rule.metric)
            ci = inputs.candidate_ci.get(rule.metric)
            if rule.decision != "point" and ci is not None and rule.type in ("min_value", "max_value"):
                observed = _pick(ci, rule.decision, bad_low=rule.type == "min_value")
            if observed is None:
                result = RuleResult(
                    rule_id=rule.id,
                    metric=rule.metric,
                    severity=rule.severity,
                    status="missing_data",
                    threshold=threshold,
                    baseline=base,
                    message=(
                        f"no value for {rule.metric} "
                        "(no applicable cases, cached-only latency or unpriced model?)"
                    ),
                )
            elif rule.type == "min_value":
                ok = observed >= threshold
                result = RuleResult(
                    rule_id=rule.id,
                    metric=rule.metric,
                    severity=rule.severity,
                    status="pass" if ok else "fail",
                    threshold=threshold,
                    observed=observed,
                    baseline=base,
                    message=f"{rule.metric}={observed:.4f} must be >= {threshold}",
                )
            elif rule.type == "max_value":
                ok = observed <= threshold
                result = RuleResult(
                    rule_id=rule.id,
                    metric=rule.metric,
                    severity=rule.severity,
                    status="pass" if ok else "fail",
                    threshold=threshold,
                    observed=observed,
                    baseline=base,
                    message=f"{rule.metric}={observed:.4f} must be <= {threshold}",
                )
            else:  # max_relative_increase
                result = _check_relative(rule, inputs, observed, base, threshold)
        if result.status == "fail" and rule.id in waivers:
            if rule.waivable and waivers[rule.id].strip():
                result = result.model_copy(
                    update={"status": "waived", "message": f"{result.message} -- WAIVED: {waivers[rule.id]}"}
                )
            else:
                result = result.model_copy(
                    update={"message": f"{result.message} (waiver rejected: rule not waivable)"}
                )
        results.append(result)
    failed = [r for r in results if r.status in ("fail", "missing_data")]
    if any(r.severity == "block" for r in failed):
        decision: Literal["pass", "warn", "block"] = "block"
    elif failed:
        decision = "warn"
    else:
        decision = "pass"
    return GateResult(
        profile=config.profile, decision=decision, results=results, overrides=overrides or {}, waivers=waivers
    )
