"""Experiment tracker interface. ``NullTracker`` offline, ``MlflowTracker`` when configured."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from evalbench.datasets.schema import DatasetVersion
from evalbench.runners.models import CaseResult, RunRecord

if TYPE_CHECKING:
    from evalbench.reports.comparison import ComparisonReport


class ExperimentTracker(Protocol):
    def log_run(
        self, record: RunRecord, results: Sequence[CaseResult], dataset: DatasetVersion
    ) -> str | None: ...

    def log_comparison(self, report: ComparisonReport, artifacts: Sequence[Path]) -> str | None: ...

    def mark_baseline(self, record: RunRecord) -> None: ...


class NullTracker:
    def log_run(
        self, record: RunRecord, results: Sequence[CaseResult], dataset: DatasetVersion
    ) -> str | None:
        return None

    def log_comparison(self, report: ComparisonReport, artifacts: Sequence[Path]) -> str | None:
        return None

    def mark_baseline(self, record: RunRecord) -> None:
        return None
