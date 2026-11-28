"""Result store: the record of real executions (PostgreSQL in Compose, SQLite offline)."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from evalbench.db import CaseResultRow, RunRow, make_session_factory
from evalbench.runners.models import CaseResult, CaseStatus, RunRecord, RunStatus, RunSummary


class ResultStore:
    def __init__(self, engine: Engine) -> None:
        self._sessions = make_session_factory(engine)

    @staticmethod
    def _to_record(row: RunRow) -> RunRecord:
        return RunRecord(
            run_key=row.run_key,
            dataset_ref=row.dataset_ref,
            dataset_hash=row.dataset_hash,
            application=row.application,
            application_version=row.application_version,
            config_hash=row.config_hash,
            config=row.config,
            status=RunStatus(row.status),
            summary=RunSummary.model_validate(row.summary) if row.summary else None,
            started_at=row.started_at,
            finished_at=row.finished_at,
            total_cost_usd=row.total_cost_usd,
        )

    def get_run(self, run_key: str) -> RunRecord | None:
        with self._sessions() as s:
            row = s.get(RunRow, run_key)
            return None if row is None else self._to_record(row)

    def list_runs(self, application: str | None = None, limit: int = 100) -> list[RunRecord]:
        with self._sessions() as s:
            q = select(RunRow).order_by(RunRow.started_at.desc()).limit(limit)
            if application:
                q = q.where(RunRow.application == application)
            return [self._to_record(r) for r in s.scalars(q)]

    def create_run(self, record: RunRecord) -> RunRecord:
        """Insert-if-absent. Two workers racing on the same key end with one row."""
        try:
            with self._sessions.begin() as s:
                s.add(
                    RunRow(
                        run_key=record.run_key,
                        dataset_ref=record.dataset_ref,
                        dataset_hash=record.dataset_hash,
                        application=record.application,
                        application_version=record.application_version,
                        config_hash=record.config_hash,
                        status=record.status.value,
                        config=record.config,
                        summary={},
                    )
                )
        except IntegrityError:
            pass
        existing = self.get_run(record.run_key)
        assert existing is not None
        return existing

    def set_status(self, run_key: str, status: RunStatus) -> None:
        with self._sessions.begin() as s:
            row = s.get(RunRow, run_key)
            if row is not None:
                row.status = status.value

    def finish_run(
        self, run_key: str, status: RunStatus, summary: RunSummary, total_cost_usd: float
    ) -> RunRecord:
        with self._sessions.begin() as s:
            row = s.get(RunRow, run_key)
            assert row is not None
            row.status = status.value
            row.summary = summary.model_dump(mode="json")
            row.finished_at = datetime.now(UTC)
            row.total_cost_usd = total_cost_usd
        record = self.get_run(run_key)
        assert record is not None
        return record

    def save_case_result(self, result: CaseResult) -> None:
        payload = result.model_dump(mode="json")
        with self._sessions.begin() as s:
            row = s.scalar(
                select(CaseResultRow).where(
                    CaseResultRow.run_key == result.run_key, CaseResultRow.case_id == result.case_id
                )
            )
            if row is None:
                s.add(
                    CaseResultRow(
                        run_key=result.run_key,
                        case_id=result.case_id,
                        status=result.status.value,
                        error_type=result.error_type,
                        attempts=result.attempts,
                        trace_id=result.trace_id,
                        payload=payload,
                    )
                )
            else:
                row.status = result.status.value
                row.error_type = result.error_type
                row.attempts = result.attempts
                row.trace_id = result.trace_id
                row.payload = payload

    def case_results(self, run_key: str) -> list[CaseResult]:
        with self._sessions() as s:
            rows = s.scalars(
                select(CaseResultRow).where(CaseResultRow.run_key == run_key).order_by(CaseResultRow.case_id)
            )
            return [CaseResult.model_validate(r.payload) for r in rows]

    def succeeded_case_ids(self, run_key: str) -> set[str]:
        with self._sessions() as s:
            rows = s.scalars(
                select(CaseResultRow.case_id).where(
                    CaseResultRow.run_key == run_key, CaseResultRow.status == CaseStatus.SUCCEEDED.value
                )
            )
            return set(rows)
