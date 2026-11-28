"""Evaluation Dataset Registry.

Invariants enforced here (and tested in ``tests/unit/test_datasets.py``):

1. A dataset version is identified by ``name@MAJOR.MINOR.PATCH``.
2. Drafts may be overwritten. Approved versions may not: writing different content to an
   approved ref raises :class:`ImmutableDatasetError`; writing the *same* content is a no-op
   (idempotent re-publication from CI).
3. Approval requires every case to be reviewed (``approved`` or ``deprecated``), no residual
   PII according to the anonymizer and an explicit approver identity. It freezes
   ``content_hash``.
4. Loading an approved version recomputes the hash; a mismatch means the stored payload was
   tampered with and is refused.
5. Changes after approval go to a new version (``derive``), never in place.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import yaml
from sqlalchemy import select
from sqlalchemy.engine import Engine

from evalbench.datasets.anonymize import Anonymizer
from evalbench.datasets.schema import DatasetVersion, EvalCase, ReviewStatus
from evalbench.db import DatasetRow, make_session_factory
from evalbench.errors import DatasetValidationError, ImmutableDatasetError


class DatasetStore(Protocol):
    def read(self, name: str, version: str) -> DatasetVersion | None: ...
    def write(self, dataset: DatasetVersion) -> None: ...
    def refs(self) -> list[tuple[str, str]]: ...


class FileDatasetStore:
    """``<root>/<name>/<version>.json``. Good for Git-reviewed datasets and offline demos."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, name: str, version: str) -> Path:
        return self.root / name / f"{version}.json"

    def read(self, name: str, version: str) -> DatasetVersion | None:
        path = self._path(name, version)
        if not path.exists():
            return None
        return DatasetVersion.model_validate_json(path.read_text(encoding="utf-8"))

    def write(self, dataset: DatasetVersion) -> None:
        path = self._path(dataset.name, dataset.version)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def refs(self) -> list[tuple[str, str]]:
        if not self.root.exists():
            return []
        return sorted((p.parent.name, p.stem) for p in self.root.glob("*/*.json"))


class SqlDatasetStore:
    """PostgreSQL (or SQLite) backed store; the JSON payload is the source of truth."""

    def __init__(self, engine: Engine) -> None:
        self._sessions = make_session_factory(engine)

    def read(self, name: str, version: str) -> DatasetVersion | None:
        with self._sessions() as s:
            row = s.scalar(select(DatasetRow).where(DatasetRow.name == name, DatasetRow.version == version))
            return None if row is None else DatasetVersion.model_validate(row.payload)

    def write(self, dataset: DatasetVersion) -> None:
        payload = dataset.model_dump(mode="json")
        with self._sessions.begin() as s:
            row = s.scalar(
                select(DatasetRow).where(
                    DatasetRow.name == dataset.name, DatasetRow.version == dataset.version
                )
            )
            if row is None:
                s.add(
                    DatasetRow(
                        name=dataset.name,
                        version=dataset.version,
                        status=dataset.status.value,
                        content_hash=dataset.content_hash,
                        payload=payload,
                    )
                )
            else:
                row.status = dataset.status.value
                row.content_hash = dataset.content_hash
                row.payload = payload

    def refs(self) -> list[tuple[str, str]]:
        with self._sessions() as s:
            return sorted((r.name, r.version) for r in s.scalars(select(DatasetRow)))


def parse_ref(ref: str) -> tuple[str, str]:
    name, sep, version = ref.partition("@")
    if not sep or not name or not version:
        raise DatasetValidationError(f"dataset ref must look like name@1.0.0, got {ref!r}")
    return name, version


def load_dataset_file(path: Path) -> DatasetVersion:
    """Load an authored YAML/JSON dataset file (the human-editable source format)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return DatasetVersion.model_validate(raw)
    except ValueError as exc:
        raise DatasetValidationError(f"{path}: {exc}") from exc


class DatasetRegistry:
    def __init__(self, store: DatasetStore, anonymizer: Anonymizer) -> None:
        self.store = store
        self.anonymizer = anonymizer

    # -- writes ---------------------------------------------------------------------------------
    def save_draft(self, dataset: DatasetVersion, *, anonymize: bool = True) -> DatasetVersion:
        if dataset.status != ReviewStatus.DRAFT:
            raise DatasetValidationError("save_draft only accepts drafts; use publish() for approved data")
        existing = self.store.read(dataset.name, dataset.version)
        if existing is not None and existing.status != ReviewStatus.DRAFT:
            raise ImmutableDatasetError(f"{dataset.ref} is {existing.status}; create a new version")
        if anonymize:
            dataset = dataset.model_copy(
                update={"cases": tuple(self.anonymizer.anonymize_case(c) for c in dataset.cases)}
            )
        self.store.write(dataset)
        return dataset

    def approve(self, name: str, version: str, *, approved_by: str) -> DatasetVersion:
        if not approved_by.strip():
            raise DatasetValidationError("approval requires an approver identity")
        dataset = self.get(name, version)
        if dataset.status == ReviewStatus.APPROVED:
            return dataset
        if dataset.status == ReviewStatus.DEPRECATED:
            raise ImmutableDatasetError(f"{dataset.ref} is deprecated")
        self.validate_for_approval(dataset)
        approved = dataset.model_copy(
            update={
                "status": ReviewStatus.APPROVED,
                "approved_by": approved_by,
                "approved_at": datetime.now(UTC),
                "content_hash": dataset.compute_hash(),
            }
        )
        self.store.write(approved)
        return approved

    def publish(self, dataset: DatasetVersion, *, approved_by: str) -> DatasetVersion:
        """Idempotently publish an approved dataset authored in Git (used by CI and the demo)."""
        existing = self.store.read(dataset.name, dataset.version)
        content_hash = dataset.compute_hash()
        if existing is not None and existing.status != ReviewStatus.DRAFT:
            if existing.content_hash != content_hash:
                raise ImmutableDatasetError(
                    f"{dataset.ref} is already {existing.status} with hash {existing.content_hash[:12]}"
                    f"; the new content hashes to {content_hash[:12]}. Bump the version instead."
                    if existing.content_hash
                    else f"{dataset.ref} is already {existing.status}"
                )
            return existing
        draft = dataset.model_copy(update={"status": ReviewStatus.DRAFT, "content_hash": None})
        self.store.write(draft)
        return self.approve(dataset.name, dataset.version, approved_by=approved_by)

    def deprecate(self, name: str, version: str) -> DatasetVersion:
        dataset = self.get(name, version)
        deprecated = dataset.model_copy(update={"status": ReviewStatus.DEPRECATED})
        self.store.write(deprecated)
        return deprecated

    def derive(
        self, name: str, version: str, *, new_version: str, cases: tuple[EvalCase, ...]
    ) -> DatasetVersion:
        """Start a new draft from an existing version. The source stays untouched."""
        base = self.get(name, version)
        if self.store.read(name, new_version) is not None:
            raise ImmutableDatasetError(f"{name}@{new_version} already exists")
        draft = DatasetVersion(
            name=name,
            version=new_version,
            task_type=base.task_type,
            description=base.description,
            provenance=f"derived from {base.ref}",
            cases=cases,
        )
        return self.save_draft(draft)

    # -- reads ----------------------------------------------------------------------------------
    def get(self, name: str, version: str) -> DatasetVersion:
        dataset = self.store.read(name, version)
        if dataset is None:
            raise DatasetValidationError(f"dataset {name}@{version} not found")
        if dataset.status != ReviewStatus.DRAFT and dataset.content_hash != dataset.compute_hash():
            raise ImmutableDatasetError(
                f"{dataset.ref}: stored content does not match its approved hash (tampering?)"
            )
        return dataset

    def get_ref(self, ref: str) -> DatasetVersion:
        return self.get(*parse_ref(ref))

    def list(self) -> list[DatasetVersion]:
        return [d for n, v in self.store.refs() if (d := self.store.read(n, v)) is not None]

    # -- validation -----------------------------------------------------------------------------
    def validate_for_approval(self, dataset: DatasetVersion) -> None:
        problems: list[str] = []
        unreviewed = [c.case_id for c in dataset.cases if c.review_status == ReviewStatus.DRAFT]
        if unreviewed:
            problems.append(f"cases still in draft: {unreviewed}")
        active = [c for c in dataset.cases if c.review_status == ReviewStatus.APPROVED]
        if not active:
            problems.append("no approved cases")
        for case in dataset.cases:
            for field, finding in self.anonymizer.case_findings(case):
                problems.append(f"{case.case_id}.{field}: possible {finding.kind} left unredacted")
        if problems:
            raise DatasetValidationError("; ".join(problems))


def active_cases(dataset: DatasetVersion) -> list[EvalCase]:
    """Cases that participate in runs (deprecated cases stay for history only)."""
    return [c for c in dataset.cases if c.review_status == ReviewStatus.APPROVED]
