"""Git-reviewed approval lock: ``data/datasets/lock.json``.

Approval is a human decision, so it is recorded where humans review changes: in the
repository. ``evalbench dataset approve <file> --by <name>`` validates the file (schema,
every case reviewed, no residual PII) and pins its content hash with the approver. The pin
arrives in a pull request like any other change.

From then on the file is immutable: ``evalbench dataset verify`` (Jenkins lint stage) fails
when a pinned file's content no longer matches its hash, and the registry refuses to publish
it. Changes go into a new version file.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from evalbench.datasets.registry import DatasetRegistry, load_dataset_file
from evalbench.datasets.schema import DatasetVersion
from evalbench.errors import DatasetValidationError, ImmutableDatasetError

LOCK_NAME = "lock.json"


class LockEntry(BaseModel):
    content_hash: str
    approved_by: str
    approved_at: str
    file: str


class DatasetLock(BaseModel):
    datasets: dict[str, LockEntry] = {}

    @classmethod
    def load(cls, root: Path) -> DatasetLock:
        path = root / LOCK_NAME
        return cls.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else cls()

    def save(self, root: Path) -> None:
        (root / LOCK_NAME).write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def dataset_files(root: Path) -> list[Path]:
    return sorted(root.glob("*/*.yaml"))


def approve_file(path: Path, root: Path, registry: DatasetRegistry, *, approved_by: str) -> LockEntry:
    if not approved_by.strip():
        raise DatasetValidationError("approval requires --by <name>")
    dataset = load_dataset_file(path)
    registry.validate_for_approval(dataset)
    lock = DatasetLock.load(root)
    content_hash = dataset.compute_hash()
    existing = lock.datasets.get(dataset.ref)
    if existing is not None:
        if existing.content_hash != content_hash:
            raise ImmutableDatasetError(
                f"{dataset.ref} is already approved with a different hash; bump the version"
            )
        return existing
    entry = LockEntry(
        content_hash=content_hash,
        approved_by=approved_by,
        approved_at=datetime.now(UTC).isoformat(timespec="seconds"),
        file=str(path.relative_to(root)),
    )
    lock.datasets[dataset.ref] = entry
    lock.save(root)
    return entry


def verify(root: Path) -> tuple[list[str], list[str]]:
    """Return (errors, notices). Errors: approved files edited in place, or missing files."""
    lock = DatasetLock.load(root)
    errors: list[str] = []
    notices: list[str] = []
    seen: set[str] = set()
    for path in dataset_files(root):
        dataset = load_dataset_file(path)
        seen.add(dataset.ref)
        entry = lock.datasets.get(dataset.ref)
        if entry is None:
            notices.append(f"{dataset.ref} ({path.name}) is a draft: not approved, cannot be used by gates")
        elif entry.content_hash != dataset.compute_hash():
            errors.append(
                f"{dataset.ref} changed after approval by {entry.approved_by}; create a new version"
            )
    for ref in lock.datasets:
        if ref not in seen:
            errors.append(f"{ref} is approved in {LOCK_NAME} but its file is missing")
    return errors, notices


def sync(root: Path, registry: DatasetRegistry) -> list[DatasetVersion]:
    """Publish every approved (locked) dataset file into the registry. Idempotent."""
    lock = DatasetLock.load(root)
    published = []
    for path in dataset_files(root):
        dataset = load_dataset_file(path)
        entry = lock.datasets.get(dataset.ref)
        if entry is None:
            continue
        if entry.content_hash != dataset.compute_hash():
            raise ImmutableDatasetError(f"{dataset.ref} changed after approval; refusing to publish")
        published.append(registry.publish(dataset, approved_by=entry.approved_by))
    return published
