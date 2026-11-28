"""The evaluation case contract.

A *case* is one question/task with everything needed to grade the answer without asking the
system under test: reference answer, indispensable facts, forbidden claims, expected tools,
valid sources and tags for segmentation.

A *dataset version* is an ordered set of cases with a lifecycle::

    draft --approve()--> approved --deprecate()--> deprecated

Only drafts can be edited. Approval freezes the content hash; after that the version is
immutable and any change must become a new version (see ``registry.py``).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evalbench.hashing import sha256_hex

CASE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,63}$")
SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")
REQUIRED_TAG_KEYS = ("language", "difficulty", "domain", "risk")


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    APPROVED = "approved"
    DEPRECATED = "deprecated"


class Split(StrEnum):
    """Development to iterate, validation to tune, test frozen for the final decision."""

    DEV = "dev"
    VALIDATION = "validation"
    TEST = "test"


class TaskType(StrEnum):
    RAG = "rag"
    AGENT = "agent"
    CLASSIFIER = "classifier"


class Risk(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ExpectedToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """One gold case. Field names follow the evaluation contract in ``docs/dataset-contract.md``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(description="Stable identifier; never reused for a different question.")
    input: str = Field(min_length=1, description="Question or task given to the application.")
    expected_answer: str | None = Field(None, description="Reference answer, when one exists.")
    expected_facts: tuple[str, ...] = Field((), description="Facts the answer must contain.")
    forbidden_claims: tuple[str, ...] = Field((), description="Claims the answer must not make.")
    expected_tools: tuple[ExpectedToolCall, ...] = Field((), description="Tool calls an agent must make.")
    expected_label: str | None = Field(None, description="Gold label for classification tasks.")
    allowed_sources: tuple[str, ...] = Field((), description="Document ids that may be cited.")
    relevant_doc_ids: tuple[str, ...] = Field((), description="Documents a retriever should return.")
    should_escalate: bool | None = Field(None, description="Whether an agent must hand off to a human.")
    tags: dict[str, str] = Field(default_factory=dict, description="language, difficulty, domain, risk...")
    weight: float = Field(1.0, gt=0, le=10, description="Importance of the case in weighted means.")
    split: Split = Split.TEST
    review_status: ReviewStatus = ReviewStatus.DRAFT
    notes: str | None = None

    @field_validator("case_id")
    @classmethod
    def _valid_case_id(cls, value: str) -> str:
        if not CASE_ID_PATTERN.match(value):
            raise ValueError(f"case_id {value!r} must match {CASE_ID_PATTERN.pattern}")
        return value

    @field_validator("tags")
    @classmethod
    def _required_tags(cls, value: dict[str, str]) -> dict[str, str]:
        missing = [k for k in REQUIRED_TAG_KEYS if k not in value]
        if missing:
            raise ValueError(f"missing required tags: {missing}")
        if value["risk"] not in {r.value for r in Risk}:
            raise ValueError(f"risk tag must be one of {[r.value for r in Risk]}")
        return value

    @property
    def risk(self) -> Risk:
        return Risk(self.tags["risk"])

    @property
    def is_critical(self) -> bool:
        return self.risk in (Risk.HIGH, Risk.CRITICAL)


class DatasetVersion(BaseModel):
    """An immutable-after-approval snapshot of cases for one task type."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    version: str
    task_type: TaskType
    description: str = ""
    status: ReviewStatus = ReviewStatus.DRAFT
    cases: tuple[EvalCase, ...]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    approved_by: str | None = None
    approved_at: datetime | None = None
    content_hash: str | None = Field(None, description="Frozen at approval; covers cases + identity.")
    provenance: str = Field("", description="Where the cases came from (experts, anonymized logs...).")

    @field_validator("version")
    @classmethod
    def _semver(cls, value: str) -> str:
        if not SEMVER_PATTERN.match(value):
            raise ValueError("version must be semantic (MAJOR.MINOR.PATCH)")
        return value

    @model_validator(mode="after")
    def _unique_case_ids(self) -> DatasetVersion:
        ids = [c.case_id for c in self.cases]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate case_id(s): {dupes}")
        if not self.cases:
            raise ValueError("a dataset version needs at least one case")
        return self

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    def compute_hash(self) -> str:
        """Hash of identity + cases. Dataset lifecycle metadata (status, approver) is excluded."""
        payload = {
            "name": self.name,
            "version": self.version,
            "task_type": self.task_type.value,
            "cases": [c.model_dump(mode="json") for c in self.cases],
        }
        return sha256_hex(payload)

    def filter(self, *, split: Split | None = None, tags: dict[str, str] | None = None) -> list[EvalCase]:
        selected = list(self.cases)
        if split is not None:
            selected = [c for c in selected if c.split == split]
        for key, value in (tags or {}).items():
            selected = [c for c in selected if c.tags.get(key) == value]
        return selected
