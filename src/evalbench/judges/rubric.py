"""Versioned rubrics.

A rubric is the judge's grading contract: scale, anchored score descriptions with examples
and the pass threshold. Changing any word can move scores, so rubrics are versioned like
datasets: ``rubrics/<rubric_id>/<MAJOR.MINOR.PATCH>.yaml`` plus ``rubrics/rubrics.lock.json``
pinning the content hash of every published version. Editing a published file without
bumping the version makes :meth:`RubricRegistry.verify_lock` fail (a unit test and the
Jenkins lint stage run it).

Every verdict stores ``rubric_version`` (``id@version#hash8``) so scores from different
rubric versions are never silently compared.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalbench.errors import ConfigurationError
from evalbench.hashing import sha256_hex


class ScoreAnchor(BaseModel):
    model_config = ConfigDict(frozen=True)

    score: int
    label: str
    description: str
    example: str | None = None


class Rubric(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rubric_id: str
    version: str
    description: str
    applies_to: tuple[str, ...] = ("rag",)
    mode: str = Field("pointwise", pattern="^(pointwise|pairwise)$")
    scale_min: int = 1
    scale_max: int = 5
    pass_threshold: float = 4.0
    inputs: tuple[str, ...] = ("question", "answer")
    anchors: tuple[ScoreAnchor, ...] = ()
    instructions: str = ""

    @model_validator(mode="after")
    def _check(self) -> Rubric:
        if self.mode == "pointwise":
            scores = sorted(a.score for a in self.anchors)
            if scores != list(range(self.scale_min, self.scale_max + 1)):
                raise ValueError(f"{self.rubric_id}: anchors must cover every score in the scale")
            if not self.scale_min <= self.pass_threshold <= self.scale_max:
                raise ValueError("pass_threshold must lie inside the scale")
        return self

    @property
    def content_hash(self) -> str:
        return sha256_hex(self.model_dump(mode="json"))

    @property
    def ref(self) -> str:
        return f"{self.rubric_id}@{self.version}#{self.content_hash[:8]}"

    def normalize(self, score: float) -> float:
        return (score - self.scale_min) / (self.scale_max - self.scale_min)


class RubricRegistry:
    LOCK_FILE = "rubrics.lock.json"

    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: dict[tuple[str, str], Rubric] = {}

    def load(self, rubric_id: str, version: str) -> Rubric:
        key = (rubric_id, version)
        if key not in self._cache:
            path = self.root / rubric_id / f"{version}.yaml"
            if not path.exists():
                raise ConfigurationError(f"rubric {rubric_id}@{version} not found at {path}")
            self._cache[key] = Rubric.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return self._cache[key]

    def available(self) -> list[tuple[str, str]]:
        return sorted((p.parent.name, p.stem) for p in self.root.glob("*/*.yaml"))

    def lock(self) -> dict[str, str]:
        path = self.root / self.LOCK_FILE
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def write_lock(self) -> dict[str, str]:
        """Pin every rubric version not pinned yet. Never rewrites an existing pin."""
        current = self.lock()
        for rid, ver in self.available():
            current.setdefault(f"{rid}@{ver}", self.load(rid, ver).content_hash)
        (self.root / self.LOCK_FILE).write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return current

    def verify_lock(self) -> list[str]:
        """Return problems: published rubric files whose content no longer matches their pin."""
        problems: list[str] = []
        lock = self.lock()
        for rid, ver in self.available():
            pinned = lock.get(f"{rid}@{ver}")
            if pinned is None:
                problems.append(
                    f"{rid}@{ver} is not pinned in {self.LOCK_FILE} (run `evalbench rubric lock`)"
                )
            elif pinned != self.load(rid, ver).content_hash:
                problems.append(f"{rid}@{ver} was edited after publication; bump its version instead")
        return problems
