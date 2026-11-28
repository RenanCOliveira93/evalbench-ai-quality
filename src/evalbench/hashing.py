"""Canonical hashing.

Every identity in EvalBench (dataset content, rubric content, application config, run key)
is a SHA-256 over *canonical JSON*: sorted keys, no insignificant whitespace, UTF-8.
Two configs that differ only in key order or formatting produce the same hash; any semantic
change produces a different one.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel


def canonical_json(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_hex(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def short_hash(value: Any, length: int = 12) -> str:
    return sha256_hex(value)[:length]
