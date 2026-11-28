"""Idempotency keys.

    config_hash = sha256(canonical JSON of everything that can change *what is measured*)
    run_key     = sha256(dataset_ref, dataset_hash, application, application_version, config_hash)

Submitting the same run twice -- a Jenkins retry, a double click in the UI, a crashed worker
picking the job up again -- returns the existing run instead of paying for it again.
Cases already stored for an unfinished run are skipped on resume.

What goes into ``config_hash``: the application config (retrieval mode, ``top_k``, prompt
version, model override...), the effective provider/model and generation temperature, the
judge setup (provider, model, temperature, rubric versions, panel), the metric suite
version, case filters and an optional ``run_salt``.

What deliberately does not: operational knobs (``concurrency_limit``, ``timeout_seconds``,
``max_retries``, budget). They change *how* a run executes, not *what* it measures. If you
need a separate run after changing them (e.g. to measure timeout behaviour), set
``run_salt``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from evalbench.hashing import sha256_hex


class RunIdentity(BaseModel):
    dataset_ref: str
    dataset_hash: str
    application: str
    application_version: str
    config_hash: str
    fingerprint: dict[str, Any]

    @property
    def run_key(self) -> str:
        return sha256_hex(
            {
                "dataset_ref": self.dataset_ref,
                "dataset_hash": self.dataset_hash,
                "application": self.application,
                "application_version": self.application_version,
                "config_hash": self.config_hash,
            }
        )


def make_identity(
    *,
    dataset_ref: str,
    dataset_hash: str,
    application: str,
    application_version: str,
    fingerprint: dict[str, Any],
) -> RunIdentity:
    return RunIdentity(
        dataset_ref=dataset_ref,
        dataset_hash=dataset_hash,
        application=application,
        application_version=application_version,
        config_hash=sha256_hex(fingerprint),
        fingerprint=fingerprint,
    )
