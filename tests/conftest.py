from __future__ import annotations

import os
from pathlib import Path

import pytest

from evalbench.config import Settings
from evalbench.services import Services, build_services
from evalbench.workflows import sync_datasets

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # config/, data/ and rubrics/ are resolved relative to the repository root

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# Never let a developer's real keys or infrastructure leak into unit tests. The EVALBENCH_IT_*
# switches are kept: they only opt in to the integration suite (tests/integration).
for var in list(os.environ):
    if var.startswith("EVALBENCH_") and not var.startswith("EVALBENCH_IT_"):
        os.environ.pop(var)


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "database_url": f"sqlite:///{tmp_path / 'evalbench.db'}",
        "work_dir": tmp_path / "work",
        "bootstrap_resamples": 500,
        "anonymization_salt": "test-salt",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type,call-arg]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def services(settings: Settings) -> Services:
    svc = build_services(settings)
    sync_datasets(svc)
    return svc
