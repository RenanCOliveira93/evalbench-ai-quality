# Developer shortcuts. Requires uv (https://docs.astral.sh/uv/). `make help` lists targets.
UV ?= uv
COMPOSE ?= docker compose -f infra/docker-compose.yml
PY := $(UV) run

.PHONY: help install lint typecheck test test-integration cov verify demo serve up down logs jenkins-up benchmark clean

help:  ## Show targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-18s %s\n", $$1, $$2}'

install:  ## Create .venv with all extras and dev tools
	$(UV) sync --frozen

lint:  ## ruff lint + format check
	$(PY) ruff check src tests scripts && $(PY) ruff format --check src tests scripts

typecheck:  ## mypy --strict
	$(PY) mypy

verify:  ## Approved datasets and published rubrics were not edited in place
	$(PY) evalbench dataset verify && $(PY) evalbench rubric verify

test:  ## Unit tests (offline, no keys)
	$(PY) pytest -m "not integration"

cov:  ## Unit tests with coverage report
	$(PY) pytest -m "not integration" --cov --cov-report=term-missing:skip-covered

test-integration:  ## Integration tests against the Compose stack (make up first)
	EVALBENCH_IT_DATABASE_URL=postgresql+psycopg://evalbench:evalbench@localhost:5433/evalbench \
	EVALBENCH_IT_REDIS_URL=redis://localhost:6380/1 \
	EVALBENCH_IT_MLFLOW_URI=http://localhost:5001 \
	$(PY) pytest -m integration -v

demo:  ## Offline end-to-end demo: 3 apps A/B + one blocked regression
	EVALBENCH_MOCK_LATENCY_SCALE=1.0 $(PY) evalbench demo --out reports/out

benchmark:  ## Reproducible benchmark (fresh database, fixed seed) -> docs/benchmark-results.json
	$(PY) python scripts/benchmark.py

serve:  ## API on http://127.0.0.1:8000
	$(PY) evalbench serve

up:  ## Start the full stack (API, worker, Postgres, Redis, MinIO, MLflow, OTel, Jaeger, Prometheus, Grafana)
	$(COMPOSE) up -d --build

jenkins-up:  ## Also start the local Jenkins controller (profile "ci")
	$(COMPOSE) --profile ci up -d --build jenkins

down:  ## Stop the stack
	$(COMPOSE) --profile ci down

logs:
	$(COMPOSE) logs -f api worker

clean:
	rm -rf .evalbench reports/out reports/smoke .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml
