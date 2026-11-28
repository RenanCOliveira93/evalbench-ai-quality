from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from evalbench.api.app import create_app
from evalbench.cli import app as cli_app
from evalbench.config import Settings, get_settings
from evalbench.services import Services


@pytest.fixture
def client(services: Services) -> TestClient:
    with TestClient(create_app(services)) as c:
        yield c  # type: ignore[misc]


def wait_for(client: TestClient, url: str, done: str = "done", timeout: float = 20) -> dict:  # type: ignore[type-arg]
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(url).json()
        if body.get("state") in (done, "failed") or body.get("status") == "completed" or "report_id" in body:
            return body
        time.sleep(0.05)
    raise AssertionError(f"timeout waiting for {url}")


class TestApi:
    def test_health_and_metrics(self, client: TestClient) -> None:
        assert client.get("/health").json()["provider"] == "mock"
        assert "evalbench_cases_total" in client.get("/metrics").text

    def test_datasets(self, client: TestClient) -> None:
        refs = {d["ref"] for d in client.get("/datasets").json()}
        assert {"nexus-faq@1.0.0", "support-agent@1.0.0", "support-intents@1.0.0"} <= refs
        assert client.get("/datasets/nexus-faq/1.0.0").json()["status"] == "approved"

    def test_draft_create_anonymizes_and_approve(self, client: TestClient) -> None:
        draft = {
            "name": "tickets",
            "version": "0.1.0",
            "task_type": "classifier",
            "cases": [
                {
                    "case_id": "t-1",
                    "input": "mail joe@example.com",
                    "expected_label": "account",
                    "review_status": "approved",
                    "tags": {"language": "en", "difficulty": "easy", "domain": "account", "risk": "low"},
                }
            ],
        }
        assert client.post("/datasets", json=draft).json()["anonymized"]
        assert "<EMAIL_" in client.get("/datasets/tickets/0.1.0").json()["cases"][0]["input"]
        approved = client.post("/datasets/tickets/0.1.0/approve", json={"approved_by": "alice"}).json()
        assert approved["status"] == "approved"
        assert client.post("/datasets", json={**draft, "version": "0.1.0"}).status_code == 409

    def test_async_run_is_idempotent(self, client: TestClient) -> None:
        spec = {"dataset_ref": "support-intents@1.0.0", "application": "classifier", "version": "B"}
        first = client.post("/runs", json=spec)
        assert first.status_code == 202
        key = first.json()["run_key"]
        body = wait_for(client, f"/runs/{key}")
        assert body["status"] == "completed"
        again = client.post("/runs", json=spec).json()
        assert again["run_key"] == key and again["reused"]
        cases = client.get(f"/runs/{key}/cases").json()
        assert len(cases) == 30 and "spans" not in cases[0]
        assert client.get("/runs").json()

    def test_comparison_and_html(self, client: TestClient) -> None:
        job = client.post("/comparisons", json={"application": "rag_faq", "candidate_version": "C"}).json()
        body = wait_for(client, f"/comparisons/{job['job_id']}")
        assert (
            body.get("gate", {}).get("decision") == "block"
            or body.get("result", {}).get("decision") == "block"
        )
        assert "BLOCK" in client.get(f"/comparisons/{job['job_id']}/report.html").text
        assert client.get("/comparisons/unknown").status_code == 404

    def test_blind_review_flow(self, client: TestClient) -> None:
        batch = client.post(
            "/reviews/batches", json={"application": "rag_faq", "candidate_version": "B", "size": 2}
        ).json()["batch_id"]
        page = client.get(f"/review?batch={batch}&reviewer=ana").text
        assert "Blind review" in page and "rag_faq" not in page
        for reviewer in ("ana", "bia"):
            while not (
                nxt := client.get(f"/reviews/batches/{batch}/next", params={"reviewer": reviewer}).json()
            )["done"]:
                assert "version" not in str(nxt["item"])
                assert (
                    client.post(
                        f"/reviews/{nxt['review_id']}/labels", json={"reviewer": reviewer, "value": "1"}
                    ).status_code
                    == 200
                )
        revealed = client.get(f"/reviews/batches/{batch}/reveal").json()
        assert len(revealed) == 2 and revealed[0]["sealed_key"]["candidate_version"] == "B"

    def test_calibration_endpoint(self, client: TestClient) -> None:
        batch = client.post("/reviews/batches", json={"application": "rag_faq", "size": 3}).json()["batch_id"]
        assert client.get(f"/reviews/batches/{batch}/calibration").status_code == 409  # not complete
        for reviewer in ("ana", "bia"):
            while not (
                nxt := client.get(f"/reviews/batches/{batch}/next", params={"reviewer": reviewer}).json()
            )["done"]:
                client.post(f"/reviews/{nxt['review_id']}/labels", json={"reviewer": reviewer, "value": "5"})
        report = client.get(f"/reviews/batches/{batch}/calibration", params={"rubric": "groundedness@1.0.0"})
        body = report.json()
        assert report.status_code == 200 and body["n_items"] == 3
        assert body["gating_allowed"] is False and any("adjudicated items" in r for r in body["reasons"])

    def test_unknown_run(self, client: TestClient) -> None:
        assert client.get("/runs/nope").status_code == 404


class TestCli:
    @pytest.fixture(autouse=True)
    def _env(self, settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EVALBENCH_DATABASE_URL", settings.database_url)
        monkeypatch.setenv("EVALBENCH_WORK_DIR", str(settings.work_dir))
        monkeypatch.setenv("EVALBENCH_BOOTSTRAP_RESAMPLES", "300")
        get_settings.cache_clear()

    def test_verify_commands(self) -> None:
        r = CliRunner().invoke(cli_app, ["dataset", "verify"])
        assert r.exit_code == 0 and "datasets ok" in r.output
        assert CliRunner().invoke(cli_app, ["rubric", "verify"]).exit_code == 0
        assert "nexus-faq@1.0.0" in CliRunner().invoke(cli_app, ["dataset", "list"]).output
        assert (
            "30 cases"
            in CliRunner()
            .invoke(cli_app, ["dataset", "validate", "data/datasets/nexus-faq/1.0.0.yaml"])
            .output
        )

    def test_compare_exit_codes(self, tmp_path: Path) -> None:
        ok = CliRunner().invoke(
            cli_app, ["compare", "classifier", "--candidate", "B", "--out", str(tmp_path), "--no-pairwise"]
        )
        assert ok.exit_code == 0, ok.output
        blocked = CliRunner().invoke(
            cli_app, ["compare", "rag_faq", "--candidate", "C", "--out", str(tmp_path)]
        )
        assert blocked.exit_code == 1 and "BLOCK" in blocked.output
        relaxed = CliRunner().invoke(
            cli_app,
            [
                "compare",
                "rag_faq",
                "--candidate",
                "C",
                "--out",
                str(tmp_path),
                "--threshold",
                "task_success_no_regression=0.5",
                "--no-pairwise",
            ],
        )
        assert relaxed.exit_code == 0, relaxed.output

    def test_run_and_anonymize(self, tmp_path: Path) -> None:
        r = CliRunner().invoke(cli_app, ["run", "classifier", "--version", "A"])
        assert r.exit_code == 0 and "task_success" in r.output
        src = tmp_path / "d.yaml"
        src.write_text(
            Path("data/datasets/support-intents/1.0.0.yaml")
            .read_text()
            .replace("I was charged twice", "I (ana@example.com) was charged twice")
        )
        out = tmp_path / "clean.yaml"
        assert (
            CliRunner().invoke(cli_app, ["dataset", "anonymize", str(src), "--out", str(out)]).exit_code == 0
        )
        assert "ana@example.com" not in out.read_text() and "<EMAIL_" in out.read_text()

    def test_bad_input(self) -> None:
        r = CliRunner().invoke(cli_app, ["compare", "nope", "--candidate", "B"])
        assert r.exit_code == 2
