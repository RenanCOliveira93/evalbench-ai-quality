from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from tests.helpers import ScriptedProvider

from evalbench.adapters.applications.base import AppOutput
from evalbench.adapters.providers.base import CompletionRequest
from evalbench.adapters.providers.mock import MockProvider
from evalbench.datasets.schema import EvalCase
from evalbench.db import make_engine
from evalbench.errors import OutputParseError
from evalbench.judges.calibration import calibrate_pairwise, calibrate_pointwise
from evalbench.judges.human_review import HumanReviewService, ReviewLabel, stratified_sample
from evalbench.judges.judge import JudgePanel, LLMJudge, parse_json_object
from evalbench.judges.pairwise import PairwiseJudge, PairwiseVerdict
from evalbench.judges.rubric import Rubric, RubricRegistry
from evalbench.runners.models import CaseResult, CaseStatus

TAGS = {"language": "en", "difficulty": "easy", "domain": "x", "risk": "low"}
CASE = EvalCase(
    case_id="c-1",
    input="How much is Plus?",
    tags=TAGS,
    expected_facts=("Plus costs 4.99 USD",),
    expected_answer="4.99 USD",
)
CRIT = CASE.model_copy(update={"case_id": "c-2", "tags": {**TAGS, "risk": "critical"}})
GOOD = AppOutput(
    answer="Plus costs 4.99 USD per month. [kb-001]",
    context=["The Plus plan: Plus costs 4.99 USD per month."],
)
BAD = AppOutput(answer="I could not find this in the Nexus Sight documentation.")


@pytest.fixture
def rubrics() -> RubricRegistry:
    return RubricRegistry(Path("rubrics"))


class TestRubrics:
    def test_bundled_rubrics_pinned(self, rubrics: RubricRegistry) -> None:
        assert rubrics.verify_lock() == []

    def test_edit_after_publication_detected(self, tmp_path: Path) -> None:
        shutil.copytree("rubrics", tmp_path / "r")
        reg = RubricRegistry(tmp_path / "r")
        path = tmp_path / "r" / "groundedness" / "1.0.0.yaml"
        path.write_text(path.read_text().replace("Fully grounded", "Totally grounded"))
        assert any("edited after publication" in p for p in reg.verify_lock())

    def test_unpinned_version_reported_and_lock_never_rewrites(self, tmp_path: Path) -> None:
        shutil.copytree("rubrics", tmp_path / "r")
        src = tmp_path / "r" / "groundedness" / "1.0.0.yaml"
        (tmp_path / "r" / "groundedness" / "1.1.0.yaml").write_text(src.read_text().replace("1.0.0", "1.1.0"))
        reg = RubricRegistry(tmp_path / "r")
        assert any("not pinned" in p for p in reg.verify_lock())
        before = reg.lock()["groundedness@1.0.0"]
        reg.write_lock()
        assert reg.verify_lock() == [] and reg.lock()["groundedness@1.0.0"] == before

    def test_anchors_must_cover_scale(self) -> None:
        with pytest.raises(ValueError, match="anchors"):
            Rubric(rubric_id="x", version="1.0.0", description="d", anchors=())

    def test_ref_contains_hash(self, rubrics: RubricRegistry) -> None:
        r = rubrics.load("groundedness", "1.0.0")
        assert r.ref.startswith("groundedness@1.0.0#") and r.normalize(5) == 1.0


class TestPointwiseJudge:
    async def test_mock_judge_scores_and_structure(self, rubrics: RubricRegistry) -> None:
        judge = LLMJudge(MockProvider(), "mock-judge")
        good = await judge.evaluate(rubrics.load("answer_quality", "1.0.0"), CASE, GOOD)
        bad = await judge.evaluate(rubrics.load("answer_quality", "1.0.0"), CASE, BAD)
        assert good.passed and not bad.passed and good.score > bad.score
        assert (
            good.rubric_version.startswith("answer_quality@1.0.0#")
            and good.rationale
            and 0 <= good.uncertainty <= 1
        )

    async def test_prompt_is_blind(self, rubrics: RubricRegistry) -> None:
        seen: list[CompletionRequest] = []

        def capture(r: CompletionRequest) -> str:
            seen.append(r)
            return '{"score": 4, "rationale": "ok"}'

        await LLMJudge(ScriptedProvider([capture]), "j").evaluate(
            rubrics.load("groundedness", "1.0.0"), CASE, GOOD
        )
        prompt = " ".join(m.content for m in seen[0].messages)
        assert "rag_faq" not in prompt and "version" not in prompt.lower().replace("(v1.0.0)", "")

    async def test_repair_then_error(self, rubrics: RubricRegistry) -> None:
        rubric = rubrics.load("groundedness", "1.0.0")
        wrapped = await LLMJudge(
            ScriptedProvider(['Sure! {"score": 5, "rationale": "x"} hope it helps']), "j"
        ).evaluate(rubric, CASE, GOOD)
        assert wrapped.score == 5
        with pytest.raises(OutputParseError):
            await LLMJudge(ScriptedProvider(["no json"]), "j").evaluate(rubric, CASE, GOOD)
        with pytest.raises(OutputParseError, match="outside"):
            await LLMJudge(ScriptedProvider(['{"score": 9}']), "j").evaluate(rubric, CASE, GOOD)
        with pytest.raises(OutputParseError, match="numeric"):
            await LLMJudge(ScriptedProvider(['{"rationale": "x"}']), "j").evaluate(rubric, CASE, GOOD)

    def test_parse_rejects_arrays(self) -> None:
        with pytest.raises(OutputParseError):
            parse_json_object("[1, 2]")

    async def test_panel_used_only_for_critical_cases(self, rubrics: RubricRegistry) -> None:
        rubric = rubrics.load("groundedness", "1.0.0")
        j1 = LLMJudge(ScriptedProvider(['{"score": 5}']), "j1")
        j2 = LLMJudge(ScriptedProvider(['{"score": 2}']), "j2")
        j3 = LLMJudge(ScriptedProvider(['{"score": 3}']), "j3")
        panel = JudgePanel([j1, j2, j3])
        normal = await panel.evaluate(rubric, CASE, GOOD)
        critical = await panel.evaluate(rubric, CRIT, GOOD)
        assert normal.panel_scores == [5.0]
        assert critical.score == 3 and critical.disagreement == 3 and not critical.passed
        assert critical.judge_model == "j1+j2+j3"


class TestPairwise:
    async def test_order_randomized_but_reproducible(self) -> None:
        judge = PairwiseJudge(MockProvider(), "mock-judge", seed=7)
        orders = {judge.order_for(f"case-{i}") for i in range(40)}
        assert orders == {"AB", "BA"}
        assert judge.order_for("case-1") == PairwiseJudge(MockProvider(), "m", seed=7).order_for("case-1")

    async def test_winner_mapped_back_to_versions(self, rubrics: RubricRegistry) -> None:
        judge = PairwiseJudge(MockProvider(), "mock-judge")
        rubric = rubrics.load("pairwise_preference", "1.0.0")
        v = await judge.compare(rubric, CASE, GOOD, BAD)
        assert v.winner == "A" and v.consistent
        v2 = await judge.compare(rubric, CASE, BAD, GOOD)
        assert v2.winner == "B"

    async def test_position_bias_detected(self, rubrics: RubricRegistry) -> None:
        always_first = ScriptedProvider(['{"winner": "1", "rationale": "first is best"}'])
        v = await PairwiseJudge(always_first, "biased").compare(
            rubrics.load("pairwise_preference", "1.0.0"), CASE, GOOD, BAD
        )
        assert v.consistent is False and v.winner == "tie"

    async def test_invalid_winner(self, rubrics: RubricRegistry) -> None:
        with pytest.raises(OutputParseError):
            await PairwiseJudge(ScriptedProvider(['{"winner": "A"}']), "j").compare(
                rubrics.load("pairwise_preference", "1.0.0"), CASE, GOOD, BAD
            )


def result(cid: str, answer: str, critical: bool = False, run_key: str = "rk-a") -> CaseResult:
    return CaseResult(
        run_key=run_key,
        case_id=cid,
        status=CaseStatus.SUCCEEDED,
        output=AppOutput(answer=answer),
        critical=critical,
        tags=TAGS,
    )


class TestHumanReview:
    def setup_method(self) -> None:
        self.svc = HumanReviewService(make_engine("sqlite:///:memory:"))
        self.cases = {f"c-{i}": CASE.model_copy(update={"case_id": f"c-{i}"}) for i in range(6)}
        self.base = [result(f"c-{i}", f"answer A{i}", critical=i < 2) for i in range(6)]
        self.cand = [result(f"c-{i}", f"answer B{i}", run_key="rk-b") for i in range(6)]

    def test_stratified_sample_prioritizes_critical(self) -> None:
        picked = stratified_sample(self.base, 4, seed=1)
        assert len(picked) == 4 and sum(r.critical for r in picked) == 2

    def test_blind_pairwise_flow_with_adjudication(self) -> None:
        batch = self.svc.create_batch(
            cases=self.cases,
            baseline=self.base,
            candidate=self.cand,
            size=3,
            labels={"candidate_version": "B"},
        )
        items = self.svc.items(batch)
        assert len(items) == 3
        blob = json.dumps([i.blind_item for i in items])
        assert "rk-a" not in blob and "rk-b" not in blob and '"B"' not in blob and "candidate" not in blob
        with pytest.raises(ValueError):
            self.svc.reveal(batch)
        for n, item in enumerate(items):
            self.svc.submit_label(item.review_id, ReviewLabel(reviewer="ana", value="1"))
            assert (
                self.svc.next_for(batch, "ana") is None
                or self.svc.next_for(batch, "ana").review_id != item.review_id
            )  # type: ignore[union-attr]
            with pytest.raises(ValueError, match="already"):
                self.svc.submit_label(item.review_id, ReviewLabel(reviewer="ana", value="2"))
            self.svc.submit_label(item.review_id, ReviewLabel(reviewer="bia", value="1" if n else "2"))
        disputed = [i for i in self.svc.items(batch) if i.status == "needs_adjudication"]
        assert len(disputed) == 1
        with pytest.raises(ValueError, match="adjudicator"):
            self.svc.adjudicate(disputed[0].review_id, "ana", "1", "x")
        self.svc.adjudicate(disputed[0].review_id, "chief", "2", "response 2 has the fact")
        revealed = self.svc.reveal(batch)
        assert {r.sealed_key["candidate_version"] for r in revealed} == {"B"}
        assert {r.sealed_key["order"] for r in revealed} <= {"AB", "BA"}

    def test_label_validation(self) -> None:
        batch = self.svc.create_batch(cases=self.cases, baseline=self.base, size=2)
        item = self.svc.items(batch)[0]
        with pytest.raises(ValueError, match="one of"):
            self.svc.submit_label(item.review_id, ReviewLabel(reviewer="ana", value="tie"))
        with pytest.raises(KeyError):
            self.svc.submit_label("nope", ReviewLabel(reviewer="ana", value="3"))

    def test_jsonl_round_trip(self) -> None:
        batch = self.svc.create_batch(cases=self.cases, baseline=self.base, size=2)
        exported = [json.loads(line) for line in self.svc.export_jsonl(batch).splitlines()]
        labels = "\n".join(
            json.dumps({"review_id": e["review_id"], "reviewer": r, "value": "4"})
            for e in exported
            for r in ("ana", "bia")
        )
        assert self.svc.import_jsonl(labels) == 4
        assert all(i.status == "complete" for i in self.svc.items(batch))


class TestCalibration:
    def _revealed(self, n: int, human: list[str], judge_scores: list[float]) -> list:  # type: ignore[type-arg]
        from evalbench.judges.human_review import RevealedReview

        return [
            RevealedReview(
                review_id=f"r{i}",
                case_id=f"c-{i}",
                mode="pointwise",
                final_label=human[i],
                labels=[ReviewLabel(reviewer="a", value=human[i]), ReviewLabel(reviewer="b", value=human[i])],
                sealed_key={
                    "judge": [
                        {
                            "rubric_id": "groundedness",
                            "score": judge_scores[i],
                            "passed": judge_scores[i] >= 4,
                        }
                    ],
                    "answer": "x" * (i + 1),
                },
            )
            for i in range(n)
        ]

    def test_pointwise_agreement_and_gating_policy(self) -> None:
        human = ["5", "4", "2", "1", "5", "3"] * 6
        judge = [5.0, 4.0, 2.0, 1.0, 5.0, 3.0] * 6
        report = calibrate_pointwise("groundedness", self._revealed(36, human, judge))
        assert report.judge_human_kappa == pytest.approx(1.0) and report.gating_allowed

    def test_small_or_disagreeing_sample_is_advisory(self) -> None:
        report = calibrate_pointwise(
            "groundedness", self._revealed(6, ["5", "5", "1", "1", "5", "1"], [1, 1, 5, 5, 1, 5])
        )
        assert not report.gating_allowed and len(report.reasons) >= 2

    def test_pairwise_calibration_with_position_bias(self) -> None:
        from evalbench.judges.human_review import RevealedReview

        reviews = [
            RevealedReview(
                review_id=f"r{i}",
                case_id=f"c-{i}",
                mode="pairwise",
                final_label="1",
                labels=[ReviewLabel(reviewer="a", value="1"), ReviewLabel(reviewer="b", value="1")],
                sealed_key={"order": "AB"},
            )
            for i in range(4)
        ]
        verdicts = [
            PairwiseVerdict(
                case_id=f"c-{i}",
                winner="A",
                order="AB",
                consistent=i != 0,
                rubric_version="p",
                judge_model="j",
            )
            for i in range(4)
        ]
        report = calibrate_pairwise("pairwise_preference", reviews, verdicts)
        assert report.judge_human_accuracy == 1.0 and report.position_bias_rate == 0.25
        assert any("position bias" in r for r in report.reasons)
