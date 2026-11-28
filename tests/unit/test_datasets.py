from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from evalbench.datasets import lockfile
from evalbench.datasets.anonymize import Anonymizer
from evalbench.datasets.registry import (
    DatasetRegistry,
    FileDatasetStore,
    SqlDatasetStore,
    active_cases,
    load_dataset_file,
    parse_ref,
)
from evalbench.datasets.schema import DatasetVersion, EvalCase, ReviewStatus, Split, TaskType
from evalbench.db import make_engine
from evalbench.errors import DatasetValidationError, ImmutableDatasetError

TAGS = {"language": "en", "difficulty": "easy", "domain": "billing", "risk": "low"}


def case(cid: str = "case-1", status: ReviewStatus = ReviewStatus.APPROVED, **kw: object) -> EvalCase:
    return EvalCase(
        case_id=cid,
        input=kw.pop("input", "How much is Plus?"),
        tags=kw.pop("tags", TAGS),
        review_status=status,
        **kw,
    )  # type: ignore[arg-type]


def dataset(*cases: EvalCase, version: str = "1.0.0") -> DatasetVersion:
    return DatasetVersion(name="demo", version=version, task_type=TaskType.RAG, cases=cases or (case(),))


@pytest.fixture(params=["file", "sql"])
def registry(request: pytest.FixtureRequest, tmp_path: Path) -> DatasetRegistry:
    store = (
        FileDatasetStore(tmp_path / "ds")
        if request.param == "file"
        else SqlDatasetStore(make_engine("sqlite:///:memory:"))
    )
    return DatasetRegistry(store, Anonymizer("salt"))


class TestSchema:
    def test_required_tags(self) -> None:
        with pytest.raises(ValidationError, match="missing required tags"):
            EvalCase(case_id="abc", input="x", tags={"language": "en"})

    def test_invalid_risk(self) -> None:
        with pytest.raises(ValidationError, match="risk tag"):
            EvalCase(case_id="abc", input="x", tags={**TAGS, "risk": "spicy"})

    def test_case_id_pattern(self) -> None:
        with pytest.raises(ValidationError):
            EvalCase(case_id="Bad Id", input="x", tags=TAGS)

    def test_duplicate_ids_rejected(self) -> None:
        with pytest.raises(ValidationError, match="duplicate"):
            dataset(case("dup"), case("dup"))

    def test_semver(self) -> None:
        with pytest.raises(ValidationError):
            dataset(version="v1")

    def test_hash_ignores_lifecycle_metadata(self) -> None:
        d = dataset()
        approved = d.model_copy(update={"status": ReviewStatus.APPROVED, "approved_by": "x"})
        assert d.compute_hash() == approved.compute_hash()

    def test_hash_changes_with_content(self) -> None:
        assert dataset(case(input="a?")).compute_hash() != dataset(case(input="b?")).compute_hash()

    def test_filter_by_split_and_tag(self) -> None:
        d = dataset(case("a-1", split=Split.DEV), case("a-2", tags={**TAGS, "language": "pt"}))
        assert [c.case_id for c in d.filter(split=Split.DEV)] == ["a-1"]
        assert [c.case_id for c in d.filter(tags={"language": "pt"})] == ["a-2"]

    def test_critical_flag(self) -> None:
        assert case(tags={**TAGS, "risk": "critical"}).is_critical
        assert not case().is_critical


class TestAnonymizer:
    a = Anonymizer("salt")

    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            ("mail ana.souza@example.com now", "EMAIL"),
            ("call +55 11 98765-4321", "PHONE"),
            ("cpf 123.456.789-09", "CPF"),
            ("card 4111 1111 1111 1111", "CARD"),
            ("ip 192.168.10.20", "IP"),
            ("key sk-abcdefghijklmnopqrstuv", "SECRET"),
            ("cnpj 12.345.678/0001-95", "CNPJ"),
        ],
    )
    def test_detects(self, text: str, kind: str) -> None:
        assert kind in self.a.anonymize(text)

    def test_stable_and_salted(self) -> None:
        t1 = self.a.anonymize("x@y.com")
        assert t1 == self.a.anonymize("x@y.com")
        assert t1 != Anonymizer("other").anonymize("x@y.com")

    def test_card_requires_luhn(self) -> None:
        assert "CARD" not in self.a.anonymize("order 1234 5678 9012 3456")

    def test_order_ids_untouched(self) -> None:
        assert self.a.anonymize("order NX-10002 and CAM-0002") == "order NX-10002 and CAM-0002"

    def test_anonymize_case(self) -> None:
        c = case(input="I am bob@example.com", expected_facts=("write to bob@example.com",))
        out = self.a.anonymize_case(c)
        assert "bob@" not in out.input and "bob@" not in out.expected_facts[0]
        assert self.a.case_findings(out) == []

    def test_empty_salt_rejected(self) -> None:
        with pytest.raises(ValueError):
            Anonymizer("")


class TestRegistry:
    def test_draft_then_approve_freezes_hash(self, registry: DatasetRegistry) -> None:
        registry.save_draft(dataset())
        approved = registry.approve("demo", "1.0.0", approved_by="alice")
        assert approved.status == ReviewStatus.APPROVED
        assert approved.content_hash == approved.compute_hash()
        assert registry.approve("demo", "1.0.0", approved_by="bob").approved_by == "alice"  # idempotent

    def test_approved_is_immutable(self, registry: DatasetRegistry) -> None:
        registry.publish(dataset(), approved_by="alice")
        with pytest.raises(ImmutableDatasetError):
            registry.save_draft(dataset(case(input="changed?")))
        with pytest.raises(ImmutableDatasetError, match="Bump the version"):
            registry.publish(dataset(case(input="changed?")), approved_by="alice")

    def test_publish_same_content_is_noop(self, registry: DatasetRegistry) -> None:
        first = registry.publish(dataset(), approved_by="alice")
        again = registry.publish(dataset(), approved_by="bob")
        assert again.content_hash == first.content_hash and again.approved_by == "alice"

    def test_tamper_detected_on_read(self, tmp_path: Path) -> None:
        store = FileDatasetStore(tmp_path)
        reg = DatasetRegistry(store, Anonymizer("salt"))
        reg.publish(dataset(), approved_by="alice")
        path = tmp_path / "demo" / "1.0.0.json"
        path.write_text(path.read_text().replace("How much is Plus?", "How much is Pro?"))
        with pytest.raises(ImmutableDatasetError, match="tampering"):
            reg.get("demo", "1.0.0")

    def test_approval_requires_reviewed_cases(self, registry: DatasetRegistry) -> None:
        registry.save_draft(dataset(case(status=ReviewStatus.DRAFT)))
        with pytest.raises(DatasetValidationError, match="still in draft"):
            registry.approve("demo", "1.0.0", approved_by="alice")

    def test_approval_requires_identity(self, registry: DatasetRegistry) -> None:
        registry.save_draft(dataset())
        with pytest.raises(DatasetValidationError, match="approver"):
            registry.approve("demo", "1.0.0", approved_by=" ")

    def test_pii_blocks_approval_when_not_anonymized(self, registry: DatasetRegistry) -> None:
        registry.save_draft(dataset(case(input="mail me at a@b.com")), anonymize=False)
        with pytest.raises(DatasetValidationError, match="EMAIL"):
            registry.approve("demo", "1.0.0", approved_by="alice")

    def test_save_draft_anonymizes(self, registry: DatasetRegistry) -> None:
        saved = registry.save_draft(dataset(case(input="mail me at a@b.com")))
        assert "<EMAIL_" in saved.cases[0].input

    def test_derive_new_version(self, registry: DatasetRegistry) -> None:
        registry.publish(dataset(), approved_by="alice")
        new = registry.derive("demo", "1.0.0", new_version="1.1.0", cases=(case(), case("case-2")))
        assert new.status == ReviewStatus.DRAFT and len(new.cases) == 2
        assert registry.get("demo", "1.0.0").status == ReviewStatus.APPROVED
        with pytest.raises(ImmutableDatasetError):
            registry.derive("demo", "1.0.0", new_version="1.1.0", cases=(case(),))

    def test_deprecate(self, registry: DatasetRegistry) -> None:
        registry.publish(dataset(), approved_by="alice")
        assert registry.deprecate("demo", "1.0.0").status == ReviewStatus.DEPRECATED
        with pytest.raises(ImmutableDatasetError):
            registry.approve("demo", "1.0.0", approved_by="x")

    def test_list_and_missing(self, registry: DatasetRegistry) -> None:
        registry.publish(dataset(), approved_by="alice")
        assert [d.ref for d in registry.list()] == ["demo@1.0.0"]
        with pytest.raises(DatasetValidationError):
            registry.get("demo", "9.9.9")

    def test_active_cases_excludes_deprecated(self) -> None:
        d = dataset(case("a-1"), case("a-2", status=ReviewStatus.DEPRECATED))
        assert [c.case_id for c in active_cases(d)] == ["a-1"]

    def test_parse_ref(self) -> None:
        assert parse_ref("a@1.0.0") == ("a", "1.0.0")
        with pytest.raises(DatasetValidationError):
            parse_ref("nope")


class TestBundledData:
    def test_bundled_datasets_validate_and_are_locked(self) -> None:
        errors, notices = lockfile.verify(Path("data/datasets"))
        assert errors == [] and notices == []

    def test_bundled_sizes(self) -> None:
        sizes = {
            p.parent.name: len(load_dataset_file(p).cases) for p in Path("data/datasets").glob("*/*.yaml")
        }
        assert all(n >= 10 for n in sizes.values()), sizes


class TestLockfile:
    def _write(self, root: Path, question: str) -> Path:
        path = root / "demo" / "1.0.0.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "name: demo\nversion: 1.0.0\ntask_type: rag\ncases:\n"
            f"  - case_id: case-1\n    input: {question}\n    review_status: approved\n"
            "    tags: {language: en, difficulty: easy, domain: x, risk: low}\n"
        )
        return path

    def test_approve_verify_and_detect_edit(self, tmp_path: Path) -> None:
        reg = DatasetRegistry(SqlDatasetStore(make_engine("sqlite:///:memory:")), Anonymizer("salt"))
        path = self._write(tmp_path, "What is Plus?")
        assert lockfile.verify(tmp_path)[1]  # draft notice
        lockfile.approve_file(path, tmp_path, reg, approved_by="alice")
        assert lockfile.verify(tmp_path) == ([], [])
        assert [d.ref for d in lockfile.sync(tmp_path, reg)] == ["demo@1.0.0"]
        self._write(tmp_path, "What is Pro?")
        errors, _ = lockfile.verify(tmp_path)
        assert errors and "changed after approval" in errors[0]
        with pytest.raises(ImmutableDatasetError):
            lockfile.approve_file(path, tmp_path, reg, approved_by="alice")
        with pytest.raises(ImmutableDatasetError):
            lockfile.sync(tmp_path, reg)

    def test_missing_file_is_error(self, tmp_path: Path) -> None:
        reg = DatasetRegistry(SqlDatasetStore(make_engine("sqlite:///:memory:")), Anonymizer("salt"))
        path = self._write(tmp_path, "What is Plus?")
        lockfile.approve_file(path, tmp_path, reg, approved_by="alice")
        path.unlink()
        assert "missing" in lockfile.verify(tmp_path)[0][0]
