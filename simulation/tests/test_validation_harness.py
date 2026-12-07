"""The harness must be able to fail, and must reject silent cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from validation.harness import (
    Quantity,
    ToleranceLockError,
    ToleranceRegistry,
    ValidationError,
    load_tolerances,
    make_assertion,
    render_markdown,
    run_case,
    run_cases,
    write_json,
    write_tolerance_lock,
)


def registry() -> ToleranceRegistry:
    return ToleranceRegistry(
        {"fake": {"value": {"relative": 0.01, "tier": "A"}}},
        source="<test>",
    )


class _BaseCase:
    name = "fake"
    category = "unit"
    reference_source = "test"
    tolerance_id = "fake"
    value = 1.0
    last_work_units = 10

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        return {"value": Quantity(self.value, "1")}

    def assertions(self, values, tolerances):
        return [
            make_assertion(
                case=self.name,
                quantity="value",
                value=values["value"].value,
                reference=1.0,
                tolerance=tolerances["value"],
            )
        ]


def test_passing_case_passes() -> None:
    result = run_case(_BaseCase(), registry())
    assert result.status == "pass"
    assert result.assertions[0].passed is True


def test_failing_assertion_fails_the_case() -> None:
    case = _BaseCase()
    case.value = 1.2
    result = run_case(case, registry())
    assert result.status == "fail"
    assert result.assertions[0].passed is False


def test_wrong_tolerance_can_fail_an_otherwise_exact_value() -> None:
    strict = ToleranceRegistry(
        {"fake": {"value": {"relative": 0.0, "absolute": 0.0}}},
        source="<test>",
    )
    case = _BaseCase()
    case.value = 1.0 + 1.0e-9
    result = run_case(case, strict)
    assert result.status == "fail"


def test_case_with_no_assertions_is_an_error() -> None:
    class Silent(_BaseCase):
        def assertions(self, values, tolerances):
            return []

    result = run_case(Silent(), registry())
    assert result.status == "error"
    assert "no assertions" in (result.error or "")


def test_case_with_no_work_is_rejected_as_hardcoded() -> None:
    class Hardcoded(_BaseCase):
        last_work_units = 0

    result = run_case(Hardcoded(), registry())
    assert result.status == "error"
    assert "hardcoded" in (result.error or "")


def test_case_with_no_quantities_is_an_error() -> None:
    class Empty(_BaseCase):
        def run(self, *, quick: bool = False):
            self.last_work_units = 1
            return {}

    result = run_case(Empty(), registry())
    assert result.status == "error"
    assert "no quantities" in (result.error or "")


def test_case_exception_is_recorded_not_swallowed() -> None:
    class Explodes(_BaseCase):
        def run(self, *, quick: bool = False):
            raise RuntimeError("boom")

    result = run_case(Explodes(), registry())
    assert result.status == "error"
    assert "boom" in (result.error or "")


def test_missing_tolerance_is_an_error() -> None:
    with pytest.raises(ValidationError):
        registry().for_case("not-registered")


def test_report_fails_if_any_case_fails() -> None:
    good = _BaseCase()
    bad = _BaseCase()
    bad.value = 1.2
    report = run_cases([good, bad], registry())
    assert report.passed is False
    assert report.summary == {"total": 2, "passed": 1, "failed": 1, "errored": 0}


def test_report_json_schema_round_trips(tmp_path: Path) -> None:
    report = run_cases([_BaseCase()], registry())
    path = write_json(report, tmp_path / "validation.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["summary"]["passed"] == 1
    assertion = data["cases"][0]["assertions"][0]
    for key in (
        "case",
        "quantity",
        "value",
        "reference",
        "uncertainty",
        "tolerance",
        "relative_error",
        "passed",
        "tier",
        "provenance",
    ):
        assert key in assertion
    assert assertion["provenance"]["config_hash"]


def test_markdown_is_generated_from_the_report() -> None:
    report = run_cases([_BaseCase()], registry())
    text = render_markdown(report, json_path="validation.json")
    assert "Generated file" in text
    assert "fake" in text
    assert "**PASS**" in text


def test_tolerance_lock_detects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "tolerances.toml"
    path.write_text(
        'schema_version = 1\n[fake.value]\nrelative = 0.01\n', encoding="utf-8"
    )
    lock = write_tolerance_lock(path)
    assert load_tolerances(path, lock_path=lock).get("fake", "value").relative == 0.01

    path.write_text(
        'schema_version = 1\n[fake.value]\nrelative = 0.5\n', encoding="utf-8"
    )
    with pytest.raises(ToleranceLockError):
        load_tolerances(path, lock_path=lock)


def test_tolerance_schema_version_is_checked(tmp_path: Path) -> None:
    path = tmp_path / "tolerances.toml"
    path.write_text('schema_version = 99\n[fake.value]\nrelative = 0.01\n', encoding="utf-8")
    lock = write_tolerance_lock(path)
    with pytest.raises(ToleranceLockError):
        load_tolerances(path, lock_path=lock)
