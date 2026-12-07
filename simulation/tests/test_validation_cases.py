"""The real validation cases run and pass their pre-registered tolerances.

These are opt-in (marker ``validation``) because they run the GPU solver at
benchmark resolutions.  The default fast suite excludes them; CI's GPU tier
runs ``pytest -m validation``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from validation.cases import CASES
from validation.harness import load_tolerances, run_case

TOLERANCES = Path(__file__).resolve().parents[1] / "validation" / "tolerances.toml"


@pytest.fixture(scope="module")
def tolerances():
    return load_tolerances(TOLERANCES)


@pytest.mark.validation
def test_every_registered_case_has_a_tolerance_block(tolerances) -> None:
    for name, factory in CASES.items():
        block = tolerances.for_case(factory.tolerance_id)
        assert block, f"{name} has an empty tolerance block"


@pytest.mark.validation
@pytest.mark.parametrize("name", sorted(CASES), ids=sorted(CASES))
def test_case_passes_in_quick_mode(name: str, tolerances) -> None:
    result = run_case(CASES[name](), tolerances, quick=True)
    assert result.status == "pass", (
        f"{name} failed: {result.error}\n"
        + "\n".join(
            f"  {a.quantity}: {a.value:.6g} vs {a.reference:.6g} "
            f"(rel err {a.relative_error:.3%})"
            for a in result.assertions
            if not a.passed
        )
    )
    assert result.work_units > 0
