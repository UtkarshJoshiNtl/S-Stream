"""Fault injection: every deliberately wrong value must be caught.

These are meta-tests for the assertions, not for the solver.  The matching
control case uses the reference value and must pass, so a fault cannot be
"caught" by an assertion that fails everything.
"""

from __future__ import annotations

import pytest
from validation.faults import FAULTS, FaultCase, fault_registry
from validation.harness import ToleranceRegistry, run_case


def registry_for(spec) -> ToleranceRegistry:
    return ToleranceRegistry(fault_registry(spec), source=f"<fault:{spec.key}>")


@pytest.mark.cpu
@pytest.mark.parametrize("spec", FAULTS, ids=[spec.key for spec in FAULTS])
def test_fault_control_passes(spec) -> None:
    result = run_case(FaultCase(spec, faulty=False), registry_for(spec))
    assert result.status == "pass", result.error


@pytest.mark.cpu
@pytest.mark.parametrize("spec", FAULTS, ids=[spec.key for spec in FAULTS])
def test_fault_is_caught(spec) -> None:
    result = run_case(FaultCase(spec, faulty=True), registry_for(spec))
    if spec.expect_harness_error:
        assert result.status == "error"
        assert "hardcoded" in (result.error or "")
    else:
        assert result.status == "fail"
        assert any(not assertion.passed for assertion in result.assertions)
