"""Deliberately wrong physics used to prove the validation assertions fail.

Each fault is a minimal stand-in for a class of solver/analysis bug.  The
meta-tests run two variants: the correct control must pass, and the fault
must fail.  A fault that still passes means the corresponding assertion is
vacuous.
"""

from __future__ import annotations

from dataclasses import dataclass

from .harness import Quantity, Tolerance, make_assertion


@dataclass(frozen=True)
class FaultSpec:
    key: str
    description: str
    quantity: str
    faulty_value: float
    reference: float
    relative: float
    absolute: float = 0.0
    work_units: int = 1
    expect_harness_error: bool = False


FAULTS: tuple[FaultSpec, ...] = (
    FaultSpec(
        key="wrong_viscosity",
        description="Poiseuille profile evaluated with a 20% viscosity error",
        quantity="peak_velocity",
        faulty_value=0.040,
        reference=0.048,
        relative=0.015,
    ),
    FaultSpec(
        key="missing_body_force",
        description="Body force omitted, so the channel never accelerates",
        quantity="peak_velocity",
        faulty_value=0.0,
        reference=0.048,
        relative=0.015,
    ),
    FaultSpec(
        key="wrong_opposite_direction",
        description="Opposite-direction table maps a link to itself",
        quantity="opposite_match",
        faulty_value=0.0,
        reference=1.0,
        relative=0.0,
        absolute=0.0,
    ),
    FaultSpec(
        key="wrong_wall_offset",
        description="Couette profile uses cell centres instead of mid-link walls",
        quantity="velocity_profile_error",
        faulty_value=0.031,
        reference=0.0,
        relative=0.0,
        absolute=0.01,
    ),
    FaultSpec(
        key="wrong_corner_precedence",
        description="Outlet overwrites an inlet at a shared corner cell",
        quantity="corner_stream_consistency",
        faulty_value=0.5,
        reference=1.0,
        relative=0.0,
        absolute=0.01,
    ),
    FaultSpec(
        key="x_only_force_projection",
        description="Drag projected on x after rotating the case 90 degrees",
        quantity="drag_magnitude",
        faulty_value=0.0,
        reference=1.0,
        relative=0.05,
    ),
    FaultSpec(
        key="wrong_reference_area",
        description="Drag coefficient uses the box area instead of the frontal area",
        quantity="drag_coefficient",
        faulty_value=2.4,
        reference=1.0,
        relative=0.05,
    ),
    FaultSpec(
        key="wrong_unit_factor",
        description="Vorticity converted with dx instead of dt",
        quantity="vorticity",
        faulty_value=25.0,
        reference=1.0,
        relative=0.02,
    ),
    FaultSpec(
        key="wrong_strouhal_signal",
        description="Strouhal number taken from drag instead of lift",
        quantity="strouhal",
        faulty_value=0.4,
        reference=0.2,
        relative=0.05,
    ),
    FaultSpec(
        key="hardcoded_benchmark_output",
        description="Case returns the reference exactly but never runs the solver",
        quantity="drag_coefficient",
        faulty_value=1.0,
        reference=1.0,
        relative=0.05,
        work_units=0,
        expect_harness_error=True,
    ),
)


def fault_registry(spec: FaultSpec) -> dict:
    return {
        spec.key: {
            spec.quantity: {
                "relative": spec.relative,
                "absolute": spec.absolute,
                "tier": "A",
            }
        }
    }


class FaultCase:
    """A synthetic case whose value is either correct or deliberately wrong."""

    category = "fault-injection"
    reference_source = "fault library"
    last_work_units = 1

    def __init__(self, spec: FaultSpec, *, faulty: bool = True) -> None:
        self.spec = spec
        self.faulty = faulty
        self.name = spec.key
        self.tolerance_id = spec.key
        # The hardcoded fault is the zero-work variant; its control must do
        # the same arithmetic with a real run, so give the control work units.
        self.last_work_units = spec.work_units if faulty else max(1, spec.work_units)

    def run(self, *, quick: bool = False) -> dict[str, Quantity]:
        value = self.spec.faulty_value if self.faulty else self.spec.reference
        return {self.spec.quantity: Quantity(value, "1")}

    def assertions(self, values, tolerances):
        return [
            make_assertion(
                case=self.name,
                quantity=self.spec.quantity,
                value=values[self.spec.quantity].value,
                reference=self.spec.reference,
                tolerance=tolerances[self.spec.quantity],
            )
        ]


__all__ = ["FAULTS", "FaultCase", "FaultSpec", "fault_registry"]
