"""Validation harness: quantities, assertions, structured reports.

The harness exists so a validation case cannot pass just because a process
exited with code 0.  A case must:

1. run and report at least one :class:`Quantity`,
2. report nonzero work (so a hardcoded lookup is rejected),
3. produce at least one :class:`Assertion`,
4. have every assertion pass its pre-registered tolerance.

The runner aggregates cases into a :class:`ValidationReport`, writes JSON,
and renders a Markdown report.  Callers decide whether a failed report is a
nonzero process exit.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from sstream.provenance import PROVENANCE_SCHEMA_VERSION, build_provenance, config_sha256

REPORT_SCHEMA_VERSION = 1
TOLERANCE_SCHEMA_VERSION = 1


class ValidationError(RuntimeError):
    """The harness itself is misused, or a case produced no usable result."""


class ToleranceLockError(ValidationError):
    """The tolerance file changed without regenerating its lock."""


@dataclass(frozen=True)
class Quantity:
    """A measured value with an explicit unit and (optional) uncertainty."""

    value: float
    unit: str
    uncertainty: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValidationError(f"quantity value is not finite: {self.value!r}")
        if self.uncertainty < 0.0:
            raise ValidationError("uncertainty must be non-negative")


@dataclass(frozen=True)
class Tolerance:
    """Pre-registered tolerance for one quantity."""

    relative: float
    absolute: float = 0.0
    tier: str = "B"
    rationale: str = ""


@dataclass(frozen=True)
class Assertion:
    """One pass/fail check with all the context needed to audit it."""

    case: str
    quantity: str
    value: float
    reference: float
    uncertainty: float
    tolerance: dict[str, float | str]
    relative_error: float
    passed: bool
    tier: str
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseResult:
    """Everything produced by one validation case."""

    name: str
    category: str
    reference_source: str
    tolerance_id: str
    status: str
    assertions: list[Assertion] = field(default_factory=list)
    quantities: dict[str, Quantity] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    error: str | None = None
    work_units: int = 0

    @property
    def passed(self) -> bool:
        return self.status == "pass"


@dataclass
class ValidationReport:
    """Aggregate result of a validation run."""

    cases: list[CaseResult]
    generated_utc: str
    provenance: dict[str, Any]

    @property
    def passed(self) -> bool:
        return bool(self.cases) and all(case.passed for case in self.cases)

    @property
    def summary(self) -> dict[str, int]:
        counts = {"total": len(self.cases), "passed": 0, "failed": 0, "errored": 0}
        for case in self.cases:
            if case.status == "pass":
                counts["passed"] += 1
            elif case.status == "error":
                counts["errored"] += 1
            else:
                counts["failed"] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "generated_utc": self.generated_utc,
            "provenance": self.provenance,
            "summary": self.summary,
            "cases": [
                {
                    "name": case.name,
                    "category": case.category,
                    "reference_source": case.reference_source,
                    "tolerance_id": case.tolerance_id,
                    "status": case.status,
                    "elapsed_s": case.elapsed_s,
                    "work_units": case.work_units,
                    "error": case.error,
                    "quantities": {
                        name: asdict(quantity)
                        for name, quantity in case.quantities.items()
                    },
                    "assertions": [a.to_dict() for a in case.assertions],
                }
                for case in self.cases
            ],
        }


class ValidationCase(Protocol):
    """A self-contained benchmark with pre-registered assertions."""

    name: str
    category: str
    reference_source: str
    tolerance_id: str
    last_work_units: int

    def run(self, *, quick: bool = False) -> dict[str, Quantity]: ...

    def assertions(
        self,
        values: dict[str, Quantity],
        tolerances: dict[str, Tolerance],
    ) -> list[Assertion]: ...


class ToleranceRegistry:
    """Tolerances loaded from a TOML table, keyed by case id then quantity."""

    def __init__(self, entries: dict[str, Any], *, source: str = "<memory>") -> None:
        self._entries: dict[str, dict[str, Tolerance]] = {}
        for case_id, quantities in entries.items():
            if not isinstance(quantities, dict):
                continue
            self._entries[case_id] = {
                quantity: Tolerance(
                    relative=float(spec["relative"]),
                    absolute=float(spec.get("absolute", 0.0)),
                    tier=str(spec.get("tier", "B")),
                    rationale=str(spec.get("rationale", "")),
                )
                for quantity, spec in quantities.items()
            }
        self.source = source

    def for_case(self, case_id: str) -> dict[str, Tolerance]:
        try:
            return dict(self._entries[case_id])
        except KeyError as exc:
            raise ValidationError(
                f"no tolerances registered for case {case_id!r} in {self.source}"
            ) from exc

    def get(self, case_id: str, quantity: str) -> Tolerance:
        try:
            return self._entries[case_id][quantity]
        except KeyError as exc:
            raise ValidationError(
                f"no tolerance registered for {case_id!r}/{quantity!r} in {self.source}"
            ) from exc

    def assertion(
        self,
        *,
        case: str,
        quantity: str,
        value: float,
        reference: float,
        provenance: dict[str, Any] | None = None,
        uncertainty: float = 0.0,
        tolerance_id: str | None = None,
    ) -> Assertion:
        tolerance = self.get(tolerance_id or case, quantity)
        return make_assertion(
            case=case,
            quantity=quantity,
            value=value,
            reference=reference,
            tolerance=tolerance,
            uncertainty=uncertainty,
            provenance=provenance,
        )


def make_assertion(
    *,
    case: str,
    quantity: str,
    value: float,
    reference: float,
    tolerance: Tolerance,
    uncertainty: float = 0.0,
    provenance: dict[str, Any] | None = None,
) -> Assertion:
    """Compare a measured value with a reference under a tolerance."""
    for label, number in (("value", value), ("reference", reference)):
        if not math.isfinite(number):
            raise ValidationError(f"{case}/{quantity}: {label} is not finite")

    absolute_error = abs(value - reference)
    relative_error = absolute_error / abs(reference) if reference != 0.0 else absolute_error
    allowed = tolerance.absolute + tolerance.relative * abs(reference)
    return Assertion(
        case=case,
        quantity=quantity,
        value=float(value),
        reference=float(reference),
        uncertainty=float(uncertainty),
        tolerance={
            "relative": float(tolerance.relative),
            "absolute": float(tolerance.absolute),
        },
        relative_error=float(relative_error),
        passed=absolute_error <= allowed,
        tier=tolerance.tier,
        provenance=dict(provenance or {}),
    )


def load_tolerances(
    path: Path,
    *,
    lock_path: Path | None = None,
    verify_lock: bool = True,
) -> ToleranceRegistry:
    """Load tolerances, optionally enforcing a pre-registered hash lock."""
    import tomllib

    raw = path.read_bytes()
    if verify_lock:
        lock_path = lock_path or path.with_suffix(".lock")
        expected = lock_path.read_text(encoding="utf-8").strip()
        actual = config_sha256(raw.decode("utf-8"))
        if expected != actual:
            raise ToleranceLockError(
                f"tolerance file {path} changed without updating {lock_path}; "
                "regenerate the lock and review the diff"
            )

    data = tomllib.loads(raw.decode("utf-8"))
    entries = {key: value for key, value in data.items() if key != "schema_version"}
    if int(data.get("schema_version", 0)) != TOLERANCE_SCHEMA_VERSION:
        raise ToleranceLockError(
            f"unsupported tolerance schema version {data.get('schema_version')!r}"
        )
    return ToleranceRegistry(entries, source=str(path))


def write_tolerance_lock(path: Path, lock_path: Path | None = None) -> Path:
    """Write the hash lock for a tolerance file."""
    lock_path = lock_path or path.with_suffix(".lock")
    lock_path.write_text(config_sha256(path.read_text(encoding="utf-8")) + "\n", encoding="utf-8")
    return lock_path


def _case_provenance(case_name: str, *, quick: bool) -> dict[str, Any]:
    provenance = build_provenance(config={"case": case_name, "quick": quick})
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "commit": provenance["git"]["commit"],
        "package_version": provenance["package"]["version"],
        "warp_version": provenance["warp"]["version"],
        "device": provenance["device"],
        "config_hash": provenance["config_sha256"],
    }

def run_case(
    case: ValidationCase,
    tolerances: ToleranceRegistry,
    *,
    quick: bool = False,
) -> CaseResult:
    """Run one case and enforce the harness contract."""
    started = time.perf_counter()
    provenance = _case_provenance(case.name, quick=quick)
    try:
        values = case.run(quick=quick)
        provenance["device"] = getattr(case, "last_device", provenance["device"])
        work_units = int(getattr(case, "last_work_units", 0))
        if work_units <= 0:
            raise ValidationError(
                f"case {case.name!r} reported {work_units} work units; "
                "a hardcoded result is not a validation run"
            )
        if not values:
            raise ValidationError(f"case {case.name!r} produced no quantities")

        assertions = case.assertions(values, tolerances.for_case(case.tolerance_id))
        if not assertions:
            raise ValidationError(
                f"case {case.name!r} produced no assertions; silence is not a pass"
            )
        assertions = [
            assertion if assertion.provenance else replace(assertion, provenance=provenance)
            for assertion in assertions
        ]
        status = "pass" if all(assertion.passed for assertion in assertions) else "fail"
        return CaseResult(
            name=case.name,
            category=case.category,
            reference_source=case.reference_source,
            tolerance_id=case.tolerance_id,
            status=status,
            assertions=assertions,
            quantities=values,
            provenance=provenance,
            elapsed_s=time.perf_counter() - started,
            work_units=work_units,
        )
    except Exception as exc:  # noqa: BLE001 - a validation error must be recorded
        return CaseResult(
            name=case.name,
            category=getattr(case, "category", "unknown"),
            reference_source=getattr(case, "reference_source", "unknown"),
            tolerance_id=getattr(case, "tolerance_id", "unknown"),
            status="error",
            provenance=provenance,
            elapsed_s=time.perf_counter() - started,
            error=f"{type(exc).__name__}: {exc}",
        )


def run_cases(
    cases: list[ValidationCase],
    tolerances: ToleranceRegistry,
    *,
    quick: bool = False,
) -> ValidationReport:
    """Run a list of cases and return an aggregate report."""
    if not cases:
        raise ValidationError("no validation cases selected")
    results = [run_case(case, tolerances, quick=quick) for case in cases]
    report_provenance = build_provenance(
        config={"cases": [case.name for case in cases], "quick": quick}
    )
    resolved_devices = {
        result.provenance.get("device")
        for result in results
        if result.provenance.get("device")
    }
    report_provenance["device"] = (
        next(iter(resolved_devices)) if len(resolved_devices) == 1 else sorted(resolved_devices)
    )
    return ValidationReport(
        cases=results,
        generated_utc=datetime.now(UTC).isoformat(),
        provenance=report_provenance,
    )


def write_json(report: ValidationReport, path: Path) -> Path:
    """Write the machine-readable report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path


def _fmt(value: float, digits: int = 6) -> str:
    if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}"


def render_markdown(report: ValidationReport, *, json_path: str = "validation.json") -> str:
    """Render the report.  This is the only source of VALIDATION.md numbers."""
    summary = report.summary
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Validation report",
        "",
        "> Generated from `simulation/validation/run_all.py`. Do not hand-edit numbers.",
        f"> Source JSON: `{json_path}` ({report.generated_utc}).",
        f"> Status: **{status}** ({summary['passed']}/{summary['total']} cases passed, {summary['failed']} failed, {summary['errored']} errored).",
        "",
        "Read this with the category/tier/tolerance in mind:",
        "- `analytic`: checked against an analytic solution (strongest).",
        "- `benchmark`: checked against a literature value or approximate reference (tolerance matters).",
        "- `qualitative`: checks expected behavior only (weakest).",
        "",
        "## Provenance",
        "",
        f"- Package: `{report.provenance['package']['name']} {report.provenance['package']['version']}`",
        f"- Commit: `{report.provenance['git']['commit']}`",
        f"- Branch: `{report.provenance['git']['branch']}`",
        f"- Warp: `{report.provenance['warp']['version']}` (CUDA toolkit `{report.provenance['warp']['cuda_toolkit']}`)",
        f"- Device: `{report.provenance['device']}`",
        "",
        "## Case summary",
        "",
        "| Case | Category | Status | Assertions | Work units | Elapsed (s) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for case in report.cases:
        lines.append(
            f"| {case.name} | {case.category} | **{case.status.upper()}** | "
            f"{len(case.assertions)} | {case.work_units} | {case.elapsed_s:.2f} |"
        )

    lines += [
        "",
        "## Assertions",
        "",
        "| Case | Quantity | Value | Reference | Rel. error | Tolerance | Uncertainty | Tier | Result |",
        "|---|---|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for case in report.cases:
        for a in case.assertions:
            tol = f"{a.tolerance['relative']:.1%}"
            if a.tolerance.get("absolute"):
                tol += f" + {a.tolerance['absolute']:g} abs"
            lines.append(
                f"| {a.case} | {a.quantity} | {_fmt(a.value)} | {_fmt(a.reference)} | "
                f"{a.relative_error:.3%} | {tol} | {a.uncertainty:g} | {a.tier} | "
                f"{'PASS' if a.passed else 'FAIL'} |"
            )

    failures = [
        (case, assertion)
        for case in report.cases
        for assertion in case.assertions
        if not assertion.passed
    ]
    errors = [case for case in report.cases if case.status == "error"]
    if failures or errors:
        lines += ["", "## Failures and errors", ""]
        for case, a in failures:
            lines.append(
                f"- **{case.name} / {a.quantity}**: value {_fmt(a.value)} vs "
                f"reference {_fmt(a.reference)} (relative error {a.relative_error:.3%}, "
                f"tolerance {a.tolerance['relative']:.1%})."
            )
        for case in errors:
            lines.append(f"- **{case.name}**: {case.error}")

    lines += [
        "",
        "## Reproduce",
        "",
        "```sh",
        "cd simulation",
        "python -m validation.run_all --md ../VALIDATION.md",
        "```",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "Assertion",
    "CaseResult",
    "Quantity",
    "Tolerance",
    "ToleranceLockError",
    "ToleranceRegistry",
    "ValidationCase",
    "ValidationError",
    "ValidationReport",
    "load_tolerances",
    "make_assertion",
    "render_markdown",
    "run_case",
    "run_cases",
    "write_json",
    "write_tolerance_lock",
]
