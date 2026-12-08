"""The solver's validity envelope: where its numbers can be trusted.

A low-Reynolds lattice-Boltzmann sandbox is not valid for every input.  It
assumes weak compressibility (small Mach number), a stable relaxation time, a
well-resolved body, an unconfined-enough domain, and laminar flow.  This module
turns those assumptions into a *machine-readable* contract instead of prose in
a README.

The envelope lives in ``envelope.toml`` next to this file.  Each metric has a
``valid`` limit and (optionally) a ``hard`` limit:

* inside ``valid``            -> ``ok``
* past ``valid``              -> ``warning``  (the run is *downgraded*)
* past ``hard``               -> ``error``    (the run can be *refused*)

Callers pass the measured/configured values they have::

    from sstream.envelope import default_envelope

    findings = default_envelope().check({"lattice_mach": 0.4, "blockage": 0.01})
    assert any(f.level == "error" for f in findings)

The envelope is deliberately independent of the solver so it can be applied to
a plan before a run (preflight) and to the measured field after one (report
card) with the same thresholds.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ENVELOPE_SCHEMA_VERSION = 1
DEFAULT_ENVELOPE_PATH = Path(__file__).with_name("envelope.toml")

_VALID_DIRECTIONS = frozenset({"max", "min"})
_LEVEL_RANK = {"ok": 0, "warning": 1, "error": 2}


class EnvelopeError(RuntimeError):
    """A run was refused because it cannot produce trustworthy numbers."""


@dataclass(frozen=True)
class Metric:
    """One envelope metric from ``envelope.toml``."""

    name: str
    direction: str
    valid: float
    hard: float | None = None
    unit: str = "1"
    label: str = ""
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.direction not in _VALID_DIRECTIONS:
            raise EnvelopeError(
                f"metric {self.name!r} has direction {self.direction!r}; "
                f"expected one of {sorted(_VALID_DIRECTIONS)}"
            )
        if not math.isfinite(self.valid):
            raise EnvelopeError(f"metric {self.name!r} has a non-finite valid limit")
        if self.hard is not None and not math.isfinite(self.hard):
            raise EnvelopeError(f"metric {self.name!r} has a non-finite hard limit")

    @property
    def display_name(self) -> str:
        return self.label or self.name.replace("_", " ")


@dataclass(frozen=True)
class Finding:
    """The verdict for one metric at one value."""

    metric: str
    label: str
    value: float
    level: str
    direction: str
    limit: float
    unit: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "label": self.label,
            "value": self.value,
            "level": self.level,
            "direction": self.direction,
            "limit": self.limit,
            "unit": self.unit,
            "message": self.message,
        }


@dataclass(frozen=True)
class Envelope:
    """An ordered set of :class:`Metric` definitions loaded from TOML."""

    metrics: dict[str, Metric] = field(default_factory=dict)
    source: str = "<built-in>"

    def check(self, values: Mapping[str, float]) -> list[Finding]:
        """Evaluate ``values`` against the envelope, in definition order.

        Metrics missing from ``values`` are skipped, so a caller can check the
        configuration up front (Mach, tau, geometry) and the measured fields
        later (density variation, peak speed) in two passes.  A non-finite value
        is always an error: the run did not produce a usable field.
        """
        findings: list[Finding] = []
        for name, metric in self.metrics.items():
            if name not in values:
                continue
            raw = values[name]
            value = float(raw)
            findings.append(self._evaluate(metric, value))
        return findings

    @staticmethod
    def _evaluate(metric: Metric, value: float) -> Finding:
        if not math.isfinite(value):
            return Finding(
                metric=metric.name,
                label=metric.display_name,
                value=value,
                level="error",
                direction=metric.direction,
                limit=metric.valid,
                unit=metric.unit,
                message=f"{metric.display_name} is not finite; the run produced no usable field.",
            )

        past_valid = value > metric.valid if metric.direction == "max" else value < metric.valid
        past_hard = (
            metric.hard is not None
            and (value > metric.hard if metric.direction == "max" else value < metric.hard)
        )

        if past_hard:
            level = "error"
            limit = metric.hard if metric.hard is not None else metric.valid
            message = (
                f"{metric.display_name} = {value:.4g} {metric.unit} is past the hard "
                f"envelope limit ({metric.direction} {limit:.4g}); the result is not trustworthy."
            )
        elif past_valid:
            level = "warning"
            limit = metric.valid
            message = (
                f"{metric.display_name} = {value:.4g} {metric.unit} is outside the "
                f"validated envelope ({metric.direction} {limit:.4g}); treat the result "
                "as downgraded.  " + metric.rationale
            )
        else:
            level = "ok"
            limit = metric.valid
            message = f"{metric.display_name} = {value:.4g} {metric.unit} is inside the envelope."

        return Finding(
            metric=metric.name,
            label=metric.display_name,
            value=value,
            level=level,
            direction=metric.direction,
            limit=limit,
            unit=metric.unit,
            message=message,
        )

    def violations(self, values: Mapping[str, float]) -> list[Finding]:
        """Only the findings that are not ``ok``."""
        return [finding for finding in self.check(values) if finding.level != "ok"]

    def errors(self, values: Mapping[str, float]) -> list[Finding]:
        return [finding for finding in self.check(values) if finding.level == "error"]

    def warnings(self, values: Mapping[str, float]) -> list[Finding]:
        return [finding for finding in self.check(values) if finding.level == "warning"]

    def worst_level(self, values: Mapping[str, float]) -> str:
        level = "ok"
        for finding in self.check(values):
            if _LEVEL_RANK[finding.level] > _LEVEL_RANK[level]:
                level = finding.level
        return level

    def as_dict(self) -> dict[str, Any]:
        """Machine-readable serialization for a report card."""
        return {
            "schema_version": ENVELOPE_SCHEMA_VERSION,
            "source": self.source,
            "metrics": {
                name: {
                    "label": metric.display_name,
                    "direction": metric.direction,
                    "valid": metric.valid,
                    "hard": metric.hard,
                    "unit": metric.unit,
                    "rationale": metric.rationale,
                }
                for name, metric in self.metrics.items()
            },
        }


def load_envelope(path: Path | str | None = None) -> Envelope:
    """Load the envelope from TOML, defaulting to the packaged file."""
    resolved = Path(path) if path is not None else DEFAULT_ENVELOPE_PATH
    data = tomllib.loads(resolved.read_text(encoding="utf-8"))
    version = int(data.get("schema_version", 0))
    if version != ENVELOPE_SCHEMA_VERSION:
        raise EnvelopeError(
            f"unsupported envelope schema version {version!r}; "
            f"expected {ENVELOPE_SCHEMA_VERSION}"
        )
    raw_metrics = data.get("metric")
    if not isinstance(raw_metrics, dict) or not raw_metrics:
        raise EnvelopeError(f"envelope {resolved} defines no [metric.*] entries")

    metrics: dict[str, Metric] = {}
    for name, entry in raw_metrics.items():
        if not isinstance(entry, dict):
            raise EnvelopeError(f"metric {name!r} is not a table")
        try:
            direction = str(entry["direction"])
            valid = float(entry["valid"])
            hard_value = entry.get("hard")
            hard = None if hard_value is None else float(hard_value)
        except KeyError as exc:
            raise EnvelopeError(f"metric {name!r} is missing {exc.args[0]!r}") from exc
        metrics[name] = Metric(
            name=name,
            direction=direction,
            valid=valid,
            hard=hard,
            unit=str(entry.get("unit", "1")),
            label=str(entry.get("label", "")),
            rationale=str(entry.get("rationale", "")),
        )
    return Envelope(metrics=metrics, source=str(resolved))


_DEFAULT: Envelope | None = None


def default_envelope() -> Envelope:
    """The packaged envelope, loaded once."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = load_envelope()
    return _DEFAULT


# --- geometry helpers ------------------------------------------------------
def frontal_blockage(solid: np.ndarray, axis: int) -> float:
    """Largest fraction of a cross-section blocked by the solid.

    ``solid`` is a boolean ``(nx, ny, nz)`` mask and ``axis`` the streamwise
    axis.  For each streamwise plane we count the solid cells and divide by the
    cross-section area; the maximum is the blockage a streamline actually sees.
    This is the standard external-aerodynamics definition and differs from the
    volume fraction for a slender body aligned with the flow.
    """
    mask = np.asarray(solid, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("solid must be a 3-D boolean mask")
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    others = tuple(index for index in range(3) if index != axis)
    cross_section = int(np.prod([mask.shape[index] for index in others]))
    if cross_section == 0:
        return 0.0
    per_plane = mask.sum(axis=others)
    return float(per_plane.max()) / float(cross_section)


def streamwise_clearances(
    solid: np.ndarray,
    axis: int,
    direction: int,
    cells_per_reference_length: float,
) -> tuple[float, float] | None:
    """Upstream and downstream clearance from the body, in reference lengths.

    ``direction`` is ``+1`` when the flow moves toward increasing ``axis``
    index and ``-1`` otherwise.  ``cells_per_reference_length`` is the body
    diameter/height expressed in cells.  Returns ``None`` when the domain has
    no solid (there is no body to clear) or the scale is not positive.
    """
    if cells_per_reference_length <= 0.0:
        return None
    mask = np.asarray(solid, dtype=bool)
    if mask.ndim != 3 or axis not in (0, 1, 2):
        return None
    others = tuple(index for index in range(3) if index != axis)
    occupied = np.flatnonzero(mask.any(axis=others))
    if occupied.size == 0:
        return None
    first = int(occupied[0])
    last = int(occupied[-1])
    cells = int(mask.shape[axis])
    # Distance in cells from each body end to the face the flow enters/exits
    # through; dividing by the body's cell size gives distances in diameters.
    inlet_gap = first if direction > 0 else cells - 1 - last
    outlet_gap = cells - 1 - last if direction > 0 else first
    return inlet_gap / cells_per_reference_length, outlet_gap / cells_per_reference_length


def summary(findings: Iterable[Finding]) -> str:
    """One-line human summary of a set of findings."""
    findings = list(findings)
    errors = sum(finding.level == "error" for finding in findings)
    warnings = sum(finding.level == "warning" for finding in findings)
    if errors:
        return f"{errors} error(s), {warnings} warning(s)"
    if warnings:
        return f"{warnings} warning(s)"
    return "inside envelope"


__all__ = [
    "ENVELOPE_SCHEMA_VERSION",
    "DEFAULT_ENVELOPE_PATH",
    "Envelope",
    "EnvelopeError",
    "Finding",
    "Metric",
    "default_envelope",
    "frontal_blockage",
    "load_envelope",
    "streamwise_clearances",
    "summary",
]
