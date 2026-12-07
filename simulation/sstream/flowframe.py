"""One flow frame for every derived quantity.

:class:`FlowFrame` is the single place that knows which grid axis carries the
flow, which way the fluid travels, and how a raw body-force vector maps to
drag/lift/transverse components.  Every derived quantity (Cd/Cl, reference
area, freestream probes, dye injection, flow-through count) is expressed
through a frame, so rotating a case by 90 degrees is a change of frame rather
than a rewrite of the reduction.

The frame is derived from the inlet/outlet boundary conditions (or an explicit
``flow_axis``).  Ambiguous or contradictory flow directions are rejected with a
``ValueError``; they are never guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fields
from .spec import BodyForce, Domain, Inlet, Outlet

AXES = (0, 1, 2)
_AXIS_NAMES = {0: "x", 1: "y", 2: "z"}
_AXIS_INDEX = {name: index for index, name in _AXIS_NAMES.items()}

# Spec face -> (axis, outward normal direction).
_FACE_FRAME = {
    "xmin": (0, -1),
    "xmax": (0, +1),
    "ymin": (1, -1),
    "ymax": (1, +1),
    "zmin": (2, -1),
    "zmax": (2, +1),
}


def parse_flow_axis(value: int | str | None) -> int | None:
    """Normalise ``flow_axis`` to an integer axis index (or ``None``)."""
    if value is None:
        return None
    if isinstance(value, str):
        axis = _AXIS_INDEX.get(value.lower().strip())
        if axis is None:
            raise ValueError(f"flow_axis must be x, y, or z, got {value!r}")
        return axis
    axis = int(value)
    if axis not in AXES:
        raise ValueError(f"flow_axis must be 0, 1, or 2, got {value!r}")
    return axis


@dataclass(frozen=True)
class FlowFrame:
    """The flow direction and the drag/lift/transverse basis it defines.

    ``axis`` is the grid axis the fluid travels along (0=x, 1=y, 2=z) and
    ``direction`` is ``+1`` when the flow moves towards increasing indices,
    ``-1`` otherwise.  ``lift`` is the first transverse axis (the lowest index
    that is not the flow axis) and ``lateral`` is the second.  For x-flow that
    is the familiar drag=x, lift=y, transverse=z basis.
    """

    axis: int
    direction: int
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]

    def __post_init__(self) -> None:
        if self.axis not in AXES:
            raise ValueError(f"axis must be 0, 1, or 2, got {self.axis!r}")
        if self.direction not in (-1, 1):
            raise ValueError(f"direction must be +1 or -1, got {self.direction!r}")
        if len(self.shape) != 3 or any(int(n) <= 0 for n in self.shape):
            raise ValueError(f"shape must be three positive integers, got {self.shape!r}")
        if len(self.spacing) != 3 or any(float(d) <= 0.0 for d in self.spacing):
            raise ValueError(f"spacing must be three positive lengths, got {self.spacing!r}")
        object.__setattr__(self, "axis", int(self.axis))
        object.__setattr__(self, "direction", int(self.direction))
        object.__setattr__(self, "shape", tuple(int(n) for n in self.shape))
        object.__setattr__(self, "spacing", tuple(float(d) for d in self.spacing))

    # -- basis -------------------------------------------------------------
    @property
    def axis_name(self) -> str:
        return _AXIS_NAMES[self.axis]

    @property
    def tangential_axes(self) -> tuple[int, int]:
        return tuple(i for i in AXES if i != self.axis)  # type: ignore[return-value]

    @property
    def lift_axis(self) -> int:
        return self.tangential_axes[0]

    @property
    def lateral_axis(self) -> int:
        return self.tangential_axes[1]

    @property
    def streamwise_cells(self) -> int:
        return self.shape[self.axis]

    @property
    def streamwise_length(self) -> float:
        return self.streamwise_cells * self.spacing[self.axis]

    @property
    def inlet_plane(self) -> int:
        return 0 if self.direction > 0 else self.streamwise_cells - 1

    @property
    def outlet_plane(self) -> int:
        return self.streamwise_cells - 1 if self.direction > 0 else 0

    @property
    def normal(self) -> np.ndarray:
        """Unit vector along the flow direction."""
        vector = np.zeros(3, dtype=np.float64)
        vector[self.axis] = float(self.direction)
        return vector

    # -- force projection --------------------------------------------------
    def drag(self, vector: np.ndarray | tuple[float, float, float]) -> float:
        """Force component along the flow direction (positive downstream)."""
        return float(self.direction) * float(np.asarray(vector)[self.axis])

    def lift(self, vector: np.ndarray | tuple[float, float, float]) -> float:
        """Transverse force on the first transverse axis."""
        return float(np.asarray(vector)[self.lift_axis])

    def lateral(self, vector: np.ndarray | tuple[float, float, float]) -> float:
        """Transverse force on the second transverse axis."""
        return float(np.asarray(vector)[self.lateral_axis])

    def project(self, vector: np.ndarray | tuple[float, float, float]) -> tuple[float, float, float]:
        """Map a raw force vector to ``(drag, lift, lateral)``."""
        return (self.drag(vector), self.lift(vector), self.lateral(vector))

    # -- derived geometry --------------------------------------------------
    def reference_area(self, solid: np.ndarray) -> float:
        """Projected frontal area of the solid, normal to the flow axis."""
        return fields.frontal_area(solid, self.spacing, axis=self.axis)

    def probe_plane(self, solid: np.ndarray, upstream_body_lengths: float = 1.5) -> int:
        """Plane index for a freestream probe ahead of the body's leading edge.

        ``upstream_body_lengths`` is measured in body lengths along the flow
        axis.  The probe is clamped away from the boundary planes, where the
        populations are overwritten by the inlet/outlet kernels.
        """
        solid = np.asarray(solid, dtype=bool)
        if solid.shape != self.shape:
            raise ValueError(f"solid shape {solid.shape} does not match frame {self.shape}")
        n = self.streamwise_cells
        occupied = np.flatnonzero(solid.any(axis=self.tangential_axes))
        if occupied.size == 0:
            return n // 2
        first = int(occupied[0])
        last = int(occupied[-1])
        leading = first if self.direction > 0 else last
        length = last - first + 1
        offset = int(round(float(upstream_body_lengths) * length))
        raw = leading - self.direction * offset
        if n < 5:
            return int(np.clip(raw, 0, n - 1))
        return int(np.clip(raw, 2, n - 3))

    # -- construction ------------------------------------------------------
    @classmethod
    def from_axis(
        cls,
        axis: int,
        direction: int,
        shape: tuple[int, int, int],
        spacing: tuple[float, float, float],
    ) -> FlowFrame:
        return cls(axis=axis, direction=direction, shape=shape, spacing=spacing)

    @classmethod
    def from_domain(
        cls,
        domain: Domain,
        flow_axis: int | str | None = None,
    ) -> FlowFrame:
        """Build the frame from the domain's inlets/outlets (or a body force).

        All inlets and outlets must imply the same flow axis and direction.
        If ``flow_axis`` is given explicitly it must agree with them.  A domain
        with no inlet/outlet is driven by its body force; if that is absent too
        the direction is ambiguous and a ``ValueError`` is raised.
        """
        shape = domain.shape.grid_shape
        spacing = domain.shape.grid_spacing
        explicit_axis = parse_flow_axis(flow_axis)

        implied: list[tuple[int, int, str]] = []
        for face, bc in domain.boundaries.items():
            if not isinstance(bc, (Inlet, Outlet)):
                continue
            axis, outward = _FACE_FRAME[face]
            # Flow enters away from the inlet face and exits towards the
            # outlet face, so the travel direction is the same for both.
            if isinstance(bc, Inlet):
                direction = -outward
                _check_axis_aligned(bc, face, axis, direction)
            else:
                direction = outward
            implied.append((axis, direction, face))

        if implied:
            axes = {axis for axis, _direction, _face in implied}
            if len(axes) > 1:
                faces = ", ".join(sorted(face for _axis, _dir, face in implied))
                raise ValueError(
                    "ambiguous flow direction: inlet/outlet faces span multiple axes "
                    f"({faces}); use axis-aligned inlets/outlets or an explicit flow_axis"
                )
            axis = implied[0][0]
            directions = {direction for _axis, direction, _face in implied}
            if len(directions) > 1:
                faces = ", ".join(sorted(face for _axis, _dir, face in implied))
                raise ValueError(
                    f"contradictory flow direction on axis {_AXIS_NAMES[axis]!r} from {faces}"
                )
            direction = implied[0][1]
            if explicit_axis is not None and explicit_axis != axis:
                raise ValueError(
                    f"flow_axis {_AXIS_NAMES[explicit_axis]!r} disagrees with the "
                    f"inlet/outlet axis {_AXIS_NAMES[axis]!r}"
                )
            return cls(axis=axis, direction=direction, shape=shape, spacing=spacing)

        # No inlet/outlet: a body-force-driven flow defines the axis.
        driving = domain.driving
        if isinstance(driving, BodyForce):
            force = np.asarray(driving.vector, dtype=np.float64)
            if np.any(force != 0.0):
                axis = int(np.argmax(np.abs(force)))
                direction = 1 if force[axis] > 0.0 else -1
                if explicit_axis is not None and explicit_axis != axis:
                    raise ValueError(
                        f"flow_axis {_AXIS_NAMES[explicit_axis]!r} disagrees with the "
                        f"body-force axis {_AXIS_NAMES[axis]!r}"
                    )
                return cls(axis=axis, direction=direction, shape=shape, spacing=spacing)

        if explicit_axis is not None:
            raise ValueError(
                "cannot determine the flow direction from an explicit flow_axis alone; "
                "add an inlet/outlet pair or a body force"
            )
        raise ValueError(
            "cannot determine the flow direction: add an inlet/outlet pair, a body "
            "force, or pass flow_axis together with one of them"
        )


def _check_axis_aligned(inlet: Inlet, face: str, axis: int, direction: int) -> None:
    """Reject inlets whose velocity is not along the inferred flow axis."""
    velocity = np.asarray(inlet.velocity, dtype=np.float64)
    off_axis = [i for i in AXES if i != axis]
    if any(abs(velocity[i]) > 1e-9 for i in off_axis):
        raise ValueError(
            f"inlet on {face!r} is not axis-aligned (velocity {inlet.velocity!r}); "
            "FlowFrame only supports axis-aligned inlets"
        )
    if velocity[axis] == 0.0:
        raise ValueError(f"inlet on {face!r} has zero velocity along axis {_AXIS_NAMES[axis]!r}")
    if np.sign(velocity[axis]) != direction:
        raise ValueError(
            f"inlet on {face!r} has velocity {inlet.velocity!r}, which points out of "
            "the domain; inlets must point inwards"
        )


__all__ = ["AXES", "FlowFrame", "parse_flow_axis"]
