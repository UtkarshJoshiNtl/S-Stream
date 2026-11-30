"""A plain-text result sheet.

The report is intentionally quiet about certainty.  It states the grid, the
model, the numbers, and what those numbers are not.  A reader should be able to
tell from this text alone that the result is a voxelized large-eddy simulation
rather than a certified drag measurement.
"""

from __future__ import annotations

import numpy as np

from . import fields
from .lattice import TAU_MIN
from .pipeline import SolveResult


def _g2(value: float) -> str:
    """Two significant digits, the precision this report claims."""
    return f"{value:.2g}"


def summary(result: SolveResult, model_name: str, *, visual: bool = False) -> str:
    tunnel = result.tunnel
    fluid = result.fluid
    nx, ny, nz = tunnel.grid_shape
    area = result.reference_area or fields.frontal_area(
        result.mask.solid, tunnel.grid_spacing
    )
    peak = float(np.sqrt(np.sum(result.velocity**2, axis=-1)).max())
    rows = [
        "S-Stream — wind tunnel report — Low-Reynolds comparison",
        "",
        f"Model          {model_name}",
        f"Preset         {result.preset.name} ({result.preset.cells_streamwise} cells streamwise)",
        f"Grid           {nx} x {ny} x {nz}  ({result.cells:,} cells)",
        f"Solid cells    {result.mask.solid_count:,}",
        f"Reference area {area:.4f} m²  (voxel silhouette, x-normal)",
        "",
        f"Air speed      {fluid.speed:.1f} m/s  (nominal inlet)",
        f"Freestream     {result.freestream_lattice * result.units.dx / result.units.dt:.3f} m/s "
        f"(u={result.freestream_lattice:.4f}) from probe plane x={result.freestream_probe_x}, "
        "1.5 body lengths upstream, averaged over the last 2 flow-throughs; used for Cd/Cl",
        *_reynolds_rows(result),
    ]
    if not visual:
        converged = "CONVERGED" if result.converged is True else "NOT CONVERGED"
        rows += [
            f"Cd             {_g2(result.cd)} ± {_g2(result.cd_std)}  "
            "(mean ± std, last 2 flow-throughs)",
            f"CdA            {_g2(result.cd * area)} m²  (Cd × reference area)",
            f"Drag force     {_g2(result.force[0] * fluid.density * result.units.dx**4 / result.units.dt**2)} N",
            f"Cl (+z)        {result.cl:+.2g} ± {_g2(result.cl_std)}  (vertical, floor-mounted)",
            f"Cl unsteady    ±{_g2(result.cl_amplitude)}  (half peak-to-peak)",
            f"Convergence    {converged}",
        ]
        if result.cd < 0.0:
            rows.append("UNPHYSICAL: Cd < 0 — check setup (body placement, walls, units)")
    if result.units.viscosity_clamped:
        rows.append(
            "Coefficients   UNCALIBRATED: tau fixed at "
            f"{result.units.tau:.4g} (stability floor {TAU_MIN}); the requested "
            "viscosity is not simulated"
        )
    rows += [
        "",
        f"Lattice        u = {result.units.u_lattice:.3f}, tau = {result.units.tau:.6f}",
        f"Eddy viscosity Cs = {result.units.smagorinsky:.2f}",
        f"Peak |u|/U∞    {peak / result.units.u_lattice:.2f}",
        f"Steps          {result.steps:,} in {result.elapsed:.1f} s on {result.device} "
        f"({result.cells * result.steps / max(result.elapsed, 1e-9) / 1e6:.1f} MLUPs)",
        "",
        "Method",
        "  D3Q19 lattice Boltzmann, Guo forcing, Smagorinsky eddy viscosity.",
        "  Tunnel walls: free-slip on all faces by default (--moving-floor opts",
        "  into a moving floor; --free-slip-walls is the same as the default),",
        "  fixed-density outlet.",
        "  Pressure is the LBM equation of state p = cs² rho.  Cd uses the voxel",
        "  silhouette as the reference area and the probe freestream above, not",
        "  the nominal inlet speed.",
        "",
        "Limits",
        "  The geometry is voxelized, so small features and thin panels are lost.",
        "  At this Reynolds number the boundary layer is far below the cell size;",
        "  the eddy-viscosity floor is doing real work.  Treat Cd/Cl as relative",
        "  values for comparing shapes, not as certified drag figures.",
        "  Cd is indicative, not calibrated: it is valid for comparing shapes and",
        "  orientations of the same model, not as a drag figure to quote against",
        "  a physical measurement.",
        "  The model sits in a confined tunnel; wall treatment, blockage, and",
        "  floor/roof interference are part of these numbers.",
        f"  This run used the {result.preset.name} grid; rerun with --cells/--quality",
        "  final for finer voxelization and longer force sampling.",
    ]
    if result.warnings:
        rows.extend(["", "Warnings"] + [f"  - {line}" for line in result.warnings])
    return "\n".join(rows)


def _reynolds_rows(result: SolveResult) -> list[str]:
    fluid = result.fluid
    return [
        f"Re effective   {result.effective_reynolds:,.0f}  (lattice viscosity; "
        f"this is what is simulated; "
        f"{'clamped' if result.units.viscosity_clamped else 'unclamped'})",
        f"Re requested   {result.reynolds:,.0f}  (reference length "
        f"{fluid.reference_length:.2f} m; requested, not simulated)",
    ]
