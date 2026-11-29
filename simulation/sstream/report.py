"""A plain-text result sheet.

The report is intentionally quiet about certainty.  It states the grid, the
model, the numbers, and what those numbers are not.  A reader should be able to
tell from this text alone that the result is a voxelized large-eddy simulation
rather than a certified drag measurement.
"""

from __future__ import annotations

import numpy as np

from . import fields
from .pipeline import SolveResult


def summary(result: SolveResult, model_name: str, *, visual: bool = False) -> str:
    tunnel = result.tunnel
    fluid = result.fluid
    nx, ny, nz = tunnel.grid_shape
    area = fields.frontal_area(result.mask.solid, tunnel.grid_spacing)
    peak = float(np.sqrt(np.sum(result.velocity**2, axis=-1)).max())
    rows = [
        "S-Stream — wind tunnel report",
        "",
        f"Model          {model_name}",
        f"Preset         {result.preset.name} ({result.preset.cells_streamwise} cells streamwise)",
        f"Grid           {nx} x {ny} x {nz}  ({result.cells:,} cells)",
        f"Solid cells    {result.mask.solid_count:,}",
        f"Frontal area   {area:.4f} m²",
        "",
        f"Air speed      {fluid.speed:.1f} m/s  (nominal inlet)",
        f"Freestream     {result.freestream_lattice * result.units.dx / result.units.dt:.3f} m/s "
        f"(u={result.freestream_lattice:.4f}) from probe plane x={result.freestream_probe_x}, "
        "1.5 body lengths upstream, averaged over the force window; used for Cd/Cl",
        *_reynolds_rows(result),
    ]
    if not visual:
        rows.append(f"Cd             {result.cd:.3f}")
        rows.append(f"Cl (up)        {result.cl:+.3f}")
        rows.append(f"Cl unsteady    ±{result.cl_amplitude:.3f}  (half peak-to-peak)")
    if result.units.viscosity_clamped:
        rows.append("Coefficients   UNCALIBRATED: lattice viscosity was clamped")
    rows += [
        "",
        f"Lattice        u = {result.units.u_lattice:.3f}, tau = {result.units.tau:.6f}",
        f"Eddy viscosity Cs = {result.units.smagorinsky:.2f}",
        f"Peak |u|/U∞    {peak / result.units.u_lattice:.2f}",
        f"Steps          {result.steps:,} in {result.elapsed:.1f} s on {result.device}",
        "",
        "Method",
        "  D3Q19 lattice Boltzmann, Guo forcing, Smagorinsky eddy viscosity.",
        "  Tunnel walls: run-configured (default slip sides/roof, moving floor;",
        "  --free-slip-walls uses slip walls), fixed-density outlet.",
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
    effective_reynolds = (
        result.units.u_lattice
        * (fluid.reference_length / result.units.dx)
        / result.units.nu_lattice
    )
    return [
        f"Re requested   {result.reynolds:,.0f}  (reference length {fluid.reference_length:.2f} m)",
        f"Re effective   {effective_reynolds:,.0f}  (lattice viscosity; "
        f"{'clamped' if result.units.viscosity_clamped else 'unclamped'})",
    ]
