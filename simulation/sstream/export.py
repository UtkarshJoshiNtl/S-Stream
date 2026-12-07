"""Export simulation results to raw data files.

Exports all simulation data in standard formats that users can visualize
with any tool (ParaView, Mayavi, Plotly, etc.).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .general import GeneralResult
from .provenance import build_provenance
from .spec import Domain


def export_result(result: GeneralResult, output_dir: Path) -> dict[str, Path]:
    """Export all simulation data to files.

    Creates:
    - velocity.npz: velocity field [nx,ny,nz,3]
    - density.npz: density field [nx,ny,nz]
    - vorticity.npz: vorticity field [nx,ny,nz,3]
    - dye.npz: dye concentration [nx,ny,nz]
    - solid.npz: solid mask [nx,ny,nz]
    - force_history.csv: step,fx,fy,fz,cd,cl
    - metadata.json: all parameters and results

    Returns dict of file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # Export fields as compressed numpy arrays
    np.savez_compressed(
        output_dir / "velocity.npz",
        velocity=result.velocity,
        shape=result.velocity.shape,
        spacing=result.domain.shape.grid_spacing,
    )
    paths["velocity"] = output_dir / "velocity.npz"

    np.savez_compressed(
        output_dir / "density.npz",
        density=result.density,
        shape=result.density.shape,
        spacing=result.domain.shape.grid_spacing,
    )
    paths["density"] = output_dir / "density.npz"

    np.savez_compressed(
        output_dir / "vorticity.npz",
        vorticity=result.vorticity,
        shape=result.vorticity.shape,
        spacing=result.domain.shape.grid_spacing,
    )
    paths["vorticity"] = output_dir / "vorticity.npz"

    np.savez_compressed(
        output_dir / "dye.npz",
        dye=result.dye,
        shape=result.dye.shape,
        spacing=result.domain.shape.grid_spacing,
    )
    paths["dye"] = output_dir / "dye.npz"

    np.savez_compressed(
        output_dir / "solid.npz",
        solid=result.solid,
        shape=result.solid.shape,
        spacing=result.domain.shape.grid_spacing,
    )
    paths["solid"] = output_dir / "solid.npz"

    # Export force history as CSV
    csv_path = output_dir / "force_history.csv"
    with open(csv_path, "w") as f:
        f.write("step,fx,fy,fz,cd,cl\n")
        for i, step in enumerate(result.sample_steps):
            fx = result.fx_trace[i] if i < len(result.fx_trace) else 0.0
            fy = result.fy_trace[i] if i < len(result.fy_trace) else 0.0
            fz = result.fz_trace[i] if i < len(result.fz_trace) else 0.0
            cd = result.cd_trace[i] if i < len(result.cd_trace) else 0.0
            cl = result.cl_trace[i] if i < len(result.cl_trace) else 0.0
            f.write(f"{step},{fx:.6f},{fy:.6f},{fz:.6f},{cd:.6f},{cl:.6f}\n")
    paths["force_history"] = csv_path

    # Export metadata as JSON
    metadata = {
        "domain": {
            "shape": {
                "length": result.domain.shape.length,
                "width": result.domain.shape.width,
                "height": result.domain.shape.height,
                "cells_streamwise": result.domain.shape.cells_streamwise,
                "grid_shape": result.domain.shape.grid_shape,
                "grid_spacing": result.domain.shape.grid_spacing,
            },
            "boundaries": {
                face: {
                    "type": type(bc).__name__,
                    **{k: v for k, v in bc.__dict__.items() if not k.startswith("_")},
                }
                for face, bc in result.domain.boundaries.items()
            },
            "has_solid": result.domain.solid is not None,
            "has_driving": result.domain.driving is not None,
        },
        "fluid": {
            "speed": result.fluid.speed,
            "kinematic_viscosity": result.fluid.kinematic_viscosity,
            "density": result.fluid.density,
            "reference_length": result.fluid.reference_length,
            "reynolds": result.fluid.reynolds,
        },
        "units": {
            "dx": result.units.dx,
            "dt": result.units.dt,
            "u_lattice": result.units.u_lattice,
            "tau": result.units.tau,
            "nu_lattice": result.units.nu_lattice,
            "smagorinsky": result.units.smagorinsky,
        },
        "results": {
            "steps": result.steps,
            "elapsed": result.elapsed,
            "device": result.device,
            "cd": result.cd,
            "cl": result.cl,
            "cd_std": result.cd_std,
            "cl_std": result.cl_std,
            "cl_amplitude": result.cl_amplitude,
            "reference_area": result.reference_area,
            "blockage": result.blockage,
            "freestream_lattice": result.freestream_lattice,
            "freestream_probe_plane": result.freestream_probe_plane,
            "freestream_lattice_secondary": result.freestream_lattice_secondary,
            "freestream_probe_plane_secondary": result.freestream_probe_plane_secondary,
            "flow_frame": {
                "axis": result.flow_axis,
                "axis_name": "xyz"[result.flow_axis],
                "direction": result.flow_direction,
                "drag_axis": result.flow_axis,
                "lift_axis": [i for i in range(3) if i != result.flow_axis][0],
                "lateral_axis": [i for i in range(3) if i != result.flow_axis][1],
            },
            "converged": result.converged,
            "convergence_change": result.convergence_change,
            "convergence_tol": result.convergence_tol,
            "force": result.force.tolist(),
            "total_force": result.total_force.tolist(),
        },
        "warnings": result.warnings,
    }

    # Provenance is hashed from the same reportable config, so a manifest is
    # reproducible even when the full domain description is large.
    metadata["provenance"] = build_provenance(
        config={
            "domain": metadata["domain"],
            "fluid": metadata["fluid"],
            "units": metadata["units"],
            "steps": result.steps,
        },
        device=result.device,
    )

    json_path = output_dir / "metadata.json"
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    paths["metadata"] = json_path

    return paths


def export_domain(domain: Domain, output_dir: Path) -> dict[str, Path]:
    """Export domain specification without running simulation.

    Useful for inspecting domain configuration before solving.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    metadata = {
        "domain": {
            "shape": {
                "length": domain.shape.length,
                "width": domain.shape.width,
                "height": domain.shape.height,
                "cells_streamwise": domain.shape.cells_streamwise,
                "grid_shape": domain.shape.grid_shape,
                "grid_spacing": domain.shape.grid_spacing,
            },
            "boundaries": {
                face: {
                    "type": type(bc).__name__,
                    **{k: v for k, v in bc.__dict__.items() if not k.startswith("_")},
                }
                for face, bc in domain.boundaries.items()
            },
            "has_solid": domain.solid is not None,
            "has_driving": domain.driving is not None,
        }
    }

    json_path = output_dir / "domain.json"
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    paths["domain"] = json_path

    return paths


__all__ = ["export_result", "export_domain"]
