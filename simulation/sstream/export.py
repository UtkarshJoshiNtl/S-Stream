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
from .units import UnitConverter


def _range(array: np.ndarray) -> list[float] | None:
    """Finite [min, max] of an exported field, recorded as metadata."""
    values = np.asarray(array)
    if values.size == 0:
        return None
    return [float(np.nanmin(values)), float(np.nanmax(values))]


def export_result(result: GeneralResult, output_dir: Path) -> dict[str, Path]:
    """Export all simulation data to files.

    Creates:
    - velocity.npz: physical velocity field [nx,ny,nz,3] (m/s)
    - density.npz: physical density field [nx,ny,nz] (kg/m^3)
    - pressure.npz: physical pressure field [nx,ny,nz] (Pa)
    - cp.npz: pressure coefficient field [nx,ny,nz] (dimensionless)
    - vorticity.npz: physical vorticity field [nx,ny,nz,3] (1/s)
    - dye.npz: dye concentration [nx,ny,nz]
    - solid.npz: solid mask [nx,ny,nz]
    - force_history.csv: step,fx_N,fy_N,fz_N,cd,cl (forces in N)
    - metadata.json: all parameters, units, and results

    Returns dict of file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # One converter for every SI <-> lattice quantity written below.
    converter = UnitConverter.from_units(result.units, density_ref=result.fluid.density)

    # Export fields as compressed numpy arrays.  Every array is physical (SI);
    # the metadata states the unit of each one and records lattice scales in a
    # separate block so nothing is left ambiguous.
    np.savez_compressed(
        output_dir / "velocity.npz",
        velocity=result.velocity,
        shape=result.velocity.shape,
        spacing=result.domain.shape.grid_spacing,
        units="m/s",
    )
    paths["velocity"] = output_dir / "velocity.npz"

    np.savez_compressed(
        output_dir / "density.npz",
        density=result.density,
        shape=result.density.shape,
        spacing=result.domain.shape.grid_spacing,
        units="kg/m^3",
    )
    paths["density"] = output_dir / "density.npz"

    np.savez_compressed(
        output_dir / "pressure.npz",
        pressure=result.pressure,
        shape=result.pressure.shape,
        spacing=result.domain.shape.grid_spacing,
        units="Pa",
    )
    paths["pressure"] = output_dir / "pressure.npz"

    np.savez_compressed(
        output_dir / "cp.npz",
        cp=result.cp,
        shape=result.cp.shape,
        spacing=result.domain.shape.grid_spacing,
        units="1",
    )
    paths["cp"] = output_dir / "cp.npz"

    np.savez_compressed(
        output_dir / "vorticity.npz",
        vorticity=result.vorticity,
        shape=result.vorticity.shape,
        spacing=result.domain.shape.grid_spacing,
        units="1/s",
    )
    paths["vorticity"] = output_dir / "vorticity.npz"

    np.savez_compressed(
        output_dir / "dye.npz",
        dye=result.dye,
        shape=result.dye.shape,
        spacing=result.domain.shape.grid_spacing,
        units="1",
    )
    paths["dye"] = output_dir / "dye.npz"

    np.savez_compressed(
        output_dir / "solid.npz",
        solid=result.solid,
        shape=result.solid.shape,
        spacing=result.domain.shape.grid_spacing,
        units="1",
    )
    paths["solid"] = output_dir / "solid.npz"

    # Export frame timeline (if any).  Each frame is a compressed NPZ with the
    # step it was taken at plus the physical fields requested by the manifest.
    if result.frame_data:
        frames_dir = output_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_paths = []
        for entry in result.frame_data:
            step = int(entry["step"])
            frame_path = frames_dir / f"frame_{step:06d}.npz"
            np.savez_compressed(
                frame_path,
                step=step,
                velocity=entry["velocity"],
                density=entry["density"],
                solid=result.solid,
            )
            frame_paths.append(frame_path)
        manifest = {
            "count": len(frame_paths),
            "every": result.frame_steps[1] - result.frame_steps[0] if len(result.frame_steps) > 1 else 0,
            "fields": ["velocity", "density", "solid"],
            "steps": result.frame_steps,
        }
        manifest_path = frames_dir / "frames.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        paths["frames_manifest"] = manifest_path
        paths["frames"] = frames_dir

    # Export force history as CSV.  Force components are newtons; cd/cl are
    # already dimensionless.
    csv_path = output_dir / "force_history.csv"
    with open(csv_path, "w") as f:
        f.write("step,fx_N,fy_N,fz_N,cd,cl\n")
        for i, step in enumerate(result.sample_steps):
            fx_trace = result.fx_trace[i] if i < len(result.fx_trace) else 0.0
            fy_trace = result.fy_trace[i] if i < len(result.fy_trace) else 0.0
            fz_trace = result.fz_trace[i] if i < len(result.fz_trace) else 0.0
            force_vec = np.asarray(converter.force(np.array([fx_trace, fy_trace, fz_trace]))
                            ).tolist()
            fx, fy, fz = force_vec
            cd = result.cd_trace[i] if i < len(result.cd_trace) else 0.0
            cl = result.cl_trace[i] if i < len(result.cl_trace) else 0.0
            f.write(f"{step},{fx:.6e},{fy:.6e},{fz:.6e},{cd:.6f},{cl:.6f}\n")
    paths["force_history"] = csv_path

    # Export metadata as JSON
    box = result.domain.shape
    origin = box.grid_origin
    spacing = box.grid_spacing
    shape3 = box.grid_shape
    cell_centre_bounds = [
        [origin[i], origin[i] + (shape3[i] - 1) * spacing[i]] for i in range(3)
    ]
    metadata = {
        "domain": {
            "shape": {
                "length": box.length,
                "width": box.width,
                "height": box.height,
                "cells_streamwise": box.cells_streamwise,
                "grid_shape": box.grid_shape,
                "grid_spacing": box.grid_spacing,
            },
            "bounds": box.bounds,
            "grid_origin": box.grid_origin,
            "cell_centre_bounds": cell_centre_bounds,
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
            "reynolds_input": result.fluid.reynolds,
        },
        "units": {
            "system": "SI",
            "dx": result.units.dx,
            "dt": result.units.dt,
            "u_lattice": result.units.u_lattice,
            "tau": result.units.tau,
            "nu_lattice": result.units.nu_lattice,
            "smagorinsky": result.units.smagorinsky,
            # Scale factors: physical = lattice * scale.
            "scales": converter.summarize(),
            "fields": {
                "velocity": "m/s",
                "density": "kg/m^3",
                "pressure": "Pa",
                "cp": "1",
                "vorticity": "1/s",
                "dye": "1",
                "solid": "1",
            },
        },
        "field_ranges": {
            "velocity": _range(result.velocity),
            "density": _range(result.density),
            "pressure": _range(result.pressure),
            "cp": _range(result.cp),
            "vorticity": _range(result.vorticity),
            "dye": _range(result.dye),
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
            "reynolds_input": result.reynolds_input,
            "reynolds_effective": result.reynolds_effective,
            "mach": result.mach,
            "tau": result.units.tau,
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
            # Force vectors are reported in newtons; the raw lattice values are
            # reproducible from these with ``units.scales.force``.
            "force": np.asarray(converter.force(result.force)).tolist(),
            "total_force": np.asarray(converter.force(result.total_force)).tolist(),
            "force_units": "N",
        },
        "warnings": result.warnings,
        "report_card": result.report_card(),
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
