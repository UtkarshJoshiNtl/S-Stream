"""Performance and memory benchmark for S-Stream.

Runs a small LBM simulation and reports steps/second, elapsed time, and
peak resident memory.  This is a smoke benchmark, not a regression suite:
it exists to catch order-of-magnitude regressions and to give users a
quick way to compare hardware.

Usage::

    python benchmarks/run_benchmark.py [--steps N] [--device cpu|cuda]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import resource
import sys
import time
from pathlib import Path

# Allow running from the repository root or the simulation directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sstream.general as general
from sstream.general import GeneralPlan, run_general
from sstream.spec import Box, Domain, Fluid, Inlet, Outlet, Periodic

# Benchmarks measure solver throughput, not physical coverage; disable the
# minimum-flow-through floor so --steps is the actual step count.
general.MIN_FLOW_THROUGHS = 0.0


def _tiny_plan(steps: int, device: str) -> GeneralPlan:
    box = Box(length=0.02, width=0.004, height=0.004, cells_streamwise=32)
    domain = Domain(
        shape=box,
        boundaries={
            "xmin": Inlet.into("xmin", 0.05),
            "xmax": Outlet(mode="fixed_density"),
            "ymin": Periodic(),
            "ymax": Periodic(),
            "zmin": Periodic(),
            "zmax": Periodic(),
        },
    )
    fluid = Fluid(
        speed=0.01,
        kinematic_viscosity=0.01 * 0.02 / 50.0,
        reference_length=0.02,
        density=1000.0,
    )
    return GeneralPlan(
        domain=domain,
        fluid=fluid,
        steps=steps,
        u_lattice=0.05,
        tau=0.65,
        dye=False,
        device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="S-Stream performance benchmark")
    parser.add_argument("--steps", type=int, default=200, help="Number of LBM steps")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--json", action="store_true", help="Emit JSON only")
    args = parser.parse_args()

    plan = _tiny_plan(args.steps, args.device)
    warm_plan = _tiny_plan(5, args.device)

    # Warp prints device/kernel-cache banners to stdout on first use.  Capture
    # them so --json emits a single clean JSON document.
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        # Warm up Warp/CUDA once so the timed run is not dominated by init.
        warm = run_general(warm_plan)
        del warm

        start = time.perf_counter()
        result = run_general(plan)
        elapsed = time.perf_counter() - start

    steps_per_sec = result.steps / elapsed if elapsed > 0 else 0.0
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    report = {
        "steps": result.steps,
        "elapsed_s": elapsed,
        "steps_per_second": steps_per_sec,
        "device": result.device,
        "peak_rss_mb": peak_rss_mb,
        "grid_shape": list(result.shape),
        "regime": result.regime,
        "validity": result.validity,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("S-Stream benchmark")
        print(f"  steps:          {result.steps}")
        print(f"  elapsed:        {elapsed:.3f} s")
        print(f"  steps/sec:      {steps_per_sec:.1f}")
        print(f"  device:         {result.device}")
        print(f"  peak RSS:       {peak_rss_mb:.1f} MB")
        print(f"  grid shape:     {result.shape}")
        print(f"  regime:         {result.regime}")
        print(f"  validity:       {result.validity}")


if __name__ == "__main__":
    main()
