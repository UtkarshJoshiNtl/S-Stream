"""Run all validation cases and print a summary.

Executes every validation script in sequence and collects the results.
Each script prints its own detailed output; this runner adds a summary table.

Run from simulation/:
    python3 validation/run_all.py [--device cuda] [--quick]

    --quick  Use reduced grid sizes and step counts for fast testing.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def run_script(script: str, args: list[str], device: str) -> tuple[bool, float]:
    """Run a validation script and return (success, elapsed_seconds)."""
    cmd = [sys.executable, script] + args + ["--device", device]
    print(f"\n{'='*70}")
    print(f"Running: {script} {' '.join(args)}")
    print(f"{'='*70}")
    start = time.perf_counter()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.perf_counter() - start
    success = result.returncode == 0
    return success, elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--quick", action="store_true", help="Use reduced parameters for fast testing")
    ap.add_argument("--skip-slow", action="store_true", help="Skip slow validations (cylinder, porous, tesla)")
    args = ap.parse_args()

    device = args.device or "cuda"
    validation_dir = Path(__file__).resolve().parent

    # Define validation cases: (name, script, args)
    if args.quick:
        cases = [
            ("Taylor-Green vortex", "taylor_green.py", ["--n", "32", "--steps", "200"]),
            ("Plane Couette", "couette.py", ["--ny", "16", "--steps", "5000"]),
            ("Dye advection", "advection_diffusion.py", ["--nx", "64", "--steps", "100"]),
            ("Cavity Re=100", "cavity_ghia.py", ["--n", "64", "--steps", "20000"]),
            ("Cavity Re=400", "cavity_ghia_high_re.py", ["--re", "400", "--n", "64", "--steps", "30000"]),
        ]
    else:
        cases = [
            ("Taylor-Green vortex", "taylor_green.py", ["--n", "64", "--steps", "500"]),
            ("Plane Couette", "couette.py", ["--ny", "32", "--steps", "20000"]),
            ("Dye advection", "advection_diffusion.py", ["--nx", "128", "--steps", "200"]),
            ("Cavity Re=100", "cavity_ghia.py", ["--n", "128", "--steps", "80000"]),
            ("Cavity Re=400", "cavity_ghia_high_re.py", ["--re", "400", "--n", "128", "--steps", "100000"]),
            ("Cavity Re=1000", "cavity_ghia_high_re.py", ["--re", "1000", "--n", "128", "--steps", "150000"]),
        ]

    if not args.skip_slow:
        cases.extend([
            ("Cylinder Re=100", "cylinder_re100.py", ["--steps", "30000"]),
            ("Porous media KC", "porous_kc.py", ["--steps", "40000"]),
            ("Stokes sphere", "stokes_sphere.py", []),
            ("Tesla valve", "tesla_valve.py", ["--steps", "50000"]),
        ])

    results = []
    total_start = time.perf_counter()

    for name, script, script_args in cases:
        script_path = validation_dir / script
        if not script_path.exists():
            print(f"\nSKIP: {script} not found")
            results.append((name, False, 0.0, "script not found"))
            continue

        success, elapsed = run_script(str(script_path), script_args, device)
        results.append((name, success, elapsed, ""))

    total_elapsed = time.perf_counter() - total_start

    # Summary.
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    print(f"{'case':>25} {'status':>8} {'time (s)':>10}")
    print("-" * 70)
    for name, success, elapsed, note in results:
        status = "PASS" if success else "FAIL"
        print(f"{name:>25} {status:>8} {elapsed:10.1f}")
    print("-" * 70)
    print(f"{'TOTAL':>25} {'':>8} {total_elapsed:10.1f}")
    print("=" * 70)

    n_pass = sum(1 for _, s, _, _ in results if s)
    n_total = len(results)
    print(f"\n{n_pass}/{n_total} validations passed.")


if __name__ == "__main__":
    main()
