"""Run the assertion-backed validation suite.

Every case must run real work, report quantities, and pass its pre-registered
tolerance.  The runner writes a machine-readable JSON report and can render
``VALIDATION.md`` from it; it exits nonzero if any assertion fails.

Usage (from ``simulation/``)::

    python -m validation.run_all --list
    python -m validation.run_all --quick
    python -m validation.run_all --case couette --case poiseuille
    python -m validation.run_all --md ../VALIDATION.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from validation.cases import CASES
from validation.harness import (
    ToleranceLockError,
    ValidationError,
    load_tolerances,
    render_markdown,
    run_cases,
    write_json,
)

VALIDATION_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = VALIDATION_DIR / "results" / "validation.json"
DEFAULT_TOLERANCES = VALIDATION_DIR / "tolerances.toml"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sstream validate",
        description="Run assertion-backed physics validation cases.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list registered case ids and exit",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="cases",
        metavar="ID",
        help="run only this case (repeatable)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="reduced resolutions/step counts for a fast check",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require every registered case, no quick mode; for release gates",
    )
    parser.add_argument("--device", default=None, help="Warp device (default: auto)")
    parser.add_argument(
        "--json",
        type=Path,
        default=DEFAULT_JSON,
        help=f"JSON report path (default: {DEFAULT_JSON})",
    )
    parser.add_argument(
        "--md",
        type=Path,
        default=None,
        help="also render a Markdown report to this path",
    )
    parser.add_argument(
        "--tolerances",
        type=Path,
        default=DEFAULT_TOLERANCES,
        help=f"tolerance table (default: {DEFAULT_TOLERANCES})",
    )
    return parser.parse_args(argv)


def _select(names: list[str] | None, *, strict: bool) -> list[str]:
    if names is None:
        return list(CASES)
    unknown = sorted(set(names) - set(CASES))
    if unknown:
        raise ValidationError(
            f"unknown validation case(s): {unknown}; choose from {sorted(CASES)}"
        )
    selected = list(dict.fromkeys(names))
    if strict and set(selected) != set(CASES):
        missing = sorted(set(CASES) - set(selected))
        raise ValidationError(
            f"--strict requires every registered case; missing: {missing}"
        )
    return selected


def _print_summary(report, json_path: Path) -> None:
    summary = report.summary
    print()
    print(f"{'case':<24} {'status':>8} {'assertions':>10} {'work':>12} {'time (s)':>9}")
    print("-" * 68)
    for case in report.cases:
        print(
            f"{case.name:<24} {case.status.upper():>8} {len(case.assertions):>10} "
            f"{case.work_units:>12} {case.elapsed_s:>9.2f}"
        )
    print("-" * 68)
    print(
        f"total: {summary['total']}  passed: {summary['passed']}  "
        f"failed: {summary['failed']}  errored: {summary['errored']}"
    )
    for case in report.cases:
        if case.error:
            print(f"  error [{case.name}]: {case.error}", file=sys.stderr)
        for assertion in case.assertions:
            if not assertion.passed:
                print(
                    f"  fail  [{case.name}/{assertion.quantity}] "
                    f"{assertion.value:.6g} vs {assertion.reference:.6g} "
                    f"(rel err {assertion.relative_error:.3%})",
                    file=sys.stderr,
                )
    print(f"report: {json_path}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.list:
        for name, factory in CASES.items():
            print(f"{name}\t{factory.category}")
        return 0

    try:
        selected = _select(args.cases, strict=args.strict)
        if args.strict and args.quick:
            raise ValidationError("--strict cannot be combined with --quick")
        tolerances = load_tolerances(args.tolerances)
        cases = [CASES[name](device=args.device) for name in selected]
        report = run_cases(cases, tolerances, quick=args.quick)
        json_path = write_json(report, args.json)
        if args.md is not None:
            args.md.write_text(
                render_markdown(report, json_path=str(args.json)),
                encoding="utf-8",
            )
            print(f"markdown: {args.md}")
    except ToleranceLockError as exc:
        print(f"sstream validate: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"sstream validate: {exc}", file=sys.stderr)
        return 2

    _print_summary(report, json_path)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
