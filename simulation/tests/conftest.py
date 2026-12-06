import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --- Live progress meter -------------------------------------------------
# Prints one line per finished test: [done/total] pct% nodeid ... STATUS.
_progress = {"done": 0, "total": 0}


def pytest_collection_finish(session):
    _progress["total"] = len(session.items)
    _progress["done"] = 0


def pytest_runtest_logreport(report):
    if report.when != "call":
        return
    _progress["done"] += 1
    total = _progress["total"]
    if total <= 0:
        return
    pct = 100.0 * _progress["done"] / total
    if report.passed:
        status = "PASSED"
    elif report.failed:
        status = "FAILED"
    elif report.skipped:
        status = "SKIPPED"
    else:
        status = "DONE"
    print(
        f"[{_progress['done']:>3}/{total}] {pct:5.1f}%  {report.nodeid}  ...  {status}",
        flush=True,
    )
