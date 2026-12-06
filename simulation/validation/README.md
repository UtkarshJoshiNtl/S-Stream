# Validation scripts (historical, being rebuilt)

These scripts are the source of the old `VALIDATION.md` table. **They are
not trustworthy yet.** They do not assert tolerances, do not emit a
structured result schema, and `run_all.py` historically treated a zero exit
code as PASS.

Phase 1 replaces them with a `ValidationCase` harness that:

- asserts a tolerance and records the uncertainty,
- emits structured JSON,
- exits nonzero when an assertion fails,
- generates `VALIDATION.md` from the JSON rather than hand-editing numbers.

Until that lands, treat every number produced by these files as unverified.
Do not add new validation cases to this directory without the harness.
