# Final audit log — v0.1-alpha push

Working log for the six-step task. Entries record what was done, the commit,
and anything uncertain. Uncertain claims are marked **UNVERIFIED**.

## Step 1 — Defaults and honest numbers

Plan (interpretation decisions, flagged for review):

- "Default tau: 0.6" is implemented as a *minimum* relaxation time
  (`--tau`, default `0.6`, `--tau auto` disables the floor). For air at the
  default grid the viscosity-derived tau is ~0.500002, so the floor pins the
  run at exactly tau = 0.6, matching the audit's "numerically quiet
  baseline" (docs/audit/part2.md, Batch 2.5). If a user picks a much more
  viscous fluid the computed tau can exceed 0.6 and is kept — a hard pin
  would have been less honest there.
- "Default floor: free-slip" adds `FREE_SLIP_TUNNEL_MODES` (all four faces
  specular) as the pipeline default when `SolvePlan.wall_modes` is None.
  `TUNNEL_WALL_MODES` (moving floor) is kept and exposed via `--moving-floor`.
  `VALIDATION_WALL_MODES`/`--free-slip-walls` unchanged.
- "~5 flow-throughs, average over last 2" is enforced inside `run_case`
  (`MIN_FLOW_THROUGHS = 5`), so every caller — CLI, tests, library — gets
  the same averaging contract. The Cd/Cl/force means and the freestream
  probe average now use only samples inside the last-2-flow-through window;
  the full trace is still stored for the convergence page.
- "converged / NOT CONVERGED": `SolveResult.converged` is True only when a
  `--convergence-tol` run actually met it; anything else (False or None)
  prints NOT CONVERGED.

Done:

- `lbm.py`: added `FREE_SLIP_TUNNEL_MODES` (all faces specular); density
  abort now appends a moving-floor instability hint when a `moving` wall is
  configured.
- `pipeline.py`: `SolvePlan.min_tau` (default 0.0 = pure physics; CLI passes
  0.6); default walls now `FREE_SLIP_TUNNEL_MODES`; `MIN_FLOW_THROUGHS = 5`
  enforced inside `run_case`; Cd/Cl/Cl-amp/force/probe-speed means now use
  only samples in the last `AVERAGING_FLOW_THROUGHS = 2` flow-throughs
  (fallback: whole trace if <3 window samples); new `SolveResult` fields
  `cd_std`, `cl_std`, `wall_modes`, `reference_area`, `effective_reynolds`.
- `cli.py`: `--tau TAU|auto` (default 0.6), `--moving-floor` flag
  (mutually exclusive with `--free-slip-walls`), results.json gains
  `cd_std`, `cl_std`, `effective_reynolds`, `reference_area_m2`,
  `cd_area_m2`, `drag_force_n`; `wall_modes` now reports the effective set.
- `report.py`: title marks "Low-Reynolds comparison"; Re effective
  (simulated) vs Re requested (not simulated); Cd/Cl at 2 s.f. with ±std,
  CdA, drag force in N, CONVERGED/NOT CONVERGED, UNPHYSICAL on Cd<0.
- `reporting.py`: summary lines show Re_eff + requested-not-simulated,
  actual steps run, Cd±std, converged flag; velocity panels now labelled
  U/U_inf (normalised by the measured probe freestream).

Test change (documented, assertion unchanged):
`test_convergence_detector_reports_never_converged_when_tolerance_unmet`
used `kinematic_viscosity=1.0` (steady Stokes wake).  With the new >=5
flow-through floor the run legitimately converges, so `converged=True` was
the *correct* answer and the never-converged path went untested.  The fluid
is now `kinematic_viscosity=0.05` (unsteady wake); the assertions
(`converged is False`, warning text) are identical.

Verification: `pytest tests -m "not slow"` → 106 passed.  Slow GPU tests
pending (Step 5).

## Step 2 — README and GitHub

- Rewrote `README.md` in the required section order (status banner, what it
  is, quickstart, one sample image, validated table, known problems, what I
  learned, roadmap, references/credits, LLM statement). Plain sentences, no
  marketing words, concrete numbers only.
- Validation table uses the numbers the tests actually check: Poiseuille
  0.38%, cylinder/sphere *measured regression baselines* (explicitly labelled
  as not-literature), and sphere-vs-Johnson&Patel within 20%.
- GitHub: description set to the required WIP string; topics now
  lattice-boltzmann-method, fluid-simulation, cfd,
  computational-fluid-dynamics, cuda, gpu-computing, python. No
  pyside6-desktop-application topic was present, so nothing to remove.
- LICENSE (MIT) already existed. No personal paths in committed files
  (grep-verified). No PyPI/publish config in pyproject.toml.
- README links `docs/audit/` for the logs.
- Quickstart timing "about two minutes" is from a preview run that shared
  the GPU with a slow test; re-measure in Step 5 and correct if needed.
  **UNVERIFIED** until then.
