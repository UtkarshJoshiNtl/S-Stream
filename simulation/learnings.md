# S-Stream learnings

Single development journal for the project. Two kinds of entries live here:

- **Development journal** — measurable facts (commit hash, file, test,
  command output) or marked **to verify**.
- **Deferred audit findings** — Tier 3 items from the `simulation/sstream/`
  audit (research grade, not patched). Each records what was found, why it
  was deferred, and what "done" would look like.

Update this file as items are picked up.

## Development journal

### Bug fixes

- **Tau calculation (2026-11-20).** `test_sphere_drag.py` used
  `tau = 0.5 + 9*nu` instead of correct `0.5 + 3*nu`. Effect: effective
  viscosity 3x too high, wrong Reynolds number. Fix: corrected formula;
  results changed from Cd=1.42 to Cd=1.46 (Re=100).
- **Outlet boundary condition (2026-11-20).** `zero_gradient` outlet allowed
  mass accumulation, causing flow deceleration. Fix: `fixed_density` outlet
  in `test_cylinder.py` and `test_sphere_drag.py`.
- **Boundary conditions (2026-11-20).** `periodic=(False, False, False)`
  (all no-slip walls) instead of `periodic=(False, True, True)`. Effect:
  wall effects increased sphere Cd from ~1.46 to ~2.02. Fix: periodic y,z
  boundaries for wind tunnel setup.
- **Drag sign convention (2025-11).** Inconsistent sign between
  `pipeline.py` and `fields.py`. Fix: unified to positive convention; added
  known-sign test.

### Performance findings

- **Memory layout optimization (2025-11).** SoA populations
  `f[q, x, y, z]` instead of AoS `f[x, y, z, q]`. Result: 41.3 → 123.5
  MLUPs (3.0x speedup) on RTX 2050. Guard: Cd bit-identical before/after.
- **Phase 1 optimizations (2026-01).** Common subexpression elimination,
  register reduction in collision kernel. Result: 108.7 → 177.6 MLUPs
  (63.4% improvement). All 101 tests pass.
- **Occupancy/block_dim tuning (2026-11-20).** Tested block_dim = None
  (256), 32, 64, 128, 256 → 174.8, 175.0, 175.6, 181.6, 169.0 MLUPs.
  Conclusion: default block_dim=256 is fine; no tuning needed (null result).
- **FP16 experiment (2026-11-20).** Reverted. FP32 is the only supported
  precision. Only 7% gain (184 vs 173 MLUPs), but Poiseuille 100% error,
  cylinder Cd 10% low, no vortex shedding. Root cause: LBM populations need
  ~4-5 decimal digits; FP16 has ~3. Path forward: DDF-shifting + custom
  16-bit format (not worth complexity for 7% gain).

### Validation methodology

- **Blockage correction.** Cylinder: 13% blockage ratio (D=8,
  height=60) → confined Cd=1.587 vs unconfined ~1.3. Sphere: ~5% blockage →
  Cd systematically high by ~10-18%. Lesson: always report blockage ratio;
  compare to confined literature when possible.
- **Reference selection.** Poiseuille: exact solution (0.38% error,
  threshold 1.5%). Cylinder: confined literature bands (Cd 1.35-1.85,
  St 0.16-0.21). Sphere: Johnson & Patel (1999) Re=100 Cd=1.087, but our
  setup is confined.
- **Force sampling.** Sample every 4 steps after step 10000 (allows wake
  development). Check force-window convergence (early vs late means).
  Report Cd trace for convergence analysis.

### Profiling findings

**Hardware**: RTX 2050 (4GB VRAM, sm_86, ~192 GB/s theoretical bandwidth)

**Baseline**: 176.7 MLUPs on 256×102×77 empty tunnel (tau=0.56, smag=0.12)

**Achievable bandwidth** (copy kernel): 105.2 GB/s

**LBM kernel bandwidth usage**: ~32 GB/s (30% of achievable)

**Bottleneck**: Memory-bound, occupancy-limited (~15% due to vec19 register
vector)

**Not limiting**: VRAM (364 MB / 4 GB), compute (Smagorinsky on/off only 3%
difference)

### Open questions (to verify)

- Warm-up MLUPs (~100-108 at ~1M cells) are RTX 2050 / Warp 1.18.0 numbers;
  other GPUs **to verify**.
- Sphere Cd is systematically high (~10-18%); root cause is grid resolution
  + wall effects, not a bug.
- High-Re Ahmed/DrivAer cases not yet validated against literature.
- Visual mode (`--visual`) pins tau to [0.505, 0.52] for stability; Cd not
  calibrated.

### Full-repo audit (2026-11-27)

- **`fields.q_criterion` slab bug (fixed).** The x-slab slice was applied to
  all three axes (`sx, sy, sz = (slice(x0, x1),) * 3`), so on grids larger
  than `_Q_SLAB_CELLS` (4M cells) every slab after the first stayed
  uninitialized (`np.empty` garbage). Small test grids never triggered it.
  Fixed to a true x-slab; verified multi-slab == single-slab exactly.
- **`_body_planes` bottom-edge slice (fixed).** `argmax` returned the first
  max-count plane, landing flat-topped bodies (Ahmed box) on their bottom
  edge. Now picks the near-max plane closest to the solid centroid.
- **Cp diverging colormap (fixed).** Percentile clim was asymmetric, so
  Cp=0 did not map to neutral white; now symmetric about zero.
- **Dead `docs/` references (fixed).** `docs/` was deleted in the docs
  consolidation but references remained in `README.md`, `sstream/lbm.py`,
  `tests/test_solver.py`, `tests/test_sphere_re100.py`,
  `scripts/diagnostics/tunnel_variants.py`,
  `scripts/diagnostics/steady_tunnel_sphere.py`, and
  `scripts/diagnostics/common.py` (`DATA_DIR` pointed at the deleted
  `docs/diag_data`; now `scripts/diagnostics/data/`).
- **`voxelize` non-integer `supersample` (fixed).** `2.5` would crash VTK
  dimensions/reshape; now rejected.
- **Known risk (not fixed):** CI (`ubuntu-latest`, no GPU) runs the 9 slow
  tests on Warp CPU within a 30 min timeout; unverified whether it fits.

### Voxelization and reporting (2026-11-21)

- **Supersampled voxelization.** `voxelize()` now rasterizes at 2x resolution
  over the model bounding box and majority-votes each coarse cell (volume
  fraction >= 0.5). Thin features covering more than half a cell survive;
  stair-stepping is reduced. `supersample=1` restores plain cell-centre
  sampling. Cube test still exact (1000 cells).
- **Body-plane figures.** `reporting._body_planes` picks the slice with the
  most solid cells per view instead of the tunnel mid-plane, so low/thin
  bodies (Ahmed car, plate) are actually visible. Percentile (2-98) colour
  limits replace auto min/max so outliers no longer wash out panels.
- **Front streamlines.** New `06_streamlines_front.png` (y-z plane through
  the body) — the only face-on view for thin-in-y shapes like plates.
- **Dye stripes widened** (`//8` -> `//6` cells) so they survive
  semi-Lagrangian diffusion further downstream.

### Future work

- **DDF-shifting**: Store `f_shifted = f - w_i` for better numerical
  accuracy (especially FP16).
- **Esoteric-pull**: 50% VRAM reduction via in-place streaming (not needed
  now, VRAM not limiting).
- **FP16 with DDF-shifting**: Would require custom 16-bit format; not worth
  complexity for current gains.

## Deferred audit findings (Tier 3)

### Solver / numerics

- **Preview Cd/Cl are not physically credible.** The Preview preset is a
  stability/visual grid, not a calibrated one; coefficients are relative
  values only. *Done:* a calibrated preset backed by a grid/tau study and
  validation against literature at matched Re and blockage.
- **High-Re under-resolution.** The default car run is Re ≈ 2.4M on ~250k
  cells — the boundary layer is far below cell size and the eddy-viscosity
  floor does real work. *Done:* a refinement sweep showing Cd convergence
  and an honest Re-range statement in `report.txt`.
- **Blockage bias.** The sphere benchmark places a 1.2 m body in a tunnel
  with ~33% bounding-box blockage (up to ~26% cross-section on other
  shapes); Cd is confinement-biased. *Done:* blockage-corrected Cd reported
  alongside raw Cd, plus a tunnel-size sensitivity study.
- **Non-watertight flood-fill silently changes topology.** Mesh repair
  (hole closing) can alter volume/frontal area without reporting the delta.
  *Done:* `report.txt` prints pre/post-repair volume and frontal-area delta
  with a warning threshold.
- **Simple inlet/outlet BCs reflect.** Zero-gradient/fixed-density outlets
  reflect pressure waves back upstream. *Done:* a characteristic or
  non-reflecting outlet, with `test_outlet_reflection.py` extended to
  measure and report a reflection coefficient.
- **Corner BC precedence is now pinned, not derived.** `moving > no_slip >
  free_slip` is documented in `lbm.py` and tested in
  `tests/test_wall_modes.py`. Note the D3Q19 subtlety: y/z corner links
  (two nonzero direction components) resolve identically under every mode
  mix — double specular reflection equals the link reversal — so only
  x-face corners show moving-wall injection. If wall modes are ever
  extended to angled/curved walls, re-derive this.

### Performance / hardware

- **GPU occupancy and kernel audit not done.** No Nsight Compute/Systems
  profile exists for the step kernel, force reduction, or dye advection.
  *Done:* a profile report with occupancy %, per-kernel time breakdown, and
  host-readback sync cost quantified. Known suspects: `plane_speed` probe
  readbacks every sample, `total_wall_force` atomic reduction (now limited
  to the solid bounding box), dye advection every step (now skippable via
  `SolvePlan.dye=False`).
- **CPU fallback has no size guard.** `pick_device()` silently accepts CPU
  for grids that would take hours. *Done:* a warning (or refusal) when CPU
  is selected with cells above a threshold.
- **VRAM estimate is a constant 185 B/cell.** `quality.py` guards on this
  heuristic; on the RTX 2050 (4 GiB) `--quality ultra` (17M cells) is
  refused while `--cells 15000000` passes at ~2.8 GB estimated. Revisit the
  constant if field layout changes (e.g. float64 populations, extra dye
  fields).

### Verification toolkit (from the audit, now partly done)

- **Reproducibility:** same mesh+preset run twice, diff `results.json`.
  Atomic force reduction can introduce run-to-run jitter at the 1e-3 level;
  the high-quality twice-run check (see `reports/high_runs/`) quantifies it.
- **Cross-shape sanity:** sphere/cube/cylinder at identical grid should
  order Cd plausibly (cube > sphere at same Re). Not yet run as a suite.
- **Probe sensitivity:** the secondary freestream probe (1.0 vs 1.5 body
  lengths upstream) now warns when the two planes disagree by >10%.
- **Figure check:** `00_summary.png`/`99_limitations.png` text is now
  word-wrapped so `bbox_inches="tight"` cannot inflate width; data figures
  still vary with content (expected).
