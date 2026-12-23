# Phase 6b — source fitted on measured fields (water only)

Status: bilan approved (2026-12-23), pushed
Branch: `phase-6b-source-fit`

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- `/code-review` at the end of the phase (in place of `/ship`, which may not be called by Claude).

### Scope
- In scope: free-field (water only) measurements; a parametric axisymmetric source fitted on amplitude maps; check of the fitted source with `kspace_first_order_as`; comparison with the measurements; uncertainty budget.
- Out of scope: the absorbing sample and the current geometry in `case.py` (Romain, 2026-12-23: unchanged); Petri-dish measurements; public API changes.
- Privacy: measured values and everything derived from them (fitted parameters, ratios, figures, the file parser, the report) stay in `docs/private/` (not tracked). Public files hold generic code and tests on synthetic data only.

### Tasks (in order)
1. `examples/sylgard_absorber/rayleigh.py`: CW Rayleigh integral of a baffled planar source with a radial velocity profile.
2. `examples/sylgard_absorber/source_fit.py`: tapered-disc profile, power normalisation, beam centre and azimuthal average of a map, window-integrated intensity, least-squares fit on an axial amplitude profile.
3. Check of the tapered source with `kspace_first_order_as` (per-point pressure source) against the Rayleigh integral.
4. Private: data loading, fit on one dataset (axial scan), validation on an independent one (XY map), comparison report, uncertainty budget.
5. Run of the fitted source at dx = 0.05 mm (Romain, 2026-12-13); timing.

### Tests

All tolerances: confirmed by Romain (2026-12-23).

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| T1 | On-axis field, uniform disc | unit | 2ρcU \|sin(k(√(z²+a²)−z)/2)\| | max error / (2ρcU), z from 10 to 250 mm | 1e-4 | numpy |
| T2 | Far-field directivity, uniform disc | unit | 2 J1(ka sin θ)/(ka sin θ) at 5 m | max error of the normalised amplitude, θ ≤ 20° | 1e-2 | numpy |
| T3 | Profile and power | unit | ½ρc ∫(U w)² dS = W | relative error | 1e-6 | numpy |
| T4 | Beam centre and azimuthal average | unit | synthetic off-centre beam | centre error | 0.1 mm | numpy |
| T5 | Fit, origin of z known | unit | synthetic profile, 3 % noise, seeded | errors on radius, edge width, gain | 0.1 mm, 1 mm, 2 % | numpy |
| T6 | Fit, origin of z free | unit | same, shifted by 2 mm | errors on radius, offset | 0.3 mm, 2 mm | numpy |
| V1 | Tapered source, k-space solver | validation | Rayleigh integral | max \|p − p_th\| / max p_th on axis, z from 10 to 60 mm, dx = 0.15 mm | 3e-2 | mlx |

### Physical assumptions and conventions relied upon
- Linear, lossless water; properties from `case.water_properties`.
- Transducer modelled as a baffled planar source with uniform phase. Solver equivalent: mass (pressure) source of plane-wave amplitude ρcU w(r), as in AS2.
- Profile w(r): 1 for r ≤ a − δ/2, raised cosine down to 0 at a + δ/2.
- The amplitude U comes from the radiation-force balance (public table), never from the hydrophone. The hydrophone gain is a free nuisance factor of the fit and is reported, not applied.
- The measured maps carry no phase: a per-point source cannot be back-propagated from them. Deviation from the "per-point source" planned in `CLAUDE.md`.
- The radius and the origin of z are correlated (axial nulls scale as a²/λ): both fits (T5, T6 situations) are reported on the data.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-23 | T1–T6 | empty modules: missing functions (AttributeError) | 6 passed | 820f94c |
| 2026-12-23 | V1 | missing module `kspace_check` (import error: the check had no code yet) | max error 2.0e-3 (tol. 3e-2) | c3a50f3 |
| 2026-12-23 | test_fit_accepts_a_start_close_to_a_bound (review finding) | `least_squares`: x0 is infeasible | 7 passed | 222e732 |

## 3. Decisions taken during the phase
- Parametric source instead of a per-point one (no phase in the measurements).
- The fit uses the RMS voltage (burst amplitude), not the peak values.
- The fitted source is applied in the solver as a mass source (baffled planar source, Rayleigh I), not as the velocity source of the Phase 6a production case.

## 4. Phase report (bilan)

### Built
- `examples/sylgard_absorber/rayleigh.py` (`pressure`), `source_fit.py` (`tapered_disc`, `velocity_for_power`, `source_field`, `beam_centre`, `radial_average`, `window_integral`, `fit_axial`), `kspace_check.py` (`on_axis`).
- Private (not tracked): data loading, fit, validation on an independent map, uncertainty budget, fine-grid run (`docs/private/phase6b/`).

### Test results

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| T1–T6 and start-point test | unit | numpy | see §1 | 7 passed | see §1 (confirmed 2026-12-23) | pass |
| V1 | validation | mlx | max error on axis | 2.0e-3 | 3e-2 (confirmed 2026-12-23) | pass |
| Fast suite | – | numpy, mlx | – | 414 passed | – | pass |

The full validation suite was not rerun: no file of `kspace_mlx/` changed.

### Benchmarks
- Fitted source, domain of 200 mm axial × 30 mm radial (mlx): 50 s at dx = 0.1 mm, 410 s at dx = 0.05 mm.

### Review: findings and how they were handled
- `/code-review` (low) in place of `/ship`: one finding (starting points of `fit_axial` outside its bounds), fixed.

### Deviations from the plan
- One test added after the review.
- The fitted source is not wired into `case.py`: the production case still uses the uniform piston, and no run with the sample was made.
- `/ship` replaced by `/code-review`: Claude may not call it.
- `test_time_per_step_excludes_the_set_up` failed once while the 0.05 mm run was using the machine, and passed on rerun (414 passed). GPU contention is the likely cause, not a proven one.

### Open questions for Romain
- Tolerances of T1–T6 and V1: confirmed (2026-12-23).
- Measurement questions: in the private report.

### Proposed next phase
- Phase 7: power-law absorption (C5), nonlinearity (C6), packaging and release.
