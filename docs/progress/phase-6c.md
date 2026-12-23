# Phase 6c — Fitted source in the production case

Status: bilan approved (2026-12-23)
Branch: `phase-6c-source-wiring`

## 1. Plan (written before any code; Romain is not asked to approve it)

Go-ahead: Romain, 2026-12-23 (wire the fitted source into the production case, parameters private).

### Scope
- In scope: optional tapered source in `examples/sylgard_absorber/case.py`, parameters read from a private file; check of the velocity-source route used by the case.
- Out of scope: sample geometry (unchanged, Romain 2026-12-23), `kspace_mlx/`, k-Wave references (default inputs unchanged).

### Tasks (in order)
1. `rayleigh.pressure(..., baffle="rigid" | "soft")`: add the second Rayleigh integral (pressure source on a soft baffle), which a velocity (force) source layer is expected to follow.
2. V1b: tapered `ux` source in water against that integral.
3. `Params.source_a`, `Params.source_delta` (default `None`: inputs unchanged); tapered `u_mask`/`ux`, amplitude from `velocity_for_power`.
4. Private parameter file: environment variable `SYLGARD_SOURCE_FILE` (JSON: `a`, `delta` in m), option `--source-file` of `export.py`.
5. Private: effect of rigid vs soft baffle on the on-axis field and on the fit.

### Tests

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| T1 | Soft baffle, uniform disc, on axis | unit | ρcU (e^{-jkz} − (z/s) e^{-jks}), s = √(z²+a²) | max error / (ρcU), z from 10 to 250 mm | 1e-4 | numpy |
| V1b | Tapered velocity source, k-space vs soft-baffle integral | validation | T1 integral | max error / max \|p_th\| on axis, z from 10 to 60 mm | 3e-2 (as V1) | mlx |
| T2 | `source_a`/`source_delta` = None | unit | current inputs | arrays identical | exact | numpy |
| T3 | a = D_tx/2, delta = 0 | unit | current u0, mask, signal | relative difference | 1e-12 | numpy |
| T4 | Tapered case (synthetic a, delta) | unit | `tapered_disc`, `velocity_for_power` | rows of `ux` / (U w(r) sin × Tukey) | 1e-12 | numpy |
| T5 | Parameter file and environment variable | unit | written values | equality; error on a missing key | exact | numpy |

Tolerances: confirmed by Romain (2026-12-23).

### Physical assumptions and k-Wave conventions relied upon
- A velocity source is a momentum (force) source: antisymmetric field on both sides, forward plane-wave amplitude ρcU (Phase 2). Its baffled equivalent is assumed to be the second Rayleigh integral; V1b settles it.
- Pressure sources cannot be used for the piston in this case: `source.p` holds the Dirichlet air cells.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-23 | T1 soft baffle | TypeError: no `baffle` argument | < 1e-4 | ad26f56 |
| 2026-12-23 | V1b velocity source | TypeError: no `kind` argument | max error 9.7e-3 | 4786aee |
| 2026-12-23 | T2-T5 wiring | ImportError: no `with_fitted_source`; then T4: one extra edge cell of zero weight | pass | 9359fae |

## 3. Decisions taken during the phase
- The case keeps its velocity source (`source.p` holds the air cells); its analytical reference is the soft-baffle integral (V1b).
- A sharp edge (`source_delta = 0`) keeps the cell lying on the radius, as the uniform piston does.
- The fitted values are read from a private file only; tests use synthetic values.

## 4. Phase report (bilan)

### Built
- `rayleigh.pressure(..., baffle="rigid" | "soft")`.
- `kspace_check.on_axis(..., kind="pressure" | "velocity")`.
- `Params.source_a`, `Params.source_delta`, `with_fitted_source` (environment variable `SYLGARD_SOURCE_FILE`), `export --source-file`.

### Test results

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| T1-T5 | unit | numpy | see §1 | pass | see §1 (confirmed 2026-12-23) | pass |
| V1b | validation | mlx | max error on axis | 9.7e-3 | 3e-2 (confirmed 2026-12-23) | pass |
| V1 | validation | mlx | max error on axis | 2.0e-3 | 3e-2 | pass |
| Fast suite | - | numpy, mlx | - | 420 passed | - | pass |
| P6 references (default inputs) | validation | numpy, mlx | phase 6 | 20 passed | phase 6 | pass |

### Benchmarks
- None (no change of `kspace_mlx/`).

### Review
- `/code-review low`: no finding returned.

### Deviations from the plan
- None.

### Open questions for Romain
- Settled (2026-12-23): tolerances confirmed; the case uses the soft-baffle fit.

### Proposed next phase
- Phase 7, in order: power-law absorption (C5, 2D), nonlinearity (C6), packaging and release.
