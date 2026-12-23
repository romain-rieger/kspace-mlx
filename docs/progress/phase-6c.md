# Phase 6c — Fitted source in the production case

Status: plan written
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

Tolerances to be confirmed by Romain.

### Physical assumptions and k-Wave conventions relied upon
- A velocity source is a momentum (force) source: antisymmetric field on both sides, forward plane-wave amplitude ρcU (Phase 2). Its baffled equivalent is assumed to be the second Rayleigh integral; V1b settles it.
- Pressure sources cannot be used for the piston in this case: `source.p` holds the Dirichlet air cells.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|

## 3. Decisions taken during the phase

## 4. Phase report (bilan)
