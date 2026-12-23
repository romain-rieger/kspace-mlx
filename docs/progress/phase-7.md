# Phase 7 — Power-law absorption, nonlinearity, packaging and release

Status: approved (2026-12-23)
Branch: `phase-7-absorption-nonlinearity-release`

## 1. Plan (written before any code; Romain is not asked to approve it)

Go-ahead: Romain, 2026-12-23.

### Skills used
- `code-review` (end of phase, replaces `/ship`: Romain, 2026-12-23).

### Scope
- In scope: power-law absorption in 2D (C5); nonlinearity (B/A) in 2D and axisymmetric (C6); README, examples (one called from MATLAB through `pyenv`), `CITATION.cff`, version 0.1.0.
- Out of scope: power-law absorption in the axisymmetric solver (`kspaceFirstOrderAS` is Stokes only); publication on PyPI; change of the production case.

### Tasks (in order)
1. C5: `medium` checks (`alpha_power`, `alpha_mode` = `no_absorption` / `no_dispersion`, `alpha_sign`, `alpha_filter`), fractional-Laplacian operators, equation of state; `docs/formulation.md` §6.2.
2. C6: `medium.BonA`, nonlinear mass conservation and equation of state; `docs/formulation.md` §1.
3. Non-regression: full validation and GPU suites, time per step without the new features.
4. Release: README, examples, `CITATION.cff`, `pyproject.toml`.

### Tests

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| M7 | Medium checks and coefficients τ, η | unit | k-Wave 1.4.1 formulas | relative difference; error messages | 1e-12 | numpy |
| A5a | Plane wave, attenuation, y = 1.1 and 1.5 | unit | dispersion relation of the model (§3) | relative error at 0.5–2 MHz | 2e-2 | numpy, mlx |
| A5d | Same waves, phase speed | unit | dispersion relation of the model (§3) | relative error | 1e-3 | numpy, mlx |
| V-C5 | y = 1.5; y = 1.05 (`no_dispersion` with y = 1); heterogeneous `alpha_coeff`; `alpha_sign`, `alpha_filter` | validation | k-Wave double / single | e_inf, e_2 | 1e-6 / 1e-3 | numpy, mlx |
| A6 | Nonlinear plane wave before shock, harmonics 1–3 at σ ≤ 0.6 | unit | Fubini, 2 J_n(nσ)/(nσ) | error / source amplitude | 2e-2 | numpy, mlx |
| V-C6 | 2D: lossless, with power-law and Stokes absorption, `BonA` = 0, heterogeneous `BonA` | validation | k-Wave double / single | e_inf, e_2 | 1e-6 / 1e-3 | numpy, mlx |
| V-C6as | Axisymmetric nonlinear piston | validation | `kspaceFirstOrderAS` double / single | e_inf, e_2 | 1e-6 / 1e-3 | numpy, mlx |
| R7 | Without `BonA` and power law: results of all earlier references; time per step | validation | earlier phases; `benchmarks/run.py` | tolerances of each phase; time ratio | time ratio ≤ 1.1 | numpy, mlx |

Tolerances of M7, A5a, A5d, A6 and R7 confirmed by Romain (2026-12-23).

### Physical assumptions and k-Wave conventions relied upon (read in k-Wave 1.4.1, not transcribed)
- Power law: p = c0² (ρ + τ F⁻¹{k^(y−2) F{ρ0 ∇·u}} − η F⁻¹{k^(y−1) F{ρ}}), τ = −2 α0 c0^(y−1), η = 2 α0 c0^y tan(πy/2), k^(·) = 0 at k = 0. Selected by `alpha_coeff` without `alpha_mode = 'stokes'`; 0 ≤ y < 3, scalar; y = 1 only with `no_dispersion`.
- Nonlinearity: selected by the presence of `BonA` (also when 0); mass equation with (2ρ + ρ0) ∇·u, equation of state with (B/A) ρ²/(2ρ0).

### Tests of earlier phases superseded (announced to Romain, 2026-12-23)
They assert that features added by this phase are rejected.
- `tests/test_medium.py::test_medium_input_checks`: the entry expecting "Phase 7" for `alpha_power = 1.5` without `alpha_mode`.
- `tests/test_medium.py::test_unsupported_medium_fields_raise`, cases `BonA` and `alpha_sign`.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-23 | M7, A5a, A5d | power law not implemented | attenuation ≤ 6.0e-3, speed ≤ 3.2e-4 | c5f7aac |
| 2026-12-23 | V-C5 | references (implementation done) | numpy ≤ 5.1e-15, mlx ≤ 2.3e-6 | 5c3256c |
| 2026-12-23 | M7, A6 | `BonA` rejected | harmonics ≤ 1.2e-4 | 7ff8066 |
| 2026-12-23 | V-C6, V-C6as | references (implementation done) | numpy ≤ 2.0e-14, mlx ≤ 6.5e-6; linear differs by 9e-2 | 0941cd1 |
| 2026-12-23 | Review findings | (see §4) | warnings missing or worded for Stokes only | 437 fast tests pass | 3d6c91d |

## 3. Decisions taken during the phase
- **Stop on A5a (2026-12-23).** Attenuation vs α0 ω^y: 2.4e-2 (y = 1.5), 3.1e-2 (y = 1.1), tolerance 2e-2. The deviation is that of the continuous operator model itself, which follows α0 ω^y to first order only: its dispersion relation ω² = c0² k² (1 + iωτ k^(y−2) − η k^(y−1)) gives −2.3e-2 and −3.0e-2 at 2 MHz. Solver vs that relation: attenuation 1.6e-3 / 6.0e-3, speed 3.2e-4 / 1.0e-4. Proposed: use the relation as reference of A5a and A5d, same tolerances. Accepted by Romain (2026-12-23).

## 4. Phase report (bilan)

### Built
- Power-law absorption in 2D (`alpha_coeff`, `alpha_power`, `alpha_mode`, `alpha_sign`, `alpha_filter`).
- Nonlinearity (`medium.BonA`), 2D and axisymmetric.
- Version 0.1.0: `README.md`, `CITATION.cff`, examples `nonlinear_absorbing_2d.py` and `matlab_pyenv.m` (both run).

### Test results

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| M7 | unit | numpy | coefficients, errors | pass | 1e-12 | pass |
| A5a | unit | numpy, mlx | attenuation vs model relation | 6.0e-3 | 2e-2 | pass |
| A5d | unit | numpy, mlx | phase speed vs model relation | 3.2e-4 | 1e-3 | pass |
| A6 | unit | numpy, mlx | harmonics 1-3 vs Fubini | 1.2e-4 | 2e-2 | pass |
| V-C5 | validation | numpy / mlx | e_inf | 5.1e-15 / 2.3e-6 | 1e-6 / 1e-3 | pass |
| V-C6, V-C6as | validation | numpy / mlx | e_inf | 2.0e-14 / 6.5e-6 | 1e-6 / 1e-3 | pass |
| R7 (earlier references) | validation | numpy, mlx | full suite | 122 passed | per phase | pass |
| R7 (time per step) | benchmark | mlx | phase 7 / main | <= 1.0 | 1.1 | pass |
| Fast suite | - | numpy, mlx | - | 437 passed | - | pass |

### Benchmarks
Median of 3 runs, 300 steps, mlx: `as_target` 6.35 ms (main) and 6.31 ms (phase 7); `cart2d` 4.92 ms and 4.89 ms.

### `/code-review high`: findings and how they were handled
No computation bug. Ten minor findings, all handled: warnings for ignored absorption options and for the Dirichlet source; behaviour of a Dirichlet source with `BonA` documented and tested; module and formulation texts; `docs/context.md`; README (y = 1); `validation` marker on the C6 visibility test; commit hashes and R7 in this file; two articles added to `CITATION.cff`.

### Packaging
- `pip install` into a fresh environment (not editable): version 0.1.0, the README example runs, `CITATION.cff` parses as YAML.

### Deviations from the plan
- Reference of A5a and A5d changed to the dispersion relation of the model (§3, accepted by Romain).
- Tests of earlier phases removed because superseded (§1).
- R7 time per step measured with mlx only, not numpy.
- The full validation run predates the review fixes (warnings and texts); the fast suite, V-C5 and V-C6 were rerun after them.

### Open questions for Romain
1. Tolerances of M7, A5a, A5d, A6, R7.
2. `CITATION.cff`: affiliation and ORCID to add?
3. Release: tag `v0.1.0` in addition to `phase-7`?

### Proposed next phase
- The roadmap of `CLAUDE.md` ends here. Possible follow-up: absolute comparison with the measurements once the open experimental items are settled.
