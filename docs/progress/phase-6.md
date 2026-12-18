# Phase 6a — Production case without experimental data

Status: bilan approved by Romain (2026-12-18); `/ship` review done, findings addressed
Branch: `phase-6-production-case`

Phase 6 is split in two (Romain, 2026-12-09): **6a** (this file) needs no measured data; **6b** (source fitted on measured fields, comparison with the hydrophone maps and the balance, uncertainty budget) is planned when the experimental information is available (`docs/private/`, not tracked).

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- `matlab -batch` in a background shell: k-Wave reference runs (`matlab/ref_P*.m`) and timings.
- MATLAB MCP server: short checks (equivalence of the Python case builder with Romain's MATLAB construction).
- End of phase: `/ship` (review only), typed by Romain.

### Scope
- In scope:
  - a case builder for Romain's configuration (planar piston, water, Sylgard 184 sample, free surface), in `examples/sylgard_absorber/`, reproducing the k-Wave inputs of his scripts (grid sizes, medium maps for the four geometries `plan`, `entree_pyr`, `sortie_cone`, `sortie_nerv`, piston source, Dirichlet p = 0 in the air, control sensors), with the water temperature, the operating voltage, the acoustic power and the geometry as parameters;
  - validation of kspace-mlx against k-Wave on this case, at dx = 0.3 mm and at the production step dx = 0.1 mm;
  - convergence dx = 0.1 / 0.05 mm on output quantities (reported, no pass criterion);
  - radial transforms by DCT/DST of length Ny instead of FFTs of the 4 Ny mirrored field, if a prototype shows a gain ≥ 1.3 at the target size (go / no-go recorded in §3);
  - a cheaper k-space correction for sources with one signal per point.
- Out of scope: anything that needs the measurements (6b); post-processing of reflection / transmission / absorption ratios (Romain's MATLAB scripts keep doing it); elastic Sylgard; burst of 200 cycles at dx = 0.05 mm (memory to be checked first).

### Tasks (in order)
1. Case builder (`examples/sylgard_absorber/case.py`): parameters (dataclass) with two presets: `romain_2026_12` (values of his `parametres_simu.m`: 18.5 °C, 150 mVpp, k V² fit) and `production` (22.25 °C, 165 mVpp, power interpolated linearly in the balance table, Romain's decisions of 2026-12-09); `build_case(params, geometry, n_cycles, alpha_1MHz, with_sample, dx)` returns kgrid, medium, source, sensor and the coordinates of the sensor groups.
2. One-off check (local, not a committed test: it needs Romain's private scripts): the builder with the `romain_2026_12` preset gives the same k-Wave inputs as his `lancer_cas.m` (medium maps, masks, source signal, Nt, dt), at dx = 0.3 mm, for the four geometries. Result recorded in §3.
3. k-Wave references: `matlab/ref_P6.m` reads the inputs exported by the builder (no retyped parameter), runs `kspaceFirstOrderAS` (`'off'` and `'single'`) and saves the reduced outputs in `tests/reference/P6_*.h5` (< 5 MB each: a subset of the sensors, every output kept).
4. Validation tests (V-P1, V-P2, V-P3).
5. Production step: V-P4 (dx = 0.1 mm, mlx vs k-Wave single; k-Wave C++ timing alongside).
6. Convergence dx = 0.1 / 0.05 mm (C-P1).
7. DCT/DST prototype and benchmark (D1); if go: implementation (D2, D3), validation suite rerun.
8. Low-rank source correction (L1, L2).
9. `/ship` (review), bilan.

### Tests

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| S1 | Water properties: Bilaniuk & Wong (c) and Kell (ρ) at 18.5 °C and 22.25 °C | unit | polynomials of the cited papers, values of Romain's script at 18.5 °C (1477.7 m/s, 998.5 kg/m³) | abs. diff. | 1e-9 relative | numpy |
| S2 | Operating point: power at 165 mVpp by linear interpolation of the balance table = 3.5797 W; u0 = √(2W/(ρcA)) | unit | balance table of `parametres_simu.m` (linear interpolation), formula of `parametres_simu.m` | abs. diff. | 1e-9 relative | numpy |
| S3 | Grid: sizes with the FFT rule of `taille_fft.m` (largest prime factor of N + PML ≤ 7); face, surface and back face at the expected indices; four geometries: Sylgard cells inside the analytical profile | unit | analytical (profiles of `geometrie_plot.m`) | exact | exact | numpy |
| S4 | Builder vs Romain's `lancer_cas.m` inputs (task 2) | check (local) | his MATLAB construction | max abs. diff. | 0 (maps, masks), 1e-12 (signal) | – |
| V-P1 | Water only (reference case REF20), dx = 0.3 mm, full duration | validation | k-Wave `kspaceFirstOrderAS` double / single | e_inf per output | 1e-6 / 1e-3 | numpy, mlx |
| V-P2 | Flat sample (`P20_a2_plan`), dx = 0.3 mm | validation | idem | idem | 1e-6 / 1e-3 | numpy, mlx |
| V-P3 | Textured sample with oblique staircase interfaces (`P20_a2_sortie_cone`), dx = 0.3 mm | validation | idem | idem | 1e-6 / 1e-3 | numpy, mlx |
| V-P4 | Flat sample at the production step dx = 0.1 mm | validation | k-Wave single only (double: ~30 min of MATLAB, numpy ~75 min) | e_inf per output | 1e-3 | mlx |
| C-P1 | Convergence dx = 0.1 vs 0.05 mm, `P20_a2_plan` | report | the dx = 0.05 mm run | on-axis p_max, echo energy of the front face (plane 1 mm in front of the sample) | none (reported; criterion to be set by Romain) | mlx |
| D1 | DCT/DST prototype: time per step at the target size vs the WSWA-FFT path | benchmark | interleaved A/B | speed-up | go if ≥ 1.3 | mlx |
| D2 | Real-to-real transforms built on the FFT (DCT-II/III/IV, DST-IV) vs `scipy.fft` | unit | scipy.fft.dct / dst | max abs. diff. / max | 1e-12 / 1e-5 | numpy, mlx |
| D3 | Radial operators and solver with the DCT/DST path vs the WSWA-FFT path (same features as B2/B3) | unit | WSWA-FFT path | e_inf per output, 120 steps | 1e-12 / 1e-4 (Phase 5 values, set by Romain) | numpy, mlx |
| L1 | Low-rank k-space source correction vs the per-step FFT path, signal matrix of rank K (exact in exact arithmetic) | unit | FFT path | e_inf per output, 120 steps | 1e-12 / 1e-4 | numpy, mlx |
| L2 | Cost of a per-point source at the target size, FFT path vs low-rank path | benchmark | interleaved A/B | ms/step | none | mlx |

All validation tests (C1–C5s, AS1, AS3, F1t, A2) are rerun after D and L.

### Physical assumptions and k-Wave conventions relied upon
- Romain's model (`parametres_simu.m`, `lancer_cas.m`): Sylgard as an absorbing fluid; air as a free surface (Dirichlet p = 0 on the air cells, which keep the water properties); Stokes absorption (y = 2) calibrated at 1 MHz; sharp interfaces aligned with the grid; piston as an `ux` additive source on the cells r ≤ R_tx (effective radius (N + ½) Δr, `docs/formulation.md` §5, AS2: kept as in his scripts for the equivalence, flagged in the bilan); Tukey 0.2 burst; CFL 0.3 on c_water; PML 20 outside.
- `production` preset (Romain, 2026-12-09): water at 22.25 °C (temperature recorded during the balance measurements; to be confirmed for the hydrophone maps in 6b); 165 mVpp; power 3.580 W (linear interpolation of the balance table; value to be confirmed in 6b). The absolute amplitude does not enter any test of 6a (linear problem).
- DCT/DST: the WSWA extension of length 4 Ny (whole-sample even at r = 0, odd at r = Ny Δr) has non-zero Fourier coefficients only at the Ny odd radial wavenumbers; the same operator written with real-to-real transforms of length Ny is exact in exact arithmetic (Martucci, IEEE Trans. Signal Process. 42(5), 1994, symmetric convolution and the DTT family). The k-space operator κ(|k|) is applied with the same |k|.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-09 | S1–S3 tests/test_sylgard_case.py (water properties, operating point, FFT-friendly sizes, case layout ×4 geometries, reference case) | ModuleNotFoundError: examples.sylgard_absorber (new module); one expected value of my own test wrong (100 + 20 = 120 is already FFT-friendly), replaced by (101, 20) → 105 before the first green | 11 passed; production case dx 0.1 mm: 1985 × 250, Nt 17 115; P(165 mVpp) = 3.5797 W, u0 = 0.0867 m/s | see next commit |
| 2026-12-09 | S4 builder vs Romain's `lancer_cas.m` inputs (local check, dx 0.3 mm, `romain_2026_12` preset, 4 geometries + REF20) | – | material map, c, ρ, α, u_mask, p_mask, sensor mask, dt, Nt, z: difference 0; ux 1.9e-16 (relative) | – |
| 2026-12-09 | D1 DCT/DST prototype (scratch: transforms by FFTs of length 2 Ny, radial operators, solver substitution) | – | equivalence: transforms 2–4e-16 vs scipy, operators 4–6e-16, whole solver 1.6e-14 (numpy, 120 steps); GPU, grad_p + div_u at 2025 × 270: not compiled 12.2–13.0 vs 10.9–13.5 ms, compiled 6.4 vs 9.2–9.5 ms; full step as_target (slope, 2 interleaved runs): 11.4 / 15.0 → 7.7 / 6.9 ms/step, speed-up 1.5–2.2 ≥ 1.3: **go** | – |
| 2026-12-09 | D2 test_real_to_real_transform_matches_scipy, D3 test_operators_match_the_mirrored_fft_path, test_solver_matches_the_mirrored_fft_path (tests/test_radial_dtt.py) | AttributeError: no RADIAL_DTT / RealToRealTransforms | 38 passed; worst: D2/D3 operators mlx 3.3e-7 (< 1e-5), solver numpy 1.6e-14, mlx 9.1e-6; fast suite 392 passed; validation 74 passed, AS1/AS3 numpy ≤ 1.29e-10, mlx ≤ 6.7e-5 (Phase 4: 1.3e-10, 6.8e-5) | see next commit |
| 2026-12-09 | L1 tests/test_low_rank_source.py (factors, full-rank fallback, solver AS and 2D, rank 2 and rank 3 per-point signals) | ImportError: no low_rank_factors | 11 passed; numpy ≤ 1.2e-14, mlx ≤ 7.4e-6 (tol. 1e-12 / 1e-4); fast suite 403 passed | see next commit |
| 2026-12-09 | V-P1–V-P3 tests/test_validation_P6.py (REF20, P20_a2_plan, P20_a2_sortie_cone; dx 0.3 mm, production preset) | references generated first (matlab/ref_P6.m); first run: mlx failed on the final fields only (REF20 p_final 3.7e-2, plan 1.2–1.4e-3), float32 floor (see §3) | after regeneration (§3): 18 passed; worst numpy 7.0e-13, mlx 5.5e-4 (REF20 uy_non_staggered); final fields at 130 us 0.2–0.93 of the field maximum | see next commit |
| 2026-12-09 | V-P4 test_production_step_matches_kwave_single (dx 0.1 mm, 1985 × 250, Nt 17 115, mlx vs k-Wave single) | reference generated first (k-Wave single 1304 s, C++ 198 s) | **fails on one output**: uy_non_staggered 1.06e-3 > 1e-3 (p 1.2e-4, ux_non_staggered 1.1e-4, p_max_all 4.0e-5); worst points on the axis (r = 0), where u_r is zero and the recorded value comes from k-Wave's periodic half-cell shift along r; k-Wave C++ vs k-Wave single on the same output: 1.13e-3. **Stop** (CLAUDE.md): test and reference not committed, question for Romain | – |
| 2026-12-13 | V-P4 after Romain's decision (option a, §3): two k-Wave single references (774 s and 885 s) | red: references missing | 2 passed; mlx p 1.2e-4, p_max_all 4.0e-5, ux_non_staggered (r > 0) 4.7e-5, uy_non_staggered (r > 0) 9.6e-5 | see next commit |
| 2026-12-09 | C-P1 examples/sylgard_absorber/convergence.py --dx 0.1e-3 0.05e-3 (plan, production, mlx) | – | front-face echo: peak +0.28 %, energy +0.49 % (0.02 dB); on-axis p_max (relative to the water maximum): 6.9 % at z = 0.1 mm (cell next to the source plane), 1.1–1.3 % for 10 < z < 80 mm, 3.5 % at 154.6 mm (in front of the sample), 5.3 % at 174.3 mm (near the back face); run time 284–334 s (0.1 mm, 2 runs) and 1672–1835 s (0.05 mm, 3992 × 484, Nt 34 230) | – |
| 2026-12-09 | L2 per-point ux source (rank 2) at the target size, FFT path vs low-rank path, slope 100–300 steps, 2 interleaved runs | – | FFT path 10.7 / 8.1 ms/step, low-rank 5.5 / 6.3 ms/step | – |
| 2026-12-09 | B6 rerun (benchmarks/run.py, slope, 2 runs) | – | as_target 6.79 / 7.23 ms/step (26 000 steps: 2.9–3.1 min, peak 452 MiB), as_water 0.72 / 1.45, cart2d 5.09 / 6.71 | – |
| 2026-12-18 | /ship finding 2: test_rank_check_never_factors_the_whole_signal_matrix (tests/test_low_rank_source.py; rank 1, 8, 9, 200) | SVD of the whole 200 × 2000 matrix | largest SVD 13 × 2000 (≤ 16); rank ≤ 8 exact (1e-12), rank > 8 → None; L1 numpy 1.4e-14, mlx 7.4e-6; 2000 × 26 000: 0.07 s (full rank) / 0.14 s (rank 2) vs 5.0 s full SVD; fast suite 407 passed, validation 94 passed | a0290fa |

## 3. Decisions taken during the phase
- **D1 go** (2026-12-09): the DCT/DST prototype gives a full-step speed-up of 1.5–2.2 at the target size (criterion ≥ 1.3); implemented as `radial.RADIAL_DTT` (default), mirrored-FFT path kept behind the switch.
- **Production-case references regenerated before their first commit** (CLAUDE.md exception of 2026-12-09). At the full duration (346 µs) the burst has left the domain: the final fields are residues, 9.3e-5 (REF20) and 2.1e-3 (plan) of the field maximum, and k-Wave single itself differs from k-Wave double by 3.8e-2 (REF20 p_final) and 1.2e-3 (plan p_final): below the float32 floor. kspace-mlx was not the cause (mirrored-FFT path: 5.4e-2 and 1.5e-3). The references now record p, u_non_staggered and p_max_all over the full duration, and three more references (`P6_<case>_t130.h5`) stop at t = 130 µs (burst crossing the sample, final fields 0.2–0.93 of the maximum) and record p_final and u_final. Tolerances, metrics and the existing tests are unchanged; two test functions were added for the 130 µs references.
- **V-P4, decision of Romain (2026-12-13, option a).** `u_non_staggered` is recorded at the off-axis reference points only: u_r = 0 on the axis, and the value k-Wave records there comes from its periodic half-cell shift along r (two float32 k-Wave codes differ by 1.13e-3 on it). The uncommitted reference was replaced by two k-Wave single runs: `P6_P20_a2_plan_dx01.h5` (p, p_max_all, all reference points) and `P6_P20_a2_plan_dx01_offaxis.h5` (u_non_staggered, r > 0; `export.py --off-axis`). The V-P4 test, never committed, was parametrised over the two files; tolerance unchanged (1e-3).
- **Production grid (Romain, 2026-12-13):** dx = 0.05 mm for 6b (C-P1: on-axis p_max differs by 3.5–5.3 % between 0.1 and 0.05 mm near the sample faces).
- **Piston radius (open question 3/ of the first bilan):** no change needed. The mask r_j ≤ a (+1e-9) keeps the indices j ≤ N_a = floor(a/Δr), and floor(a/Δr) = round(a/Δr − ½) for every Δr: it is already the AS2 choice (formulation §5, a_eff = (N_a + ½) Δr closest to a). a_eff = 14.25 / 14.25 / 14.275 mm at Δr = 0.3 / 0.1 / 0.05 mm, for a = 14.2875 mm (|a_eff − a| ≤ Δr/2 is the best a grid allows).
- Reference files < 5 MB: `kmx_h5write` compresses arrays above 1e4 elements (was 1e5); no effect on the data or on the existing references.

## 4. Phase report (bilan)

### Built
- `examples/sylgard_absorber/`: case builder of the production case (`case.py`: `Params` with presets `romain_2026_12` and `production`, `build_case`, four geometries, reference case, `truncate`, `export_inputs`), export command (`export.py`), grid convergence script (`convergence.py`).
- `matlab/ref_P6.m`: k-Wave references of production cases from the exported inputs (optional k-Wave C++ run); `kmx_run_case` option `casts`.
- `kspace_mlx/radial.py`: radial operators by DCT-II/III/IV and DST-IV of length Ny (`RealToRealTransforms`, switch `RADIAL_DTT`, default on); `docs/formulation.md` §5.
- `kspace_mlx/solver2d.py`: low-rank k-space correction of per-point additive sources (`low_rank_factors`, switch `LOW_RANK_SOURCE_CORRECTION`, `LOW_RANK_MAX = 8`).

### Test results

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| S1–S3 builder (11 tests) | unit | numpy | exact / 1e-9 | pass | – | pass |
| S4 builder vs Romain's MATLAB inputs (4 geometries + REF20) | check (local) | – | max diff. | 0 (maps, masks, dt, Nt), 1.9e-16 (signal) | 0 / 1e-12 | pass |
| D2 transforms vs scipy.fft | unit | numpy, mlx | max diff. / max | mlx ≤ 3.3e-7 | 1e-12 / 1e-5 | pass |
| D3 operators and solver vs mirrored FFT (120 steps) | unit | numpy, mlx | e_inf | 1.6e-14 / 9.1e-6 | 1e-12 / 1e-4 | pass |
| L1 low-rank source vs FFT path (120 steps) | unit | numpy, mlx | e_inf | 1.4e-14 / 7.4e-6 | 1e-12 / 1e-4 | pass |
| Rank check cost (/ship finding 2; rank 1, 8, 9, 200) | unit | numpy | largest SVD; factors | 13 rows; exact / None | ≤ 16 rows; 1e-12 | pass |
| V-P1–V-P3 production case, dx 0.3 mm (REF20, plan, cone; full duration + 130 µs) | validation | numpy, mlx | e_inf | 7.0e-13 / 5.5e-4 | 1e-6 / 1e-3 | pass |
| V-P4 production step dx 0.1 mm (u_non_staggered off the axis, §3) | validation | mlx | e_inf | ≤ 1.2e-4 (first run, on-axis uy_non_staggered: 1.06e-3) | 1e-3 | pass |
| C-P1 convergence 0.1 vs 0.05 mm | report | mlx | see TDD log | echo energy +0.49 %; on-axis p_max 1.1–5.3 % (6.9 % next to the source) | none | reported |
| Earlier validation (C1–C5s, AS1, AS3, F1t, A2) with the DCT/DST path | validation | numpy, mlx | e_inf | AS1/AS3 1.29e-10 / 6.7e-5 | 1e-6 / 1e-3 | 74 passed |
| Fast suite | unit | numpy, mlx | – | – | – | 407 passed |
| Validation suite (all cases, after the /ship fix) | validation | numpy, mlx | e_inf | – | 1e-6 / 1e-3 | 94 passed |

### Benchmarks (MacBook Pro M5; ms per step, slope between two step counts)

| Case | kspace-mlx Phase 5 | kspace-mlx Phase 6a | k-Wave C++ OMP | k-Wave MATLAB single |
|---|---|---|---|---|
| as_target 2000 × 250 + PML | 10.8–15.1 | **6.8–7.2** (26 000 steps: 2.9–3.1 min) | 10.0–13.7 | 89 |
| as_target, per-point source (rank 2) | 8.1–10.7 (FFT path, this phase) | 5.5–6.3 | – | – |
| Production case dx 0.1 mm (1985 × 250, Nt 17 115, all sensors) | – | 284–334 s for 2 runs (with and without sample) | 198 s (1 run) | 1304 s (1 run) |
| Production case dx 0.05 mm (3992 × 484, Nt 34 230) | – | 1672–1835 s for 2 runs | – | – |

### `/ship` review: findings and how they were handled
Run on 2026-12-18 (`code-review`, high effort, `origin/main...HEAD`). Two findings:
1. **Unpublished balance data in the branch** (`examples/sylgard_absorber/case.py` table V → W, the powers in `tests/test_sylgard_case.py` and in this file, u0 in `tests/reference/P6_*.h5`). Romain chose to publish them (2026-12-18, option a). Romain wrote the agreement into CLAUDE.md "Git and publication" himself (the auto-mode classifier refused the edit by Claude); committed with this file.
2. **Full SVD of the n_points × Nt signal matrix** before every per-point additive source (cost n² Nt, memory n Nt). Fixed: randomised range finder, only an l × Nt matrix (l = k_max + 5) is factorised; commit a0290fa (TDD log).

Conflict with CLAUDE.md: the `/ship` text advises pushing the branch and running `/steward`. Not done: nothing is pushed before Romain approves the bilan (CLAUDE.md, "Git and publication").

### Deviations from the plan
- V-P1–V-P3 references regenerated before their first commit (final fields below the float32 floor at the full duration; §3); two test functions added for the 130 µs references.
- V-P4: stopped on the first run; references split after Romain's decision (§3, option a), test committed on 2026-12-13.
- `kmx_h5write` compresses arrays above 1e4 elements (was 1e5), to keep the references below 5 MB.

### Questions settled since the first bilan (Romain, 2026-12-13; details in §3)
- V-P4: option (a). `u_non_staggered` is recorded off the axis only; two k-Wave single references; test passes (≤ 1.2e-4, tolerance unchanged).
- Convergence: production runs of 6b use dx = 0.05 mm. No convergence criterion was set; C-P1 stays a report.
- Piston radius: no change. The mask r ≤ a already keeps N_a = floor(a/Δr) = round(a/Δr − ½), the AS2 choice (formulation §5).

### Open questions for Romain
1/ Experimental data needed for 6b (request sent to the experimenters on 2026-12-09): individual hydrophone calibration at 1 MHz and the V → Pa conversion of the bench workbook; origin of z and alignment of the scans; meaning of "CP"; acquisition chain; open points of the balance; absorber geometry to simulate.

### Proposed next phase
- 6b (when the experimental answers are in): conversion of the maps to pressure, placement of the measured planes, source fitted on the measured fields (per-point, low-rank path), production runs at dx = 0.05 mm, comparison with the maps and the balance, uncertainty budget.

### Skills used
- `matlab -batch` (background shell) for the k-Wave references and timings; MATLAB scratch script for S4; `/ship` (typed by Romain, 2026-12-18), which ran the `code-review` skill (high effort) on the branch.

