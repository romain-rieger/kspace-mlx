# Phase 3 — Heterogeneous media and Stokes absorption (2D)

Status: phase complete, `/ship` review processed (findings 2–6 fixed, 1 closed by the revised publication rule); awaiting Romain's approval of the bilan
Branch: `phase-3-heterogeneous-stokes`

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- `matlab -batch` in a background shell: reference runs (`matlab/ref_*.m`) and short checks of k-Wave conventions.
- End of phase: `/ship` (review only), typed by Romain.

### Scope
- In scope: heterogeneous `medium.sound_speed`, `medium.density`, `medium.alpha_coeff` (2D arrays or scalars); density on the staggered grids; Stokes absorption (`medium.alpha_mode = 'stokes'`); sharp interfaces; free surface as a Dirichlet pressure source with p = 0; sources in heterogeneous media; medium extension under an external PML. Validation cases C4, C4b, C4c, C5s.
- Out of scope: power-law absorption (`alpha_mode` other than `'stokes'`: `NotImplementedError`, Phase 7), nonlinearity (`BonA`, Phase 7), axisymmetric solver (Phase 4), smoothing of c and ρ (k-Wave's default `Smooth` only smooths p0).

### Tasks (in order)
1. Commit this plan.
2. `kspace_mlx/medium.py` — TDD: input checks (scalar or `(Nx, Ny)` array, positive values), `sound_speed_ref` for heterogeneous media (`max` default), density on the staggered grids, extension under an external PML, `db2neper` conversion, Stokes τ. Tests M1–M5.
3. Solver: heterogeneous c0 and ρ0 (equation of state, mass and momentum equations, p0 initial condition, PML with c_ref), sources scaled with c0 at the source points. Tests H1–H3.
4. Stokes absorption in the equation of state. Test H4, then validation C5s.
5. Validation C4 (two-layer medium) and its variants; C4b (density contrast); C4c (free surface).
6. Example `examples/two_layer_2d.py`; `docs/formulation.md` §1, §4, §6.1 updated; review of the validation tolerances (CLAUDE.md: end of Phase 3); phase report; stop for `/ship`.

### Tests

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| M1 | medium input checks: scalar or `(Nx, Ny)` array; non-positive c or ρ, wrong shape, `alpha_coeff` < 0, `alpha_mode` other than `'stokes'` with `alpha_coeff` → error; `alpha_power` ≠ 2 with Stokes → warning (as k-Wave) | unit | — | — | — | numpy |
| M2 | ρ0 on the staggered grids = linear interpolation at x + Δx/2 (resp. y + Δy/2); last row (resp. column) keeps the original value | unit | analytical (linear field) and k-Wave's `interpn(…, '*linear')` stored in `tests/reference/medium.h5` | e_rel | 1e-15 | numpy |
| M3 | medium extension under an external PML: edge values replicated (`expandMatrix`) | unit | k-Wave `expandMatrix`, `medium.h5` | exact | 0 | numpy |
| M4 | `db2neper(α, 2)`: dB/(MHz² cm) → Np/((rad/s)² m) | unit | k-Wave `db2neper`, `medium.h5` | e_rel | 1e-15 | numpy |
| M5 | `sound_speed_ref` default = max(c0) for a heterogeneous medium; `'min'`, `'mean'`, number | unit | analytical | exact | 0 | numpy |
| H1 | heterogeneous solver with uniform arrays = homogeneous solver | unit | Phase 1–2 solver | e_rel | 1e-14 / 1e-6 | numpy, mlx |
| H2 | sources in a heterogeneous medium scaled with c0 at each source point; a single signal row uses c0 at the first point of the mask (k-Wave 1.4.1, `kspaceFirstOrder_scaleSourceTerms.m`) | unit | analytical scaling | e_rel | 1e-15 | numpy |
| H3 | p0 in a heterogeneous medium: ρ_ξ = p0 / (2 c0²), u(−Δt/2) with ρ0 on the staggered grids | validation | k-Wave (C4a) | e_inf | 1e-6 / 1e-3 | numpy, mlx |
| H4 | Stokes plane wave: amplitude decay and phase speed vs the dispersion relation of the discrete scheme (changed from the continuous model, see Decisions) | analytical | dispersion relation | relative error on α(f0) and c(f0) | 1e-2 on α, 1e-4 on c (to be confirmed by Romain) | numpy, mlx |
| V4 | C4: two-layer medium (water / PDMS-like: c 1500 / 1030 m/s, ρ 1000 / 1050 kg/m³); C4a p0, normal incidence; C4b line source, oblique incidence; C4c absorbing second layer (heterogeneous `alpha_coeff`, Stokes); C4d PML outside, source line crossing the interface (one signal) | validation | k-Wave double / single | e_inf, e_2 | 1e-6 / 1e-3 | numpy, mlx |
| A4 | C4a: pressure reflection and transmission coefficients at normal incidence vs R = (Z2 − Z1)/(Z2 + Z1), T = 2 Z2/(Z1 + Z2), from the peak amplitudes of the separated pulses | analytical | plane-wave theory | \|R − R_th\|, \|T − T_th\| | 1e-2 (to be confirmed by Romain) | numpy |
| V4b | C4b-ρ: density ratio 2, 10, 100 (same c), long run (Nt ≈ 5000): stability (max\|p\| does not grow) and match with k-Wave | validation | k-Wave double / single | e_inf; max\|p\|(t) | 1e-6 / 1e-3; no growth | numpy, mlx |
| V4c | C4c-free: free surface (`p_mask` = air half-space, `p` = 0, `p_mode = 'dirichlet'`): normal and 30° incidence; R = −1; effective position of the reflecting plane from the arrival time | validation + analytical | k-Wave; R = −1 | e_inf; \|R + 1\|; plane offset | 1e-6 / 1e-3; 1e-2 (to be confirmed); report | numpy, mlx |
| V5s | C5s: Stokes plane wave in a homogeneous medium vs k-Wave (`alpha_mode = 'stokes'`) | validation | k-Wave double / single | e_inf | 1e-6 / 1e-3 | numpy, mlx |

### Physical assumptions and k-Wave conventions relied upon
Read in k-Wave 1.4.1 (`kspaceFirstOrder2D.m`, `private/kspaceFirstOrder_inputChecking.m`, `private/kspaceFirstOrder_createAbsorptionVariables.m`, `private/kspaceFirstOrder_scaleSourceTerms.m`, `private/kspaceFirstOrder_expandGridMatrices.m`, `expandMatrix.m`, `db2neper.m`), not transcribed:
- Momentum: u_ξ ← pml·(pml·u_ξ − Δt/ρ0^(ξ) ∂p/∂ξ), with ρ0^(x) = ρ0 linearly interpolated at x + Δx/2 (last row: original value), ρ0^(y) likewise. Mass: ρ_ξ ← pml·(pml·ρ_ξ − Δt ρ0 ∂u_ξ/∂ξ) with ρ0 on the regular grid. No explicit u·∇ρ0 term (linear case).
- Equation of state: lossless p = c0² (ρ_x + ρ_y); Stokes p = c0² (ρ_x + ρ_y + τ ρ0 (∂u_x/∂x + ∂u_y/∂y)), τ = −2 α0 c0, α0 = `db2neper(alpha_coeff, 2)` = 100 α (10⁻⁶/2π)² / (20 log10 e). c0, ρ0, α0 may all be maps.
- `alpha_mode = 'stokes'` selects Stokes absorption; `alpha_power` ≠ 2 is then ignored with a warning; `alpha_filter` is not allowed.
- κ and the PML use c_ref = max(c0) by default; `dt` is the user's (`makeTime` uses max(c0)).
- p0: ρ_ξ = p0 / (2 c0²) pointwise; u(−Δt/2) = +Δt/(2 ρ0^(ξ)) ∂p0/∂ξ.
- Sources in a heterogeneous medium: each signal row is scaled with c0 at the corresponding source point; with a single row, the scale uses c0 at the first point of the mask (loop over the rows of `source.p`, `source.ux`, …). To be settled by H2 and C4d.
- External PML: c0, ρ0, α0 maps are extended by replicating their edge values (`expandMatrix` with two arguments), before the staggered interpolation; p0 and masks are padded with zeros.
- Free surface: a Dirichlet pressure source with p = 0 overwrites ρ_x, ρ_y at the masked points every step; nothing constrains u there (formulation §4).

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-08 | M1-M5 test_medium.py (8 tests) | ModuleNotFoundError kspace_mlx.medium | rho0_sgx/sgy, expandMatrix, db2neper vs k-Wave within 1e-15 (exact for expansion) | ec28a2a |
| 2026-12-08 | H1 test_uniform_maps_equal_homogeneous, H2 test_source_scaling_uses_c0_at_the_source_points | NotImplementedError (heterogeneous); broadcast error in source scaling | H1 rel. diff < 1e-13 / 1e-6; H2 exact (1e-15) | 3ed6688 |
| 2026-12-08 | H4 test_stokes_plane_wave_matches_dispersion_relation, test_continuous_model_deviation | alpha ≈ 0 (absorption not applied); then c off by 2.3e-4 vs the continuous model → stop, option 1 | vs discrete relation: alpha rel. err ≤ 2e-5, c ≤ 1e-6 (numpy, mlx) | 9f8845c |
| 2026-12-08 | V4 + V5s + H3 test_matches_kwave (C4_normal/oblique/absorbing/pmlout, C5s) | red step = generation of the references (first run with 'Smooth', true also smoothed c and rho: fixed to [true false false] before any comparison) | numpy e_inf ≤ 2.1e-13; mlx ≤ 9.2e-5 | bf284f0 |
| 2026-12-09 | A4 test_reflection_transmission_at_normal_incidence, test_reflection_bias_decreases_as_k_dx_squared | no red: analytical check of existing code (first peak picking gave the wrong sign of T: sign now from the correlation with the incident pulse) | R −0.1718 vs −0.1621 (bias 9.7e-3 < 1e-2), T 0.8414 vs 0.8379; bias ratio 1 / 0.5 MHz = 4.07 | 27d7dfb |
| 2026-12-09 | V4b, V4c test_matches_kwave (C4b_rho2/10/100, C4c_normal/oblique) | red step = references; mlx p_final of C4b at the float32 floor → stop, option 1 (p_final removed) | numpy e_inf ≤ 2.2e-14 (2.2e-10 was the p_final value before its removal); mlx ≤ 1.4e-5; stability ratio ≤ 3.1e-5 | c62867b |
| 2026-12-09 | test_p0_and_time_varying_pressure_source_are_exclusive | DID NOT RAISE; then the Phase 2 test using p0 + p failed → stop, option 1 | 293 fast + 62 validation pass | eaa3510 |
| 2026-12-09 | V4c test_free_surface_reflects_with_minus_one (0, 30 deg) | no red: analytical check of existing code | \|R+1\| 8.1e-4 / 3.4e-4; plane at x_air − 0.15 / − 0.17 Δx | 8f9691b |
| 2026-12-09 | example two_layer_2d.py; formulation §1, §4, §6.1; solver docstring | — | insertion loss 3.23 dB (theory 3.23 dB); 293 fast + 64 validation pass | 9c31f04 |
| 2026-12-09 | /ship: test_unsupported_medium_fields_raise, test_sound_speed_ref_from_a_size_one_array, test_dirichlet_pressure_on_absorbing_cells_warns; solver docstring | DID NOT RAISE ×2; TypeError on (1, 1) array; DID NOT WARN | 297 fast pass | 62de8cd |
| 2026-12-09 | /ship: C4b stability criterion strengthened (max\|p\| per 1000-step window non-increasing) | — (stronger check of passing code) | rho 100: 5.3e4, 17.8, 4.4, 2.0, 1.1 Pa | 0507cdd |

## 3. Decisions taken during the phase
- **H4 reference: dispersion relation of the discrete scheme (Romain, 2026-12-08, option 1).** Against the continuous Stokes model, the measured phase speed differed by 2.3e-4 (tolerance 1e-4): the error is α(ω) c0 Δt / 2 exactly (1.15e-4 at CFL 0.1, 6.8e-8 without absorption), from the half-step lag of ∇·u in the equation of state; k-Wave uses the same update. H4 now compares with 4 sin²(ωΔt/2) = (c0 k κ Δt)² [1 − τ (1 − e^{iωΔt})/Δt], tolerances unchanged. The deviation from the continuous model is documented (formulation §6.1) and bounded by `test_continuous_model_deviation`. Target case estimate: α = 4 dB/cm at 1 MHz, c = 1050 m/s, Δt ≈ 2e-8 s → 4.8e-4 on c, about 0.04 rad over 15 mm.

- **Finding A4 (sharp interface):** the scheme's reflection coefficient at a sharp water / PDMS-like interface is biased by O((k Δx)²): R = −0.1718 vs −0.1621 at 1 MHz (Δx = 0.1 mm, 15 points per wavelength in water), bias 2.4e-3 at 0.5 MHz (ratio 4.07); T within 4e-3. k-Wave has the same bias (C4 matches it to 1e-13). The A4 tolerance (1e-2) is met with a margin of 3e-4 only. Consequence for the target case: the reflected energy at the water / PDMS faces is overestimated by about 12 % (R² 0.0295 vs 0.0263) at Δx = 0.1 mm; reported to Romain in the bilan.
- **C4b without p_final (Romain, 2026-12-09, option 1):** after 5000 steps p_final is 5e-6–8e-6 of p0 (absorbed by the PML); e_inf normalised by max|p_final| then measures float32 rounding (k-Wave single vs double: 9.3e-3–5.8e-2). C4b records p at the sensors only; stability is checked on p over 5000 steps.
- **p0 and source.p exclusive, as in k-Wave** (found while writing `ref_C4c.m`: k-Wave raises "source.p0 and source.p can't be defined in the same simulation"). kspace-mlx now raises the same error. The inputs of `test_no_host_to_device_copy_inside_the_time_loop` (Phase 2) used both; with Romain's agreement (2026-12-09, option 1) they were split into two runs (p0 + ux, p + ux), purpose unchanged.
- **C4c analytical check by the image method** (instead of a periodic plane wave, which gave inconsistent arrival times at 30° because of the wrap of the steered burst): reflected field p_fs − p_ff at P vs −p_ff at the mirror point P'. Velocity source + Dirichlet air, as in the target case. Effective reflecting plane at 0.15–0.17 Δx before the first air cell.
- **Tolerances confirmed by Romain (2026-12-09):** A4 1e-2, H4 1e-2 on α and 1e-4 on c, C4c 1e-2 on |R + 1|; validation tolerances 1e-6 (numpy vs double) / 1e-3 (mlx vs single) kept after the Phase 3 review.
- **Publication rule revised (Romain, 2026-12-09):** simulation parameters, geometry and material properties, including those of the real case, may be published; forbidden: personal data, credentials, personal paths; unpublished raw measurements only after publication or Romain's agreement (CLAUDE.md, Git and publication). The target-case parameters moved from `CLAUDE.local.md` to CLAUDE.md. /ship finding 1 (target-case figures in `docs/formulation.md` §6.1 and in this file) is therefore closed without change.
- Reference files are named after the physical case (`C4_normal`, `C4_oblique`, `C4_absorbing`, `C4_pmlout`, `C4b_rho*`, `C4c_*`, `C5s`) instead of the labels C4a–d of the plan.

## 4. Phase report (bilan)

### What was built
- `kspace_mlx/medium.py`: `Medium`, `prepare_medium` (input checks as k-Wave), `db2neper`, `sound_speed_ref`, `staggered_density`, `extend` (edge replication under an external PML), Stokes τ.
- `kspace_mlx/solver2d.py`: heterogeneous c0, ρ0 (staggered ρ0 in the momentum equation), `alpha_coeff` maps with `alpha_mode='stokes'`; sources scaled with c0 at each source point; `source.p0` and `source.p` exclusive (as k-Wave).
- MATLAB: `kmx_run_case.m` (saves inputs, runs DataCast 'off' and 'single'), `kmx_tone_burst.m`, `ref_medium.m`, `ref_C4.m`, `ref_C4b.m`, `ref_C4c.m`, `ref_C5s.m`; `kmx_h5write.m` compresses arrays > 1e5 elements.
- Example `examples/two_layer_2d.py`: water / PDMS-like layer with Stokes absorption (insertion loss 3.23 dB, plane-wave theory 3.23 dB; mlx 2.8 s, numpy 4.1 s for 4777 steps on 1024 × 16).
- `docs/formulation.md` §1 (heterogeneous media), §4 (Dirichlet free surface), §6.1 (discrete Stokes dispersion relation).

### Tests

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| M1–M5 (8 tests) | unit | numpy | e_rel vs k-Wave `interpn`, `expandMatrix`, `db2neper` | ≤ 1e-15 (expansion exact) | 1e-15 / 0 | pass |
| H1 uniform maps = homogeneous | unit | numpy / mlx | rel. diff | < 1e-13 / < 1e-6 | 1e-14 (plan) / 1e-6 | pass |
| H2 source scaling with local c0 | unit | numpy | e_rel | 1e-15 | 1e-15 | pass |
| H4 Stokes plane wave vs discrete dispersion relation | analytical | numpy, mlx | rel. error on α, c | 2e-5, 1e-6 | 1e-2, 1e-4 (to be confirmed) | pass |
| C4_normal (p0 near the interface, H3) | validation | numpy / mlx | e_inf | 2.1e-13 / 9.2e-5 | 1e-6 / 1e-3 | pass |
| C4_oblique (steered line, 30°) | validation | numpy / mlx | e_inf | 6.2e-15 / 3.2e-6 | 1e-6 / 1e-3 | pass |
| C4_absorbing (Stokes `alpha_coeff` map, ux source) | validation | numpy / mlx | e_inf | 3.4e-14 / 1.9e-5 | 1e-6 / 1e-3 | pass |
| C4_pmlout (external PML, one signal across the interface) | validation | numpy / mlx | e_inf | 8.9e-15 / 3.8e-6 | 1e-6 / 1e-3 | pass |
| A4 R, T at normal incidence | analytical | numpy | \|R − R_th\|, \|T − T_th\| | 9.7e-3, 3.5e-3 | 1e-2 (to be confirmed) | pass |
| A4 bias ∝ (kΔx)² | analytical | numpy | bias ratio 1 / 0.5 MHz | 4.07 | 3–5.5 | pass |
| C4b ρ ratio 2 / 10 / 100, 5000 steps | validation | numpy / mlx | e_inf (p) | ≤ 2.2e-14 / ≤ 1.4e-5 | 1e-6 / 1e-3 | pass |
| C4b stability | validation | numpy, mlx | max\|p\| last 1000 steps / before | ≤ 3.1e-5 | no growth | pass |
| C4c_normal, C4c_oblique (Dirichlet air) | validation | numpy / mlx | e_inf | ≤ 1.6e-14 / ≤ 9.2e-6 | 1e-6 / 1e-3 | pass |
| C4c image method, 0° and 30° | analytical | numpy | \|R + 1\| | 8.1e-4, 3.4e-4 | 1e-2 (to be confirmed) | pass |
| C4c reflecting plane | analytical | numpy | offset from the first air cell | −0.15 Δx, −0.17 Δx | within one cell (reported) | pass |
| C5s (homogeneous Stokes) | validation | numpy / mlx | e_inf | 1.6e-13 / 7.0e-5 | 1e-6 / 1e-3 | pass |
| `source.p0` + `source.p` rejected | unit | numpy | ValueError | raised | — | pass |

Totals: 293 fast tests, 64 validation tests, all passing. C1–C3 (Phases 1–2) unchanged.

### Review of the validation tolerances (CLAUDE.md, end of Phase 3)
Phase 3 maxima: numpy vs k-Wave double 2.1e-13 (C4_normal, p_final), mlx vs k-Wave single 9.2e-5 (C4_normal, p_final). The heterogeneous and absorbing cases do not degrade the match: the margins are 5000× (numpy) and 11× (mlx). Proposal: keep 1e-6 / 1e-3. Limit found (C4b): e_inf normalised by the maximum of the output itself is meaningless when that output has decayed to about 1e-5 of the field (float32 floor); such outputs are not recorded in validation cases (decision below).

### Deviations from the plan and decisions
See §3. In short: publication rule revised (/ship finding 1 closed); H4 against the discrete dispersion relation (Romain, option 1); C4b without p_final (Romain, option 1); `source.p0` and `source.p` exclusive, with the inputs of a Phase 2 test split in two runs (Romain, option 1); C4c analytical check by the image method; references named after the physical case; `Smooth` restricted to p0 in the references.

### Findings relevant to the target case
- Sharp water / PDMS interface: R is overestimated by O((kΔx)²), +6 % on R (+12 % on reflected energy) at 15 points per wavelength in water (10 in PDMS). k-Wave has the same bias. At Δx = 0.05 mm the bias would be about 4× smaller.
- Stokes absorption: phase-speed deviation α c0 Δt/2 from the continuous model, about 5e-4 in the target case (0.04 rad over 15 mm).
- Free surface (Dirichlet p = 0): R = −1 to within 8e-4; reflecting plane 0.15–0.17 Δx before the first air cell (0.015 mm at Δx = 0.1 mm).
- Density contrast: stable up to ρ2/ρ1 = 100 over 5000 steps at CFL 0.3.

### Open questions for Romain (answered 2026-12-09: 1 yes, 2 yes, 3 reminder at every phase until given)
1. Tolerances "to be confirmed": A4 1e-2 (bias 9.7e-3 at 15 PPW: the margin is small, the bias is physical and shared with k-Wave), H4 1e-2 on α and 1e-4 on c, C4c 1e-2 on \|R + 1\|.
2. Validation tolerances 1e-6 / 1e-3 kept after the Phase 3 review?
3. Hydrophone maps (z planes, radial extent, step): still needed before Phase 6.

### Proposed outline of Phase 4 (axisymmetric solver)
1. WSWA-FFT radial operators (mirrored grid), with unit tests on even / odd functions and the u_r/r term (formulation §5, Treeby et al. JASA 2020).
2. `solver_as.py` with all Phase 2–3 features (sources, sensors, heterogeneous media, Stokes, Dirichlet), PML outside.
3. AS1 vs `kspaceFirstOrderAS` (double / single); AS2 on-axis field of a baffled piston vs the exact Rayleigh solution; energy conservation; AS3 generic piston + PDMS cylinder (Ø 30 mm × 15 mm at 157 mm) + free surface.

