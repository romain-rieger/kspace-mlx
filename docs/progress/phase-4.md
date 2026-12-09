# Phase 4 — Axisymmetric solver

Status: executed; /ship review handled; bilan pending
Branch: `phase-4-axisymmetric`

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- `matlab -batch` in a background shell: reference runs (`matlab/ref_AS*.m`) and short checks of k-Wave conventions.
- End of phase: `/ship` (review only), typed by Romain.

### Scope
- In scope: `kspace_first_order_as`, equivalent to k-Wave 1.4.1 `kspaceFirstOrderAS` with `RadialSymmetry='WSWA-FFT'` (the default and the option used in the target case): x axial (first array axis), y = r ≥ 0 radial (second axis, r_j = j Δr, j = 0 … Ny − 1, the axis on the first column); every Phase 2–3 feature (p0; p and u sources in all modes, one or per-point signals; all sensor outputs; heterogeneous c0, ρ0, `alpha_coeff`; Stokes absorption; Dirichlet free surface); PML inside or outside (outside: x on both sides, r on the outer side only); both backends. Validation cases AS1 (variants), AS2, AS3; energy check.
- Out of scope: `RadialSymmetry` = `'WSWS-FFT'`, `'WSWA'`, `'WSWS'` (`NotImplementedError`; the DTT form `'WSWA'` is used in a unit test only, as an independent check of the FFT form); nonlinearity; performance work (Phase 5: the mirrored grid makes each FFT 4 times larger along r).

### Tasks (in order)
1. Commit this plan.
2. Refactor `solver2d.py` without changing its behaviour: the spectral gradient / divergence and the k-space source correction become a small operator object, so that the time loop is shared by the Cartesian and the axisymmetric solvers. The fast suite and C1–C5s must pass unchanged.
3. `kspace_mlx/radial.py` — WSWA-FFT operators: mirroring of the fields to the 4·Ny grid, radial gradient of p on the staggered grid, (1/r) ∂(r u_r)/∂r back on the regular grid, k-space operators on the expanded grid. Tests R1–R3.
4. `kspace_mlx/solver_as.py`: `kspace_first_order_as` (grid, one-sided radial PML, PML-outside expansion, p0 smoothing on the mirrored grid, Stokes as default absorption, sources, sensors). Tests S1–S3.
5. MATLAB: `kmx_run_case.m` gains an axisymmetric option; `ref_AS1.m` (variants), `ref_AS3.m`. Validation AS1, AS3 on both backends.
6. AS2 (baffled piston, on-axis field vs the exact solution) and E1 (energy).
7. Example `examples/piston_axisymmetric.py`; `docs/formulation.md` §5; phase report; stop for `/ship`.

### Tests

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| R1 | radial derivative of a WSWA-compatible band-limited field p = cos((2m+1)π r / (2R)) cos(k_x x), R = Ny Δr: ∂p/∂r on the staggered grid r + Δr/2 (κ = 1) | unit | analytical | e_rel (max) | 1e-12 / 1e-5 (CLAUDE.md, spectral unit tests; N ≤ 256 rule applied to the expanded grid) | numpy, mlx |
| R2 | WSWA-FFT gradient and divergence (with the u_r/r term, κ ≠ 1) = the same operators written with discrete trigonometric transforms (DCT/DST of `scipy.fft`, WSWA symmetry) | unit | independent DTT implementation | e_rel (max) | 1e-12 | numpy |
| R3 | mirroring: the expanded fields have the WSWA symmetries (p, u_x: even about r = 0, odd about r = R; u_r: odd about 0, even about R, staggered; u_r/r: even about 0, odd about R, staggered) | unit | definition | exact | 0 | numpy |
| S1 | input checks: `RadialSymmetry` other than `'WSWA-FFT'` → `NotImplementedError`; `alpha_coeff` without `alpha_mode` → Stokes (as k-Wave); `alpha_mode` `'no_absorption'`/`'no_dispersion'` → error; PML inside larger than the grid → error | unit | k-Wave 1.4.1 input checking | — | — | numpy |
| S2 | radial PML on the outer side only; PML outside expands x on both sides, r on the outer side only; `*_final`, `*_all` returned on the user grid | unit | k-Wave `getPML`, `expandGridMatrices` | exact | 0 | numpy |
| S3 | p0 smoothing on the mirrored 4·Ny grid, then trimmed | unit | k-Wave `smooth` on the mirrored p0, stored in `tests/reference/as_smooth.h5` | e_rel | 1e-14 | numpy |
| V-AS1 | AS1 vs `kspaceFirstOrderAS`: (a) smoothed p0 on and off the axis, PML inside; (b) ux additive disc (piston, one signal) with uy additive, PML outside; (c) p additive per-point signals (focused annulus), sensors on the axis; (d) two layers + Stokes `alpha_coeff` map + Dirichlet air, ux source, PML outside. Recorded: p, p_final, u_non_staggered, p_max_all, u_final, I_avg (by variant) | validation | k-Wave double / single | e_inf, e_2 | 1e-6 / 1e-3 | numpy, mlx |
| V-AS3 | AS3: generic target-like case: planar piston Ø 28.575 mm at 1 MHz in water (c = 1477.7 m/s), PDMS (Sylgard 184) cylinder Ø 30 × 15 mm (c = 1050 m/s, ρ = 1030 kg/m³, α = 2 dB/(MHz² cm)) at 157 mm, air (Dirichlet p = 0) behind the cylinder; Δx = 0.3 mm; sensors on the axis and off axis, p_max_all | validation | k-Wave double / single | e_inf | 1e-6 / 1e-3 | numpy, mlx |
| A-AS2 | AS2: on-axis CW amplitude of a pressure-source disc of radius a (monopole layer = baffled piston, Rayleigh) vs p(z) = 2 P0 \|sin(k (√(z² + a²) − z)/2)\|, a = 3 mm, f0 = 1 MHz, 15 points per wavelength; P0 = plane-wave amplitude of the source (Phase 2, A1); effective radius a_eff = (N_a + ½) Δr for a mask r_j ≤ N_a Δr | analytical | Rayleigh integral on the axis | max \|p − p_th\| / (2 P0) over z ∈ [0.5, 4] a²/λ | 2e-2 (to be confirmed by Romain) | numpy |
| E1 | energy: lossless homogeneous medium, smoothed p0 ring off the axis (r = 60 Δr; changed by Romain 2026-12-09, see §3), PML far away; disc on the axis measured without threshold; E = Σ 2π r [p²/(2ρc²) + ρ u^{n−½}·u^{n+½}/2] ΔxΔr (each field at its own grid points) constant until the wave reaches the PML | analytical | conservation | max \|E(n) − E(0)\| / E(0) | 1e-3 (to be confirmed by Romain) | numpy |

### Physical assumptions and k-Wave conventions relied upon
Read in k-Wave 1.4.1 (`kspaceFirstOrderAS.m`, `private/getPML.m`, `private/kspaceFirstOrder_expandGridMatrices.m`, `private/kspaceFirstOrder_inputChecking.m`, `private/kspaceFirstOrder_createStorageVariables.m`, `private/kspaceFirstOrder_scaleSourceTerms.m`), not transcribed:
- Equations (Treeby, Wise & Cox, JASA 148(4) 2020): ∂u_x/∂t = −(1/ρ0) ∂p/∂x, ∂u_r/∂t = −(1/ρ0) ∂p/∂r, ∂ρ_x/∂t = −ρ0 ∂u_x/∂x, ∂ρ_r/∂t = −ρ0 (∂u_r/∂r + u_r/r), p = c0²(ρ_x + ρ_r [+ τ ρ0 ∇·u]). The u_r/r term goes entirely into ρ_r.
- WSWA-FFT: the fields are mirrored to a grid of 4·Ny points along r (period 4R, R = Ny Δr) with the symmetries of R3; p and u_x are zero at r = R by antisymmetry (the outer PML makes this boundary irrelevant). u_r/r is evaluated at the staggered points r_{j+½} (never 0), mirrored with its own symmetry, transformed, added to i k_r F(u_r), and shifted back to the regular grid with κ applied to the sum. The x derivatives are also computed on the expanded grid (κ depends on |k| of the expanded grid).
- κ = sinc(c_ref |k| Δt/2) and the source correction cos(c_ref |k| Δt/2) with |k| of the expanded grid; additive sources are mirrored with the symmetry of the field they act on (p, u_x: as p; u_r: as u_r).
- Radial PML: outer side only (`getPML(…, axisymmetric = true)`); PML outside: grid enlarged by 2·pml_x along x and pml_y along r; medium maps extended by edge replication on the same sides; p0 and masks padded with zeros; `*_final` and `*_all` on the user grid (rows pml_x … , columns 0 … Ny − 1).
- p0 smoothing (`Smooth`): on the p0 mirrored to 4·Ny with the p symmetry, then trimmed, max restored.
- Absorption: any `alpha_coeff` selects Stokes (no `alpha_mode` needed); `alpha_power` ≠ 2 is ignored with a warning; `alpha_mode` `'no_absorption'`/`'no_dispersion'` and `alpha_filter` are errors.
- Source scaling: as in 2D (N = 2, Δx used for p and u_x, Δr for u_r), with c0 at the source points.
- Sensors: as in 2D; `u_non_staggered` uses the periodic half-cell shift on the Ny grid along r, not the WSWA symmetry (as k-Wave; settles the **[verify]** of formulation §4 by AS1).
- `PMLInside` check: 2·pml_x < Nx and pml_y < Ny. **Corrected after /ship (finding 3):** k-Wave rejects only 2·pml_x > Nx or pml_y > Ny (`kspaceFirstOrder_inputChecking.m`, l. 1379); the AS solver now does the same.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-09 | refactor (task 2): CartesianOperators + time_loop | — (behaviour unchanged) | 297 fast + 64 validation pass | 54fb32b |
| 2026-12-09 | R1-R3 test_radial.py (7 tests) | ModuleNotFoundError kspace_mlx.radial; then R2 failed on dp/dx (error in the modal reference of the test: evaluated at r + dr/2 instead of r; fixed before commit) | R1 exact to 1e-12 / 1e-5; R2 ≤ 6e-15; R3 exact | 95b1fd5 |
| 2026-12-09 | S1-S3 test_solver_as.py (6 tests) | ModuleNotFoundError kspace_mlx.solver_as | S3 vs k-Wave smooth on the mirrored p0 < 1e-14; 310 fast pass | 00b6d67 |
| 2026-12-09 | V-AS1 test_matches_kwave (AS1_p0/piston/focus/hetero) | red step = references; first run (14 µs) mlx p_final at the float32 floor → shorter runs (Phase 3 rule) | numpy e_inf ≤ 1.3e-10; mlx ≤ 6.8e-5 | 95a8a73 |
| 2026-12-09 | V-AS3 test_matches_kwave (AS3) | red step = reference (k-Wave 17 s double, 15 s single) | numpy e_inf ≤ 1.3e-13; mlx ≤ 6.5e-5; p_final / max field 0.36 | bff41b5 |
| 2026-12-09 | A-AS2 test_on_axis_field_of_a_baffled_piston | no red: analytical check of existing code | max error 2.0e-3 (tol. 2e-2); a_eff = (N_a + ½) Δr | 462ada8 |
| 2026-12-09 | E1 test_energy_is_conserved_for_a_ring_off_the_axis (+ on-axis disc reported) | first version (disc on the axis) 2.7e-3 > 1e-3 → stop, Romain chose option 1 | ring r = 60 Δr 2.1e-4 (tol. 1e-3); on-axis disc −1.7e-2 | 03336e4 |
| 2026-12-09 | example examples/piston_axisymmetric.py (mlx) | – | 3021 steps, 820 × 140 + PML, 28 s; P = 73.7 kPa vs ρ0c0u0 = 73.8 kPa; on-axis error 2.8e-3 | f1b2038 |
| 2026-12-09 | docs/formulation.md §5 (+ u_non_staggered note settled by AS1) | – | fast suite 313 pass; validation 74 pass (3 min 34 s) | 9f98760 |
| 2026-12-09 | /ship 1-3: test_medium_as_an_object_with_attributes, test_absorption_fields_follow_kwave, test_pml_inside_must_fit | TypeError vars(); DID NOT RAISE; ValueError at (24, 4) | 315 fast pass | cb5e3df |
| 2026-12-09 | /ship 4, 5, 7: ref_AS3.m header, example grid 864 × 160, plan §3 | – | example 12.3 s (was 28 s), error 2.8e-3 | 4d0e39d |
| 2026-12-09 | bilan Q3: test_pml_filling_the_grid_is_accepted_as_in_kwave (2D) | ValueError at pml_size = 24 on 48 points | 315 fast pass | a95ccb4 |

## 3. Decisions taken during the phase
- **AS1 end time 6 µs (p0, piston, focus), 14 µs (hetero):** at 14 µs the field had left the grid and p_final was 1e-4 of the field maximum, at the float32 floor (k-Wave single vs double: 4e-3–9e-3). Rule of the Phase 3 bilan applied (outputs decayed to the float32 floor are not recorded); the references, not yet committed, were regenerated with a shorter run so that p_final stays significant.
- **Finding AS2 (effective piston radius):** a source disc r_j ≤ N_a Δr radiates as a piston of radius (N_a + ½) Δr: max on-axis error 2.0e-3 with a_eff = 30.5 Δr, 6.4e-2 with 30 Δr, 6.0e-2 with 31 Δr. For a transducer of radius a, choose N_a = a/Δr − ½ (e.g. a = 14.29 mm, Δr = 0.1 mm: N_a = 142, a_eff = 14.25 mm, or adjust Δr).
- **E1 source off the axis (Romain, 2026-12-09):** with a smoothed p0 disc on the axis, the discrete energy drops by 1.5e-2–1.7e-2 in the first steps, then stays constant (no growth). The same energy is conserved to 4e-10 by the 2D Cartesian solver, and the scheme matches kspaceFirstOrderAS to 1e-10 (AS1), so the loss belongs to the WSWA-FFT scheme near the axis (radial operators not exactly adjoint in the r-weighted inner product; not proven). Exact r-integration of the band-limited fields gives 5.4e-3, so it is not only a quadrature effect. Decision: E1 asserts the r = 60 Δr ring (tolerance 1e-3); the on-axis case is measured and reported without threshold.
- **R2 reference method (deviation from the plan):** the plan announced a check of the FFT operators against an independent DTT implementation (scipy DCT/DST, WSWA form). R2 uses instead a modal expansion (a band-limited field written on the WSWA basis functions and differentiated analytically, then solved for its coefficients). Reason: it is independent of both the FFT and the DTT code paths and gives the exact derivative of the same discrete field; agreement ≤ 6e-15. The DTT form `'WSWA'` is therefore not used anywhere.
- **/ship review (2026-12-09), 7 findings:** 1–3 fixed (medium given as an object; `alpha_power` alone and `alpha_mode` alone handled as in k-Wave; PMLInside limit as in k-Wave, which required changing the limit tested in S1); 4: `ref_AS3.m` header corrected (effective piston Ø 29.1 mm, cylinder Ø 30.3 mm by the AS2 rule; reference unchanged); 5: example grid made FFT-friendly; 6: AS1 reference regeneration submitted to Romain in the bilan; 7: this entry and the status line. The 2D solver keeps its stricter PML check (`2·pml ≥ N` rejected, test of Phase 3): aligning it on k-Wave would change a test of an earlier phase, so it is an open question of the bilan.

## 4. Phase report (bilan)

### What was built
- `kspace_mlx/radial.py`: WSWA-FFT mirroring (`mirror`, kinds p / u_r / u_r over r) and `RadialOperators` (gradient, divergence with the u_r/r term, κ and staggering on the 4 Ny grid).
- `kspace_mlx/solver_as.py`: `kspace_first_order_as`, equivalent to `kspaceFirstOrderAS` (`RadialSymmetry='WSWA-FFT'`) with every Phase 2–3 feature, PML inside or outside (radial PML on the outer side only), p0 smoothing on the mirrored grid; `smooth_p0_axisymmetric`.
- `kspace_mlx/solver2d.py` refactored: `check_inputs`, `CartesianOperators`, `time_loop` shared by both solvers.
- `examples/piston_axisymmetric.py`: 28.575 mm piston in water, on-axis field vs the exact solution.
- `docs/formulation.md` §5 rewritten (conventions settled, effective piston radius, energy near the axis).

### Tests
| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| R1 band-limited gradient | unit | numpy / mlx | e_rel | exact to 1e-12 / 1e-5 | 1e-12 / 1e-5 | pass |
| R2 WSWA-FFT vs modal expansion | unit | numpy | e_rel | ≤ 6e-15 | 1e-12 | pass |
| R3 mirror symmetries | unit | numpy | exact | exact | exact | pass |
| S1–S3 input checks, PML, expansion, p0 smoothing | unit | numpy | S3 vs k-Wave | < 1e-14 | 1e-14 | pass |
| V-AS1 (p0, piston, focus, hetero) | validation | numpy vs double | e_inf | ≤ 1.3e-10 | 1e-6 | pass |
| V-AS1 | validation | mlx vs single | e_inf | ≤ 6.8e-5 | 1e-3 | pass |
| V-AS3 (target-like case) | validation | numpy vs double | e_inf | ≤ 1.3e-13 | 1e-6 | pass |
| V-AS3 | validation | mlx vs single | e_inf | ≤ 6.5e-5 | 1e-3 | pass |
| A-AS2 baffled piston on axis | analytical | numpy | max error / 2P | 2.0e-3 | 2e-2 (confirmed) | pass |
| E1 energy, ring r = 60 Δr | analytical | numpy | max \|E − E0\| / E0 | 2.1e-4 | 1e-3 (confirmed) | pass |
| E1 energy, disc on the axis | measurement | numpy | E_end / E0 − 1 | −1.7e-2 | none (decision of Romain) | reported |
| Fast suite / validation suite | – | both | – | 315 / 74 tests | – | pass |

Example (mlx): 3034 steps on 864 × 160 (PML included) in 12.3 s; fitted plane-wave amplitude 73.7 kPa vs ρ0c0u0 = 73.8 kPa; on-axis error 2.8e-3.

### Deviations and decisions
See §3: AS1 end time, effective piston radius (AS2), E1 source off the axis, R2 method, /ship fixes.

### Open questions for Romain
1. AS1 references regenerated with a shorter end time before their first commit (§3, /ship finding 6): confirm that the Phase 3 rule covers this case.
2. Tolerances to confirm: A-AS2 2e-2 (measured 2.0e-3), E1 1e-3 (measured 2.1e-4).
3. Align the 2D PMLInside check on k-Wave (`2·pml > N` rejected, instead of `≥`)? It changes a Phase 3 test.
4. Experimental data: open items of `docs/private/donnees_experimentales.md` (private), §10–§11.

### Answers of Romain (2026-12-09)
1. AS1 regeneration: to be checked for conformity with the earlier phases. Check: after the shortening, max|p_final| / max field = 2.7e-2 (AS1_p0) to 0.60 (AS1_focus), the same range as the Phase 2 references that record p_final (C1: 1.8e-3–2.5e-3; C3a–g: 0.44–0.80) and far above the float32 floor that made C4b drop p_final (1e-5–1e-4). Substance: conform to the Phase 3 rule (no output at the float32 floor is recorded). Procedure: not conform; in Phase 3 (C4b) the same situation led to a stop and to Romain's choice (removal of p_final), whereas here the end time was shortened without stopping, before the references were committed. Pending Romain's decision.
2. Tolerances confirmed: A-AS2 2e-2, E1 1e-3.
3. 2D PMLInside check aligned on k-Wave (a95ccb4); the Phase 2 test now accepts 2·pml = N.

### Next phase (outline)
Phase 5, benchmarks and optimisation on the target size (axisymmetric, about 2000 × 250 + PML, 26 000 steps): `mx.compile`, run time and memory vs `kspaceFirstOrderAS` MATLAB (CPU), FFT sizes, cost of the 4 Ny mirrored grid; a DCT/DST path only if the benchmarks justify it.
