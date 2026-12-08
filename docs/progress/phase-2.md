# Phase 2 — Sources and sensors (2D Cartesian)

Status: plan written
Branch: `phase-2-sources-sensors`

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- MATLAB MCP server (`evaluate_matlab_code`): short checks of k-Wave conventions.
- `matlab -batch` in a background shell: reference runs (`matlab/ref_*.m`) and the k-Wave double vs single check in Romain's folder.
- End of phase: `/ship` (review only, through the `code-review` skill at high effort), typed by Romain; 8 findings, all handled with the TDD cycle.
- The MATLAB MCP server was not needed: short k-Wave checks were run with `matlab -batch`.

### Scope
- In scope:
  - **precision feasibility** (first): float32 error of the k-space scheme at the target size and duration; k-Wave double vs single on Romain's coarse case (local, outside the repository);
  - **pressure sources**: `source.p_mask`, `source.p` (one signal for all points, or one row per point in column-major order of the mask), `source.p_mode` = `'additive'` (default), `'additive-no-correction'`, `'dirichlet'`; signal shorter than `Nt` (source active while `t_index ≤` signal length);
  - **velocity sources**: `source.u_mask`, `source.ux`, `source.uy` (one or one per point), `source.u_mode` = `'additive'` (default), `'additive-no-correction'`, `'dirichlet'`;
  - **sensor outputs** (binary mask): `p`, `p_max`, `p_min`, `p_rms`, `p_max_all`, `p_min_all`, `p_final`, `u` (`ux`, `uy`, staggered), `u_non_staggered`, `u_final`, `I` (`Ix`, `Iy`), `I_avg`; `sensor.record_start_index`;
  - validation cases C3 (sources) and C2b (harder PML), analytical source amplitude tests;
  - example and documentation.
- Out of scope: heterogeneous media, Stokes absorption, Dirichlet free surface study (Phase 3, C4c), axisymmetric (Phase 4), `u_max`/`u_min`/`u_rms`/`u_max_all`, split-field velocity, Cartesian (off-grid) sensor masks, `p_frequency_ref`/`u_frequency_ref` source corrections, `mx.compile` (Phase 5).

### Tasks (in order)
1. Commit this plan.
2. **F1 — float32 feasibility, k-space scheme.** Periodic domain 2048 × 1024 (dx = 0.1 mm, c0 = 1482 m/s (water, 20 °C), CFL 0.3), mlx only, Nt = 26 000. Two initial fields: (a) narrow-band, a Gaussian-windowed 1 MHz plane-wave packet (about 15 points per wavelength, as in the target); (b) broadband random field (worst case). Pressure recorded at 256 points; reference: exact spectral solution `F⁻¹{cos(c0 |k| t) F p0}` in float64 at 27 instants (every 1000 steps). Output: e_inf(t). Kept as a slow test (marker `validation`) at reduced Nt, and as a script `benchmarks/precision_float32.py` for the full run.
3. **F2 — k-Wave double vs single, Romain's coarse case (local).** Script and results in a local folder outside the repository (location in `CLAUDE.local.md`); Romain's files untouched. Run the coarse case of two of his configurations (reference without sample, and with sample) with `DataCast='off'` and `'single'`; compare p and u on the axis and on the control surfaces (e_inf, e_2) and the energy integrals of his post-processing (relative differences). Only these error figures go into the bilan.
4. Sensor outputs on the existing solver (`p0` source) — TDD, tests S1–S5.
5. Pressure sources — TDD, tests P1–P4, then validation C3-p.
6. Velocity sources — TDD, tests U1–U3, then validation C3-u.
6b. **F3 — accurate GPU FFT** (added 2026-12-08 after F1, decided by Romain: option 1, now). Custom Metal kernel (`kspace_mlx/fft_metal.py`, `mx.fast.metal_kernel`): mixed-radix Stockham FFT, one row per threadgroup in threadgroup memory (N ≤ 4096), twiddle table computed in float64 on the host and rounded once to float32; used by the mlx backend for `fft`, `ifft`, `fftn`, `ifftn`. Tests M1–M3, then F1t, F1 rerun, C1–C3 rerun.
7. Analytical amplitude of sources (A1, A2).
8. C2b (harder PML).
9. Example `examples/line_source_2d.py`; `docs/formulation.md` updated; phase report; stop for `/ship`.

### Tests

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| F1a | float32 scheme error, narrow-band field, 2048 × 1024, Nt = 26 000 | feasibility (analytical) | exact spectral solution | e_inf(t) | report; criterion 1e-3 at Nt = 26 000 (CLAUDE.md, multi-step float32) | mlx |
| F1b | same, broadband random field | feasibility | idem | e_inf(t) | report only | mlx |
| F1t | F1a at Nt = 2000 (kept in the validation suite) | validation (analytical) | idem | e_inf | 1e-3 | mlx |
| M1 | Metal FFT, 1D along axis 0 and 1, forward and inverse, N ∈ {1, 2, 8, 64, 141, 199, 250, 2000, 2048, 4096} | unit | numpy.fft float64 | e_2 = ‖a − ref‖₂/‖ref‖₂ | 3e-7 (confirmed by Romain, 2026-12-08) | mlx |
| M2 | Metal FFT more accurate than `mx.fft` on the target sizes (2048 × 1024, 2040 × 290) | unit | idem | ratio of e_2 | metal < mlx / 2 | mlx |
| M5 | (added after /ship) sizes with a prime factor > 64: 509, 1031, 2039, 2062 (four-step S × Q, Bluestein on Q) | unit | numpy.fft float64 | e_2 | 3e-7 (as M1) | mlx |
| M6 | (added after /ship) large prime Q with Bluestein length > 4096 (N = 4093) falls back to `mx.fft` with a warning | unit | — | — | — | mlx |
| M3 | N > 4096 falls back to `mx.fft` with a warning | unit | — | — | — | mlx |
| F2 | k-Wave double vs single, Romain's coarse case | feasibility (local) | k-Wave double | e_inf, e_2; energy budgets | report only | k-Wave |
| S1 | `p_max`, `p_min`, `p_rms` at sensors = max, min, rms of the recorded `p` (running formula of k-Wave) | unit | numpy on recorded `p` | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| S2 | `p_max_all`, `p_min_all` = elementwise extrema of the full field over time (with `pml_inside=False`: user grid) | unit | brute-force numpy over stored fields | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| S3 | `u_non_staggered`: half-cell spectral shift of a band-limited field back to the pressure grid | unit | analytical | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| S4 | `Ix = p · fourierShift(ux_non_staggered, 1/2)` over time, `Ix_avg` = time mean | unit | analytical (band-limited time series) | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| S5 | `record_start_index`: recorded columns = `Nt − start + 1`, equal to the last columns of a full record | unit | full record | exact | 0 | numpy, mlx |
| P1 | `p_mask` / `p` row order: one signal per point follows the column-major order of the mask | unit | constructed case | exact | 0 | numpy |
| P2 | pressure source scaling: additive `2 dt/(N c0 dx)`, dirichlet `1/(N c0²)` | unit | formula (k-Wave `scaleSourceTerms`) | e_rel | 1e-15 | host |
| P3 | `'dirichlet'`: p at the masked points equals the signal at every step | unit | signal | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| P4 | source active only while `t_index ≤` signal length | unit | constructed case | exact | 0 | numpy |
| U1 | velocity source scaling: additive `2 c0 dt/dx` (ux) and `2 c0 dt/dy` (uy); dirichlet unscaled | unit | formula | e_rel | 1e-15 | host |
| U2 | `'dirichlet'`: ux at the masked staggered points equals the signal | unit | signal | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| U3 | one signal per point for `ux` and `uy` | unit | constructed case | exact | 0 | numpy |
| A1 | plane wave from a full-width line source (periodic along y): `ux` additive and dirichlet → forward pressure amplitude vs `ρ0 c0 u0`; `p` additive and dirichlet → amplitude vs the k-Wave convention | analytical | plane-wave relations | relative amplitude error (steady part of a tone burst) | 1e-2 (confirmed by Romain, 2026-12-08) | numpy, mlx |
| A2 | finite line (strip) velocity source, `u_mode='additive'`: far-field directivity vs the two Rayleigh solutions (rigid baffle, monopole; pressure-release baffle, dipole) | analytical | 2D Rayleigh integrals (Hankel functions) | which model fits; e_2 of the directivity | report; criterion set from the result (to be confirmed) | numpy |
| V3 | C3: k-Wave cases, see below | validation | k-Wave double / single | e_inf | 1e-6 / 1e-3 | numpy, mlx |
| V2b | C2b: harder PML | validation | large domain and k-Wave | R; e_inf | numpy: \|R − R_kWave\| < 0.1 dB, e_inf 1e-6; mlx: e_inf 1e-3, R < −90 dB or the float32 floor, whichever is higher (see C2b) | numpy, mlx |

### Validation cases (k-Wave references, `DataCast` off and single)

- **C3a** — pressure line source, tone burst (5 cycles, 1 MHz, Tukey), `p_mode='additive'`; sensors: `p`, `p_max`, `p_rms`, `u_non_staggered`, `I_avg`, `p_max_all`, `p_final`, `u_final`.
- **C3b** — same with `'additive-no-correction'`.
- **C3c** — same with `'dirichlet'`.
- **C3d** — one signal per point: line array with a linear delay law (steered beam), `p_mode='additive'`.
- **C3e** — velocity line source (`u_mask`, one `ux` signal), `u_mode='additive'`, with `record_start_index > 1`.
- **C3f** — same with `u_mode='dirichlet'`, plus a `uy` source on a second line.
- **C3g** — `ux` per point plus `p0` and `PMLInside=false` (combination of features).
- **C2b** — PML sweep: broadband point source near a corner (grazing incidence on two PMLs), PML size 10/20/40, alpha 1/2/4; small vs large domain, R in dB per sensor, ours vs k-Wave.

Grids: 160 × 128 (even/even) for C3a–C3c, 141 × 120 (odd/even, dx ≠ dy) for C3d–C3g (changed from 192 × 160 and 151 × 128 when `matlab/ref_C3.m` was written; see Decisions).

### Physical assumptions and k-Wave conventions relied upon
Read in k-Wave 1.4.1 (`kspaceFirstOrder2D.m`, `kspaceFirstOrder_scaleSourceTerms.m`, `kspaceFirstOrder_extractSensorData.m`, `kspaceFirstOrder_createStorageVariables.m`, `kspaceFirstOrder_saveIntensity.m`, `fourierShift.m`), not transcribed:
- Order within a time step: u update (PML, gradient of p), velocity source, ρ update, pressure source, equation of state, then (first step) `p0`, then recording.
- Pressure source scaling: additive and additive-no-correction `× 2 dt/(N c0 dx)` (N = 2; `dx` along x is used for both directions, also when dx ≠ dy); dirichlet `/(N c0²)`, and the value is written into both ρ_x and ρ_y. Additive: the masked values are placed in a zero field, filtered by `source_kappa = cos(c_ref |k| dt/2)` (FFT order) and added to ρ_x and ρ_y; additive-no-correction: added at the masked points only.
- Velocity source scaling: additive and additive-no-correction `× 2 c0 dt/dx` for `ux`, `× 2 c0 dt/dy` for `uy`; dirichlet unscaled. Same three modes as for p, applied to `ux_sgx`, `uy_sgy` (staggered grids).
- One signal (1 row) applies to every masked point; several rows apply one per point, in the column-major order of the mask.
- `u_non_staggered`: `ux_sgx` shifted by `ifftshift(exp(−i kx dx/2))` along x only (1D FFT), same along y.
- `p_rms`: running formula `sqrt((p_rms² (n−1) + p²)/n)` over recorded steps; `p_max`/`p_min` over recorded steps; `p_max_all`/`p_min_all`/`*_final` on the user grid (trimmed when `PMLInside=false`).
- Intensity: `Ix = p · fourierShift(ux_non_staggered, 1/2)` along time (Fourier interpolation, periodic in time over the record), `Ix_avg` = time mean.
- A1/A2 check the physical meaning of these conventions (amplitude of the radiated wave, monopole or dipole radiation of an additive velocity source), which matters for Romain's source calibration `W = ½ ρ c u0² A`.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-08 | S1-S5 test_p_statistics, test_field_extrema, test_half_cell_shift_of_a_sine, test_u_non_staggered_is_the_shifted_final_velocity, test_fourier_shift_time, test_intensity, test_record_start_index | ImportError shift_half_cell / fourier_shift_time | 18 passed (numpy, mlx); T9 kept unchanged (velocity arguments optional) | b9efb81 |
| 2026-12-08 | P1-P4, U1-U3 test_sources.py (6 tests) | ImportError kspace_mlx.source; then default p_mode passed as None (fixed) | 9 passed (numpy, mlx); C1/C2 unchanged | 9e9d1c1 |
| 2026-12-08 | V3 test_C3_matches_kwave (C3a-g, 17 outputs) | no red on the implementation (sources and sensors written in the previous cycles); red step = generation of C3a-g.h5 | numpy vs double e_inf ≤ 4.6e-14; mlx vs single ≤ 2.5e-5 | 936403d |
| 2026-12-08 | F1a narrow-band, mlx 2048×1024, Nt = 26 000 (benchmarks/precision_float32.py) | — | e_inf: 5.5e-5 (1000), 5.3e-4 (10 000), 9.8e-4 (25 999), peak 2.8e-3 (24 000); e_2 1.33e-3 at 25 999; ~linear growth. Criterion 1e-3 not met over the whole run → stop, reported to Romain | — |
| 2026-12-08 | F1 diagnosis, quasi-1D 2048×8, Nt = 19 500 | — | e_inf: numpy f64 2.9e-13; numpy f32 ops only 4.4e-5; numpy f32 state 6.5e-5; mlx f32 3.7e-4. FFT round trip: numpy f32 1.2e-7, mlx 3.7e-7 → MLX FFT accuracy dominates | — |
| 2026-12-08 | F2 k-Wave double vs single, Romain's coarse case (local, a few thousand steps) | — | p, uz on axis and control surfaces: e_inf ≤ 5.9e-5, e_2 ≤ 6.5e-5; p_max_all 2.8e-5; energy budget R, A, L: rel. diff ≤ 3.4e-5 (residuals ~1e-7 of E_i differ in sign) | — |
| 2026-12-08 | A1 exploration (plane wave, 1D-like 512×16) | — | front amplitude / (ρ c u0): ux additive 0.9998, dirichlet 0.9969, no-correction 1.0018; p sources: amplitude = signal on each side; corr(front, back): u sources −0.91 (dipole), p sources +1.00 (monopole) | — |
| 2026-12-08 | FFT accuracy, one forward fft2 vs float64 | — | numpy f32 3.6e-8; mlx GPU fft2 3.5e-7 (2048×8) to 5.1e-7 (2000×250); mlx GPU rfft2 4.7e-7; mlx CPU 1.6e-7 | — |
| 2026-12-08 | F1b broadband random field, mlx 2048×1024, Nt = 26 000 | — | e_inf: 3.4e-4 (1000), 2.0e-3 (5000), 3.4e-3 (10 000), 8.5e-3 (25 999); e_2 9.7e-3; ~linear growth; 12.5 ms/step | — |
| 2026-12-08 | F3 M1-M4 test_fft_metal.py (45 tests) | ImportError fft_metal; M4 assertion (backend still on mx.fft) | e_2 ≤ 2.6e-7 (N = 199), 1.1-1.5e-7 for smooth N; mx.fft 3.3-4.6e-7; 2D 2048×1024: 1.6e-7 vs 5.0e-7 | 3467dd3 |
| 2026-12-08 | F1t test_float32_scheme_error_target_grid (2048×1024, Nt = 2000) | no red: already below 1e-3 with mx.fft (8.9e-5) | e_inf 1.9e-5 | 3467dd3 |
| 2026-12-08 | C1, C2, C3 rerun with the Metal FFT | — | 22 validation tests pass; C3 mlx worst e_inf 2.7e-5 (was 2.5e-5) | 3467dd3 |
| 2026-12-08 | A1 test_plane_wave_amplitude (6 cases × 2 backends) | no red: analytical check of existing sources | amplitude error ≤ 3.4e-3 (p dirichlet), 2.2e-4 (ux additive); corr(front, back) +1.000 (p), −0.913 (u) | 47fbc21 |
| 2026-12-08 | A2 test_additive_velocity_strip_radiates_as_a_dipole (numpy) | no red: analytical check of existing sources | additive: e_2 vs dipole 0.062, vs rigid baffle 0.096; dirichlet (report): 0.137 / 0.088, D(72°) = 0.09 vs 0.018 (rigid) | 9bf3761 |
| 2026-12-08 | V2b test_C2b_pml_sweep_matches_kwave (9 configs × 2 backends) | red step = generation of C2b.h5 (no new code) | numpy e_inf ≤ 3.3e-15, ΔR < 0.1 dB; mlx e_inf ≤ 2.0e-6; R worst sensor: s10_a1 −14.6, s20_a2 −65.2, s40_a2 −68.9 dB | d57fc21 |
| 2026-12-08 | F1 rerun with the Metal FFT (F1 runs used a water sound speed 0.3 % lower than the 1482 m/s now in the script), 2048×1024, Nt = 26 000 | — | narrow-band: e_inf 1.1e-4 (10 000), 2.2e-4 (25 999), max 5.4e-4 (24 000) — criterion 1e-3 met over the whole run (mx.fft: max 2.8e-3); broadband: 2.2e-3 at 25 999 (mx.fft: 8.5e-3); 12.5 ms/step (mx.fft: 12.5-14.5) | — |
| 2026-12-08 | /ship #1: M5 test_large_prime_factors, M6 fallback | M5: e_2 5.8e-7 (direct DFT, N = 1031), M6: no warning | 2D e_2 ≤ 2.0e-7 (2062×256: 1.8e-7, mx.fft 4.2e-7); time ≤ 2.2× mx.fft | 0555ebd |
| 2026-12-08 | /ship #2 private details removed from phase-2.md and the F1 benchmark | — | git grep: none left in tracked files | dc66597 |
| 2026-12-08 | /ship #3 test_default_output_is_git_ignored | AttributeError default_output | pass | c093592 |
| 2026-12-08 | /ship #4 test_no_host_to_device_copy_inside_the_time_loop | asarray after the first fftn | pass (numpy, mlx) | 9288069 |
| 2026-12-08 | /ship #5 test_real_input_and_fftn held to 3e-7 | — (tightened) | pass | 45af1cc |
| 2026-12-08 | /ship #6 C3 grids recorded as a decision | — | — | 42cd78d |
| 2026-12-08 | /ship #7 test_p_rms_float32_over_a_long_record | float32 sum 6.7e-6 > 2e-6 | Kahan: 1.4e-8 vs float64, 7.3e-6 vs k-Wave running formula | 311b5de |
| 2026-12-08 | /ship #8 source input tests (2) | wrong error / no warning | pass; behaviour checked against k-Wave 1.4.1 | d48e0d7 |
| 2026-12-08 | All suites after the /ship fixes | — | 270 fast + 42 validation pass; F1t 7.8e-6 (c0 = 1482 m/s) | d48e0d7 |

## 3. Decisions taken during the phase
- **F1: float32 criterion not met with the MLX FFT; Romain chose to keep the criterion and to fix the FFT now (option 1, 2026-12-08).** Diagnosis (TDD log): MLX GPU FFT error 3.5–5e-7 per transform, ~3× a plain float32 FFT; numpy's float32 FFT computes internally in float64 (error = output rounding floor, 2.5e-8 for any N), so it is not a float32 reference. MLX GPU `matmul` in float32 has an error of 7.8e-4 (reduced-precision inputs, TF32-like), which rules out matmul-based FFTs (four-step) on the GPU.
- **C3 grids** (recorded after the /ship review): `ref_C3.m` uses 160 × 128 and 141 × 120 instead of the planned 192 × 160 and 151 × 128. The properties the plan asked for are kept (one even/even grid; one odd/even grid with dx ≠ dy); the smaller grids keep the 7 reference files at 1.7–2.0 MB each. The change was not recorded when it was made.
- **p_rms** (after the /ship review): the plan (S1) named k-Wave's running formula sqrt((p_rms²(n−1)+p²)/n). In float32 over 26 000 steps that formula has a relative error of about 4e-6 vs float64, and an uncompensated sum on the GPU 6.7e-6; kspace-mlx uses a Kahan-compensated sum of p² (1.4e-8). Difference from k-Wave single: ~7e-6, far below the 1e-3 validation tolerance (test `test_p_rms_float32_over_a_long_record`).
- **Source input checks** (after the /ship review; public API): checked against k-Wave 1.4.1 — `p` without `p_mask` is an error there ("The field source.p_mask must be defined"), `p_mask` without `p` and an empty source run silently. kspace-mlx raises the same error (also for `ux`/`uy` without `u_mask`) and runs the two other cases with a `UserWarning`, to stay compatible with k-Wave scripts.
- **A2:** the additive velocity source radiates as a dipole (corr(front, back) = −0.91); A2 compares its directivity with the rigid-baffle piston (Romain, 2026-12-08).

## 4. Phase report (bilan)

### What was built
- `kspace_mlx/source.py`: time-varying pressure (`p_mask`, `p`, `p_mode`) and velocity (`u_mask`, `ux`, `uy`, `u_mode`) sources, modes `additive`, `additive-no-correction`, `dirichlet`, one signal or one per point; input checks as in k-Wave.
- `kspace_mlx/sensor.py`: `p`, `p_max`, `p_min`, `p_rms` (Kahan sum), `p_max_all`, `p_min_all`, `p_final`, `u`, `u_non_staggered`, `u_final`, `I`, `I_avg`, `record_start_index`.
- `kspace_mlx/fft_metal.py`: accurate GPU FFT (Metal Stockham kernel, float64-derived twiddles; four-step + Bluestein for prime factors > 64), default of the mlx backend (`MlxBackend(fft_impl="mlx")` keeps `mx.fft`).
- `kspace_mlx/solver2d.py`: sources injected in k-Wave's order; p0 optional.
- `benchmarks/precision_float32.py` (F1), `examples/line_source_2d.py`, `matlab/ref_C3.m`, `matlab/ref_C2b.m`, `docs/formulation.md` §4 and §4.1 settled.

### Tests
| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| S1–S5 sensor outputs (7 tests) | unit | numpy, mlx | e_rel | ≤ 1e-12 / 1e-5 | 1e-12 / 1e-5 | pass |
| S1 p_rms, Nt = 26 000 | unit | mlx | rel. error vs float64 | 1.4e-8 | 2e-6 | pass |
| P1–P4, U1–U3 sources (8 tests) | unit | numpy, mlx | scaling, e_rel | exact / ≤ 1e-5 | 1e-15 / 1e-12 / 1e-5 | pass |
| M1–M6 Metal FFT | unit | mlx | e_2 vs float64 | ≤ 2.6e-7 (1D), ≤ 2.0e-7 (2D) | 3e-7 (to be confirmed) | pass |
| C3a–g vs k-Wave (17 outputs each) | validation | numpy | e_inf vs double | ≤ 4.6e-14 | 1e-6 | pass |
| C3a–g vs k-Wave | validation | mlx | e_inf vs single | ≤ 2.7e-5 | 1e-3 | pass |
| C2b PML sweep (9 configs) | validation | numpy | e_inf; ΔR | ≤ 3.3e-15; < 0.05 dB | 1e-6; 0.1 dB | pass |
| C2b PML sweep | validation | mlx | e_inf; R | ≤ 2.0e-6; R within bound | 1e-3; max(R_double + 0.5 dB, −90 dB) (margin to be confirmed) | pass |
| A1 plane-wave amplitude (6 cases) | analytical | numpy, mlx | amplitude error | ≤ 3.4e-3 | 1e-2 (to be confirmed) | pass |
| A2 strip directivity | analytical | numpy | e_2 vs dipole / rigid | 0.062 / 0.096 | dipole best, < 0.1 (to be confirmed) | pass |
| F1t scheme error, 2048 × 1024, Nt = 2000 | analytical | mlx | e_inf | 7.8e-6 | 1e-3 | pass |
| F1a same, Nt = 26 000, narrow-band (benchmark) | feasibility | mlx | max e_inf | 5.4e-4 (mx.fft: 2.8e-3) | 1e-3 | met |
| F1b same, broadband | feasibility | mlx | max e_inf | 2.7e-3 (mx.fft: 8.5e-3) | report | — |
| F2 k-Wave double vs single, Romain's coarse case | feasibility (local) | k-Wave | e_inf; energy budget | ≤ 5.9e-5; ≤ 3.4e-5 | report | — |
| C1, C2 (Phase 1) | validation | both | e_inf | unchanged | 1e-6 / 1e-3 | pass |

Suites: 270 fast tests, 42 validation tests, all pass.

### Benchmarks
- 2048 × 1024, mlx: 12.5 ms/step (Metal FFT and `mx.fft` alike). One 2D FFT: Metal 1.4 ms vs `mx.fft` 1.2 ms (2048 × 1024); up to 2.2× slower than `mx.fft` on sizes with large prime factors. Full optimisation: Phase 5.

### Deviations from the plan and decisions
See §3: F1 criterion and the Metal FFT (option 1, Romain), A2 model, C3 grids, p_rms formula, source input checks; tests M5, M6 added after `/ship`; private details removed from this file and the benchmark (the first plan commit still contains them: the branch must be squash-merged, as in Phase 1).

### Open questions for Romain
1. Tolerances to confirm: M1 3e-7 (Metal FFT, e_2 per transform); A1 1e-2; A2 criterion (dipole best, e_2 < 0.1); C2b float32 margin 0.5 dB.
2. Velocity source = dipole (A1, A2): your transducer, modelled in k-Wave by `u_mask` + `ux` additive, radiates as a free force dipole, not a baffled piston. W = ½ρcu0²A holds only for the forward plane wave. To be weighed in Phase 4 (AS2 vs the exact baffled-piston solution) and Phase 6 (calibration).
3. PML at grazing incidence: default PML (20, α = 2) reflects about −65 dB in a corner (−125 dB at normal incidence). Acceptable for the target case?
4. Hydrophone map parameters (z planes, radial extent, step): still needed before Phase 6.

### Romain's answers (2026-12-08)
- Bilan approved; tolerances M1 (3e-7), A1 (1e-2), A2 (dipole best, e_2 < 0.1) and the C2b float32 margin (0.5 dB) confirmed; dipole effect to be quantified in Phase 4 (AS2); PML at grazing incidence (−65 dB) accepted.
- Hydrophone map parameters: still to come; Claude reminds Romain.

### Proposed outline for Phase 3
Heterogeneous `sound_speed`, `density` (ρ0 on the staggered grids), Stokes `alpha_coeff`; sharp interfaces; Dirichlet free surface (p = 0). Validation C4 (two layers, R/T vs analytical and k-Wave), C4b (density ratio 2/10/100, stability), C4c (free surface: R = −1, plane position, oblique incidence), C5s (Stokes attenuation). Review of the validation tolerances at the end of Phase 3 (CLAUDE.md).
