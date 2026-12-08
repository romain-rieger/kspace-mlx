# Phase 1 — 2D Cartesian, linear, lossless, homogeneous

Status: bilan approved (2026-12-08); squash-merged into `main`, tag `phase-1`; pushed (2026-12-08)
Branch: `phase-1-2d-homogeneous`

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- MATLAB MCP server (`evaluate_matlab_code`): short checks of k-Wave conventions.
- `matlab -batch` in a background shell: reference runs (`matlab/ref_*.m`).
- End of phase: `/ship` (review only), typed by Romain.

### Scope
- In scope:
  - `io_kwave.py`: read the HDF5 reference files written by MATLAB (column-major → axis order of k-Wave: axis 0 = x);
  - `grid.py`: `KGrid` (sizes, spacings, wavenumber vectors in k-Wave order, |k|, x/y vectors, `make_time`, `set_time`, `t_array`);
  - `operators.py`: k-space correction κ, staggered derivative multipliers `i k_ξ e^{±i k_ξ Δξ/2}`;
  - `pml.py`: split-field PML profiles on the regular and staggered grids; `pml_inside` true and false;
  - `filters.py`: `smooth` (k-space Blackman window, built by rotation, magnitude restored), used for `p0`;
  - `sensor.py`: binary mask → linear indices in MATLAB column-major order; preallocated buffers; records `p` and `p_final`;
  - `solver2d.py`: `kspace_first_order_2d` for a homogeneous, linear, lossless medium with an initial pressure `p0`;
  - validation cases C1 (three variants) and C2;
  - one example script; update of `docs/formulation.md` (items settled in this phase).
- Out of scope: heterogeneous media and `rho0` on staggered grids (Phase 2), time-varying sources (Phase 2), recording of `u`, `p_max`, `p_rms`… (Phase 2), absorption and nonlinearity (Phase 3), `mx.compile` and benchmarks (Phase 4), automatic PML size (`PMLSize='auto'`).

### Tasks (in order)
1. Commit this plan.
2. `matlab/kmx_h5write.m` (helper: write MATLAB arrays to HDF5) and `matlab/ref_io.m` → `tests/reference/io.h5`; `io_kwave.py` (T1).
3. `matlab/ref_grid.m` → `tests/reference/grid.h5`; `grid.py` (T2, T3).
4. `operators.py` (T4, T5, T6).
5. `matlab/ref_pml.m` → `tests/reference/pml.h5`; `pml.py` (T7).
6. `matlab/ref_smooth.m` → `tests/reference/smooth.h5`; `filters.py` (T8).
7. `sensor.py` (T9).
8. `solver2d.py`: k-space exactness test in a periodic domain (T10), backend consistency (T11).
9. `matlab/ref_C1.m` → `tests/reference/C1.h5`; validation C1a, C1b, C1c (V1).
10. `matlab/ref_C2.m` → `tests/reference/C2.h5`; validation C2 (V2).
11. `examples/c1_initial_value_2d.py`; `docs/formulation.md` updated; `CLAUDE.md` command table if needed.
12. Phase report; stop and ask Romain to run `/ship`.

### Validation cases

All cases: water-like homogeneous medium, `c0 = 1500 m/s`, `rho0 = 1000 kg/m³`, `PlotSim=false`, `sensor.record = {'p', 'p_final'}` (C1) or `{'p'}` (C2). Every script runs twice, `DataCast='off'` and `DataCast='single'`, and saves inputs and outputs of both runs in one file.

- **C1a** — `Nx = Ny = 128`, `dx = dy = 0.1 mm`, `p0` = disc of radius 5 points (amplitude 1 Pa) off-centre, `Smooth=true` (default), PML inside (default size 20, alpha 2), `makeTime` with default CFL, 6 point sensors (two of them inside the PML).
- **C1b** — odd and unequal sizes and spacings: `Nx = 121`, `Ny = 100`, `dx = 0.1 mm`, `dy = 0.08 mm`; same kind of `p0`; `PMLSize = [16 12]`, `PMLAlpha = [2 3]`. Exercises the odd-N wavenumber vector, the even-N Nyquist term, dx ≠ dy and per-axis PML settings.
- **C1c** — as C1a with `PMLInside=false`, `PMLSize = [10 14]` (grid enlarged by k-Wave; `p_final` trimmed back to the user grid).
- **C2** — PML performance. Gaussian `p0` (σ = 2.5 points), `Smooth=false` (so that `p0` is identical on both grids). Small domain 128 × 128 with PML inside (default settings); large domain 384 × 384 with the same `dx`, same physical positions of source and sensors, and a time window short enough that no wave reflected by the large-domain boundary reaches the sensors. Sensors at 6 points from the inner edge of the PML of the small domain (5 interior points in between; the plan said 5 points, corrected after the `/ship` review). Reflection level `R = 20 log10( max|p_small − p_large| / max|p_large| )` per sensor.

### Tests

Metrics: `e_inf = max|p − p_ref| / max|p_ref|` (global, over all sensors and time steps, or over the whole field) and `e_2 = ||p − p_ref||_2 / ||p_ref||_2`. Both are reported; the tolerance applies to `e_inf`.

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| T1 | `io_kwave.read_h5` returns arrays with MATLAB's axis order (3×4 matrix, logical mask, scalar, string attribute) | unit | `io.h5` (MATLAB) | exact | 0 | host (numpy) |
| T2 | `KGrid`: `kx_vec`, `ky_vec`, `k`, `x_vec`, `y_vec`, `k_max` for (128, 128), (121, 100), (64, 1) shapes | unit | `grid.h5` (`kWaveGrid`) | e_inf | 1e-14 | host |
| T3 | `KGrid.make_time` (`dt`, `Nt`, `t_array`) with default CFL, given CFL, given `t_end` | unit | `grid.h5` (`makeTime`) | `Nt` exact; `dt` e_rel | 1e-15 | host |
| T4 | κ = sinc(c_ref k dt / 2) in FFT order; κ(0) = 1 | unit | analytical | e_inf | 1e-15 | host |
| T5 | staggered derivative `F⁻¹{i k e^{±i k Δ/2} F f}` of `sin(2π m x / L)` equals `f'(x ± Δ/2)`; even and odd N, axes 0 and 1; κ = 1 | unit | analytical | e_rel | 1e-12 / 1e-5 (N ≤ 256, N/(2m) ≤ 16) | numpy, mlx |
| T6 | multipliers in FFT order equal `ifftshift` of the k-Wave-ordered `kgrid.kx_vec` expressions; Nyquist term of even N real | unit | `KGrid` + analytical | exact | 0 | host |
| T7 | PML profiles (regular and staggered, x and y, sizes 10/20, alpha 2/3) | unit | `pml.h5` (k-Wave `getPML`) | e_inf | 1e-14 | host |
| T8 | `smooth(p0, restore_max=True)` for shapes (128,128), (121,100), (64,51) | unit | `smooth.h5` (k-Wave `smooth`) | e_inf | 1e-12 | host |
| T9 | sensor mask → indices in column-major order; recorded rows follow that order | unit | `numpy.flatnonzero(mask.ravel(order='F'))` | exact | 0 | numpy, mlx |
| T10 | k-space exactness: periodic domain (PML alpha = 0), random smooth `p0`, no smoothing; `p` after n steps vs `F⁻¹{cos(c0 |k| n dt) F p0}` (Tabei et al. 2002) | unit (analytical) | analytical | e_inf over the field | 1e-10 / 1e-3 (to be confirmed by Romain) | numpy, mlx |
| T11 | mlx vs numpy on C1a inputs | unit | numpy run | e_inf | 1e-3 | mlx |
| V1 | C1a, C1b, C1c: `p` at sensors and `p_final` | validation | k-Wave double / single | e_inf | 1e-6 (numpy vs double), 1e-3 (mlx vs single) | numpy, mlx |
| V2 | C2: `p` at sensors on small and large domains; reflection level R | validation | k-Wave double / single | e_inf; |R − R_kWave| | 1e-6 / 1e-3; 0.1 dB (to be confirmed by Romain) | numpy, mlx |

Tolerances 1e-12 / 1e-5 (exact operations) and 1e-6 / 1e-3 (validation) are those of `CLAUDE.md`. T10 accumulates rounding over many time steps: its tolerances are not defined in `CLAUDE.md` and are flagged. Host-side tests (T1–T4, T6–T8) run in float64 numpy only: the corresponding quantities are built once on the host in float64 and then cast to the backend dtype, as k-Wave builds its operators in double before `DataCast` (`kspaceFirstOrder_dataCast.m` casts `kappa`, `ddx_k_shift_*`, `pml_*`).

### Physical assumptions and k-Wave conventions relied upon
Checked in the k-Wave 1.4.1 source (read, not transcribed) before writing this plan:
- Grid (`kWaveGrid.makeDim`): `kx_vec = (2π/dx)·n/Nx` with `n = −Nx/2 … Nx/2−1` (even) or `−(Nx−1)/2 … (Nx−1)/2` (odd), DC at index `floor(Nx/2)` (0-based); `x_vec = dx·n`. `k_max = min(kx_max, ky_max)`. The k-Wave order is `fftshift`ed; `ifftshift` of it equals `numpy.fft.fftfreq` order for both parities.
- `makeTime`: `dt = cfl·min(dx, dy)/max(c)`, default `cfl = 0.3`, default `t_end = sqrt(x_size² + y_size²)/min(c)`, `Nt = floor(t_end/dt) + 1`.
- Reference sound speed: `c_ref = max(c0)` by default; here `c0` is a scalar, so `c_ref = c0`.
- κ = sinc(c_ref |k| dt/2) multiplies the spectrum in both the gradient and the divergence; the shift multipliers use the 1D vectors `kx_vec`, `ky_vec` (`docs/formulation.md` §2).
- Time loop order per step: `u` from `p`, then `ρ_x, ρ_y` from `u`, then `p = c0² (ρ_x + ρ_y)`, then recording. For `p0`: at the first step `p = p0`, `ρ_ξ = p0/(2 c0²)`, `u_ξ(−dt/2) = +(dt/(2ρ0)) ∂p0/∂ξ` (staggered), from `u(dt/2) = −u(−dt/2)`. The first recorded sample is `p0` (after smoothing), at t = 0.
- PML: multiplicative split-field form; profile `α(ξ) = pml_alpha·(c_ref/Δξ)·(depth/pml_size)⁴`, applied as `exp(−α dt/2)` twice per update; on the staggered grid the depth is shifted by half a point. With `pml_inside=false` the grid is enlarged by `pml_size` on each side, `p0` is smoothed before the enlargement, and the outputs are given on the user grid.
- Smoothing of `p0` (default on): multiplication of the spectrum by a Blackman window (α = 0.16) built in 2D by rotation, symmetric for odd sizes and periodic (N+1 points, last dropped) for even sizes; the maximum of |p0| is then restored.
- Sensor data: points ordered as MATLAB's `find(mask)` (column-major), one column per time step, `Nt` columns.
- Each of these points is checked by a test (T2–T10, V1, V2).

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-07 | T1 test_read_h5_restores_matlab_axis_order | ModuleNotFoundError kspace_mlx.io_kwave | exact match, 7 fields | c83936a |
| 2026-12-07 | T2 test_grid_vectors_match_kwave, T3 test_make_time_matches_kwave, test_set_time | ModuleNotFoundError kspace_mlx.grid | vectors e_inf 2.9e-16; Nt exact, 5 makeTime cases | 8912aba |
| 2026-12-08 | T4 test_kappa, T5 test_staggered_derivative_of_sine, T6 test_shift_derivative_is_ifftshift_of_kwave_expression | ModuleNotFoundError kspace_mlx.operators; then T6 fftfreq check off by 1 ulp (see §3) | kappa e_inf < 1e-15; T5 e_rel 4.5e-14 (numpy), 2.8e-6 (mlx); T6 multiplier exact | c359bc8 |
| 2026-12-08 | T7 test_pml_profile_matches_kwave | ModuleNotFoundError kspace_mlx.pml | e_inf 1.1e-16 (3 cases x regular/staggered) | 2566361 |
| 2026-12-08 | T8 test_smooth_matches_kwave | ModuleNotFoundError kspace_mlx.filters | e_inf 6.1e-16 (3 shapes, even/odd) | 72f9d99 |
| 2026-12-08 | T9 test_mask_indices_follow_matlab_column_major_order, test_recorder_rows_follow_mask_order | ModuleNotFoundError kspace_mlx.sensor | exact, numpy and mlx | c9b2196 |
| 2026-12-08 | T10 test_kspace_scheme_is_exact_in_periodic_domain | ModuleNotFoundError kspace_mlx.solver2d | e_inf after 200 steps: 3.5e-14 (numpy), 4.0e-5 (mlx); shapes (64,64), (65,48) | a0f1e17 |
| 2026-12-08 | V1 test_C1_matches_kwave (C1a/b/c), T11 test_mlx_matches_numpy_on_C1a | no red on the implementation (solver already written for T10); red step = generation of C1.h5 | numpy vs double e_inf ≤ 4.2e-13; mlx vs single ≤ 2.9e-4; T11 mlx vs numpy 1.6e-4 | 30b9e22 |
| 2026-12-08 | V2 test_C2_pml_reflection_matches_kwave | no red on the implementation; red step = generation of C2.h5 | e_inf numpy 2.5e-15, mlx 5.9e-6; R numpy = k-Wave double (−124.9…−132.2 dB); R mlx not asserted (open question) | 7ef3da8 |
| 2026-12-08 | /ship 2-4: test_record_given_as_a_single_string, test_sound_speed_ref_keywords, test_sound_speed_ref_unknown_keyword, test_pml_too_thick_or_negative_is_rejected | 9 failures: record split into characters; float('max'); no error for thick or negative PML | 14 passed in test_solver2d.py | 1c36b3f |
| 2026-12-08 | /ship 6, 8: test_C1_matches_kwave, test_C2_pml_reflection_matches_kwave read sensor.record from the reference inputs | refactor of test inputs (no red: behaviour unchanged) | regenerated files bitwise identical except the new record attribute; validation numbers unchanged | 8041c21 |
| 2026-12-08 | V2 float32 threshold in test_C2_pml_reflection_matches_kwave | no red run; discrimination shown by the PML sweep (10-point PML: −80.5 dB > −90 dB) | mlx R max −104.5 dB < −90 dB | ce0eca4 |

## 3. Decisions taken during the phase
- Public API (new in this phase, to be reviewed by Romain): `KGrid(Nx, dx, Ny, dy)` with `make_time`/`set_time` (k-Wave argument order, snake_case methods); `kspace_first_order_2d(kgrid, medium, source, sensor, *, backend, pml_size, pml_alpha, pml_inside, smooth_p0)`. `medium`, `source`, `sensor` are dicts or objects with attributes, with k-Wave field names. The function always returns a dict of numpy arrays (`p`, `p_final`), even when only `p` is recorded (k-Wave returns a bare matrix in that case).
- `smooth` lives in a new module `kspace_mlx/filters.py` (not in the target layout of `CLAUDE.md`): k-Wave uses it for `p0`, and later for `c0` and `rho0`, so it is not specific to sources.
- The solver uses 2D FFTs with precomputed 2D multipliers `i k e^{±ikΔ/2} κ`, as k-Wave. k-Wave multiplies `κ` and the 1D shift operator separately; the product changes the rounding by O(1e-16) only (C1: e_inf ≤ 4.2e-13 vs k-Wave double).
- MATLAB reference files are written with `matlab/kmx_h5write.m` (plain HDF5, one group per variant, `double` and `single` sub-groups); `io_kwave.read_h5` transposes back to MATLAB axis order.
- `makeTime`: k-Wave adds one step when `floor(t_end/dt) ≠ ceil(t_end/dt)` and `rem(t_end, dt) == 0`. Not reproduced: it did not change `Nt` in any of the 5 reference cases (T3). Revisit if a case shows a difference.
- V2: the reflection level R is asserted for numpy only (see open question 2).
- Answers from Romain on the bilan (2026-12-08):
  - D1 (tolerances): option A, keep 1e-6 (numpy vs double), 1e-3 (mlx vs single); T10 tolerances (1e-10 / 1e-3) and the 0.1 dB reflection tolerance (numpy) confirmed. Recorded in `CLAUDE.md`; to be reviewed at the end of Phase 3.
  - D2 (C2 reflection in float32): option B, R < −90 dB at every sensor for mlx (14 dB above the float32 floor of about −104 dB, 9.5 dB below a 10-point PML at −80.5 dB; measurements in `docs/formulation.md` §3); a harder PML case (option C) in Phase 2.
  - D3 (API names): option A, `kspace_first_order_2d` with snake_case options, dict return value.
  - D4 (harder PML case in Phase 2): yes.
  - D5 (`/ship` findings): fix 1, 2, 3 (accept 'max'/'min'/'mean'), 4, 6, 7, 8; leave 5.
  - D6 (publication): as in `CLAUDE.md`: squash-merge into `main`, tag `phase-1`, push `main` and the tag after confirmation.
- T6, 2026-12-08 (Romain, option A): the auxiliary check `ifftshift(kgrid.kx_vec) == 2π·fftfreq(N, dx)` uses `rtol = 1e-15` instead of exact equality. The two vectors differ by 1 ulp (2.1e-16 relative) because k-Wave computes `(2π/dx)(n/N)` and numpy `2π n/(N dx)`. The multiplier itself is still compared exactly. Plan tolerance "exact, 0" was wrong for this comparison.

## 4. Phase report (bilan)

### Built
- `kspace_mlx/io_kwave.py`: `read_h5` (HDF5 written by MATLAB → nested dicts, MATLAB axis order).
- `kspace_mlx/grid.py`: `KGrid` (`kx_vec`, `ky_vec`, `k`, `x_vec`, `y_vec`, `k_max`, `make_time`, `set_time`, `t_array`).
- `kspace_mlx/operators.py`: `kappa`, `shift_derivative`.
- `kspace_mlx/pml.py`: `pml_profile` (regular and staggered grids).
- `kspace_mlx/filters.py`: `smooth`, `blackman_window_2d`, `blackman`.
- `kspace_mlx/sensor.py`: `mask_to_indices`, `SensorRecorder` (preallocated device buffers; `p`, `p_final`).
- `kspace_mlx/solver2d.py`: `kspace_first_order_2d` (homogeneous, linear, lossless; `p0`; PML inside or outside; numpy or mlx).
- MATLAB: `matlab/kmx_h5write.m`, `ref_io.m`, `ref_grid.m`, `ref_pml.m`, `ref_smooth.m`, `ref_C1.m`, `ref_C2.m`; references in `tests/reference/` (largest: C2.h5, 1.7 MB).
- Example: `examples/c1_initial_value_2d.py` (C1a grid, medium, p0 and three of its sensors; both backends; figure).
- `docs/context.md`: software layers of k-Wave and kspace-mlx (MATLAB, Python, MLX, Metal), with diagrams; linked from `README.md`.
- Input checks: `sensor.record` as a single string, `medium.sound_speed_ref` keywords `'max'`/`'min'`/`'mean'`, PML size against the grid size.
- `docs/formulation.md`: §2–§4 items settled in this phase (the remaining **[verify]** marks concern Phases 2, 3 and 5).

### Test results
Fast suite: 170 passed (`pytest -q`). Validation: 8 passed (`pytest -m validation`). k-Wave 1.4.1, MATLAB R2026a Update 5.

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| T1 HDF5 reader | unit | host | exact | 0 | 0 | pass |
| T2 grid vectors vs `kWaveGrid` | unit | host | e_inf | 2.9e-16 | 1e-14 | pass |
| T3 `make_time` vs `makeTime` (5 cases) | unit | host | Nt; dt e_rel | exact; ≤ 1e-15 | exact; 1e-15 | pass |
| T4 κ | unit | host | e_inf | < 1e-15 | 1e-15 | pass |
| T5 staggered derivative of a sine | unit | numpy / mlx | e_rel | 4.5e-14 / 2.8e-6 | 1e-12 / 1e-5 | pass |
| T6 FFT order, Nyquist term | unit | host | exact (multiplier); rtol (k vector) | 0; 2.1e-16 | 0; 1e-15 | pass |
| T7 PML profiles vs `getPML` | unit | host | e_inf | 1.1e-16 | 1e-14 | pass |
| T8 `smooth` vs k-Wave | unit | host | e_inf | 6.1e-16 | 1e-12 | pass |
| T9 sensor order | unit | numpy / mlx | exact | 0 | 0 | pass |
| T10 k-space exactness, 200 steps | unit (analytical) | numpy / mlx | e_inf | 3.5e-14 / 4.0e-5 | 1e-10 / 1e-3 | pass |
| Input checks (`/ship` 2–4), 9 tests | unit | numpy | error raised / result unchanged | — | — | pass |
| T11 mlx vs numpy, C1a | unit | mlx | e_inf p / p_final | 2.4e-6 / 1.6e-4 | 1e-3 | pass |
| V1 C1a | validation | numpy vs double | e_inf p / p_final | 1.2e-15 / 3.4e-13 | 1e-6 | pass |
| V1 C1b | validation | numpy vs double | e_inf p / p_final | 1.7e-15 / 2.6e-13 | 1e-6 | pass |
| V1 C1c | validation | numpy vs double | e_inf p / p_final | 4.0e-15 / 4.2e-13 | 1e-6 | pass |
| V1 C1a | validation | mlx vs single | e_inf p / p_final | 2.0e-6 / 1.7e-4 | 1e-3 | pass |
| V1 C1b | validation | mlx vs single | e_inf p / p_final | 3.3e-6 / 1.6e-4 | 1e-3 | pass |
| V1 C1c | validation | mlx vs single | e_inf p / p_final | 1.8e-6 / 2.9e-4 | 1e-3 | pass |
| V2 C2 small / large | validation | numpy vs double | e_inf | 2.5e-15 / 2.2e-15 | 1e-6 | pass |
| V2 C2 small / large | validation | mlx vs single | e_inf | 5.9e-6 / 5.6e-6 | 1e-3 | pass |
| V2 C2 reflection R | validation | numpy | \|R − R_kWave\| | < 0.01 dB (R = −124.9 … −132.2 dB) | 0.1 dB | pass |
| V2 C2 reflection R | validation | mlx | max R | −104.5 dB | < −90 dB (D2) | pass |

`p_final` errors are larger than `p` errors because `p_final` is normalised by its own maximum, which is small at the end of the run (≈ 5e-4 Pa for a 1 Pa source: the 2D wake left after the wavefront has entered the PML).

### Benchmarks
None planned (Phase 4). Indication from the example (C1a, 128 × 128, 604 steps, including set-up): numpy 0.38 s, mlx 0.20 s.

### `/ship` review: findings and how they were handled
`/ship` (review only, `/code-review high origin/main...HEAD`), 2026-12-08. 8 findings, all minor; none affects the numerical scheme. Decisions by Romain (D5).

| # | Finding | Handling |
|---|---|---|
| 1 | example one grid point off C1a (1-based MATLAB indices used as 0-based) | fixed, f57aa9a |
| 2 | `sensor.record = 'p_final'` split into characters | fixed by TDD, 1c36b3f |
| 3 | `sound_speed_ref = 'max'/'min'/'mean'` rejected | supported as in k-Wave, TDD, 1c36b3f |
| 4 | PML thicker than half the grid (or negative) accepted silently | `ValueError`, TDD, 1c36b3f |
| 5 | `makeTime` extra step not reproduced | not changed: the scenario given (t_end exact multiple of dt) gives floor = ceil, so k-Wave adds no step either; deviation already in §3 |
| 6 | `sensor.record` retyped in the tests instead of read from the reference files | saved by `ref_C1.m`/`ref_C2.m`; C1.h5 and C2.h5 regenerated with Romain's approval, all previous datasets bitwise identical; 8041c21 |
| 7 | `grid.py`, `sensor.py` docstrings without source paper | fixed, f57aa9a |
| 8 | `ref_C2.m` and the plan said 5 points between sensors and PML, actual distance 6 | text fixed, 8041c21, f57aa9a |

### Deviations from the plan
- T6: the auxiliary check of the wavenumber vector against `2π·fftfreq` uses `rtol = 1e-15` instead of exact equality (1 ulp difference); approved by Romain on 2026-12-08 (§3).
- T2: the plan listed a `(64, 1)` shape; it is run as a 2D grid with `Ny = 1` (no 1D `KGrid`).
- V1, V2: no red step on the implementation side; the solver was written for T10 and passed the k-Wave comparisons at once. The red step of these tests was the generation of the reference files.
- V2: R compared with k-Wave for numpy only; for mlx a threshold R < −90 dB (D2).

### Open questions for Romain
- Questions 1–4 of the first version of this report are answered (§3, D1–D6). None open.

### Proposed next phase
Phase 2 — sources/sensors and heterogeneous media (C3, C4):
1. Heterogeneous `sound_speed`, `density`: `rho0` interpolated on the staggered grids (k-Wave `interpn` linear, edge handling), `c_ref = max(c0)`, optional smoothing of `c0`/`rho0`.
2. Time-varying pressure source `source.p`, `p_mask`, `p_mode = 'additive'` (κ-type source correction `cos(c_ref k dt/2)`, scaling `2 dt c0/(N dx)`, to be read in `kspaceFirstOrder_scaleSourceTerms.m`), `'additive-no-correction'`, `'dirichlet'`; one signal for all points or one per point.
3. Sensor: `u` (staggered and non-staggered), `p_max`, `p_rms`, `record_start_index`.
4. Validation C3 (tone burst, line source, additive and dirichlet) and C4 (two layers: R/T coefficients analytical and vs k-Wave).
5. Harder PML case (D2 option C, D4): broadband pulse, grazing incidence, PML thickness and alpha sweep; both backends asserted.
