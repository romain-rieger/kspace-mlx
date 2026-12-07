# Phase 0 — Scaffolding

Status: bilan approved (2026-12-07); squash-merged into `main`, tag `phase-0`; not pushed yet
Branch: `phase-0-scaffolding`

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- None planned. The phase is plain Python packaging and unit tests; no installed skill adds value here.
- End of phase: `/ship` (review only). `/ship` can only be started by Romain typing it; Claude stops before it and asks for it.

### Scope
- In scope:
  - virtual environment `.venv/` (Python 3.11) and dependencies;
  - packaging (`pyproject.toml`, package `kspace_mlx`, editable install);
  - backend layer `kspace_mlx/backend.py`: numpy / mlx namespace, dtype policy, FFT wrappers, host↔device conversion, `eval`/sync;
  - verification of every MLX FFT call needed later (`fft`, `ifft`, `fftn`, `ifftn`, `rfft`, `irfft`, `rfftn`, `irfftn`, along chosen axes) on the GPU against `numpy.fft`;
  - pytest configuration and markers (`validation`, `gpu`);
  - `docs/progress/`, empty `tests/reference/`, `matlab/`, `benchmarks/`, `examples/`;
  - CI question (shared runners on the PMCS2I GitLab).
- Out of scope: any physics (grid, operators, PML, sources, solver), k-Wave reference runs, benchmarks, LICENSE (open question).

### Tasks (in order)
1. Commit this plan.
2. Create `.venv` with `/opt/homebrew/bin/python3.11`, install `mlx numpy scipy h5py matplotlib pytest`; check `mx.default_device()` is the GPU.
3. `pyproject.toml` (setuptools, editable install, pytest config: markers, default `-m "not validation"`), `tests/conftest.py` (backend fixture parametrised over numpy and mlx; mlx cases marked `gpu` and skipped when mlx is not importable).
4. TDD: `backend.py` — backend selection and dtype policy (T1, T2).
5. TDD: host↔device conversion and `eval` (T3).
6. TDD: FFT wrappers vs `numpy.fft`, both backends, all transforms, axes and sizes listed below (T4–T7).
7. TDD: spectral derivative of a band-limited sine through the wrappers (T8) — end-to-end check of the FFT + complex multiply path at the dtype tolerance.
8. TDD: explicit GPU-device check for MLX FFTs (T9).
9. CI decision (see §3), update `CLAUDE.md` command table if commands change.
10. Phase report; stop and ask Romain to run `/ship`.

### Tests

FFT sizes used in T4–T7 (2D arrays, shape `(Nx, Ny)`): `(64, 64)`, `(96, 80)`, `(100, 54)`, `(127, 131)` (primes), `(256, 250)`. Axes: `0`, `1`, `(0, 1)`.
Relative error metric: `e_rel = max|a − a_ref| / max|a_ref|`, reference = `numpy.fft` in float64/complex128.

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| T1 | `get_backend(name)` returns the named backend; unknown name raises `ValueError` | unit | — | exact | — | numpy, mlx |
| T2 | dtype policy: real/complex dtypes | unit | numpy: float64/complex128; mlx: float32/complex64 | exact | — | numpy, mlx |
| T3 | `asarray` → `to_numpy` round trip, dtype cast to policy, `eval` returns evaluated arrays | unit | input array | e_rel | 0 (numpy), 1e-7 rel. (float32 cast) | numpy, mlx |
| T4 | `fft` / `ifft` along axis 0 and 1, complex input | unit | `numpy.fft` | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| T5 | `fftn` / `ifftn` over axes `(0,1)`, `(0,)`, `(1,)` | unit | `numpy.fft` | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| T6 | `rfft` / `irfft` along axis 0 and 1 (even and odd lengths, `n` given) | unit | `numpy.fft` | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| T7 | `rfftn` / `irfftn` over `(0,1)` with explicit `s` (odd sizes) | unit | `numpy.fft` | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| T8 | spectral derivative of `sin(2π m x / L)` via `ifft(i k fft(f))` along each axis | unit | analytical `(2π m / L) cos(2π m x / L)` | e_rel | 1e-12 / 1e-5 | numpy, mlx |
| T9 | MLX FFT runs on the GPU stream (`mx.default_device() == mx.gpu`, explicit `stream=mx.gpu`) | unit | — | no error, result = T4 | 1e-5 | mlx |

Tolerances 1e-12 (float64) and 1e-5 (float32) are those of `CLAUDE.md` ("TDD cycle").

### Physical assumptions and k-Wave conventions relied upon
- Array axis order follows k-Wave: axis 0 = x, axis 1 = y (`CLAUDE.md`, ground rule 5). The FFT wrappers take explicit axes so that later operators never rely on a default axis.
- No fftshift in the backend: wavenumber ordering is the `numpy.fft.fftfreq` ordering; the shift convention for operators is settled in Phase 1 (`docs/formulation.md` §2).
- numpy backend = float64 reference; mlx backend = float32/complex64 (`CLAUDE.md`, ground rule 3).

## 2. TDD log

Commit hashes below refer to the local branch `phase-0-scaffolding`. The branch was squash-merged into `main` as one commit (Romain's decision), so these hashes do not appear in the published history.

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-07 | Environment: `.venv` (Python 3.11.18), mlx 0.32.5, numpy 2.4.6, scipy 1.17.1, h5py 3.16.0, matplotlib 3.11.2, pytest 9.2.0 | — | `mx.default_device()` = `Device(gpu, 0)` | (not versioned) |
| 2026-12-07 | Package skeleton, pytest markers, backend fixture | — | 0 tests collected | a9cf53e |
| 2026-12-07 | T1–T3 `test_backend.py` (11 cases) | `NotImplementedError` from stub `get_backend` | 11 passed; float32 round trip ≤ 2⁻²⁴ | 743df69 |
| 2026-12-07 | T4–T7 `test_fft.py` (80 cases) | `AttributeError: ... no attribute 'fft'` (wrappers missing) | max e_rel numpy 0, mlx 7.5e-7 (tol 1e-5) | 473d037 |
| 2026-12-07 | T9 `test_mlx_fft_runs_on_gpu` | no red: checks MLX itself, not project code | e_rel < 1e-5 on (127,131), `stream=mx.gpu` | 473d037 |
| 2026-12-07 | T8 `test_spectral_derivative.py` (8 cases) | no red: verification of the wrappers committed in 473d037 | max e_rel numpy 2.3e-14, mlx 3.0e-6 | ea94b1b |
| 2026-12-07 | T3b `test_asarray_preserves_bool_and_int`, `test_asarray_keeps_backend_array_with_policy_dtype` | bool mask returned as float64 / float32 | 104 passed | aaee6c0 |
| 2026-12-07 | `conftest.py`: `HAS_MLX` imports `mlx.core` (refactor) | — | 104 passed | 79a1ee9 |

## 3. Decisions taken during the phase
- **Python 3.11** (`/opt/homebrew/bin/python3.11`) for the venv: lowest version allowed by `CLAUDE.md`, MLX wheels available. Python 3.15 is also installed but not used.
- **Interpreter call:** Romain's zsh profile aliases `python` to Spyder's interpreter, which shadows the venv. Commands use `python3`, `pytest` or `.venv/bin/python`. Recorded in `CLAUDE.md` (Environment).
- **Packaging:** `pyproject.toml` (setuptools), editable install `pip install -e ".[dev]"`. `mlx` is a dependency only on `darwin`/`arm64`, so the numpy backend installs on Linux.
- **pytest selection:** `addopts = -m 'not validation'`, so `pytest -q` is the fast suite and `pytest -m validation` overrides it. The `mlx` case of the backend fixture carries the `gpu` marker and is skipped when MLX is absent.
- **Backend API:** a `Backend` object with `xp`, `real_dtype`, `complex_dtype`, `asarray`, `to_numpy`, `eval`, and FFT wrappers that require explicit axes (`n`/`s` required for inverse real transforms). No fftshift. The cast to float32 is done on the host, because MLX refuses float64 on the GPU (`ValueError: float64 is not supported on the GPU`, checked).
- **CI:** no `.gitlab-ci.yml`. Evidence: the public projects of `gitlab.pmcs2i.ec-lyon.fr` with pipelines show jobs failing with `stuck_pending_no_matching_runners` (e.g. a pipeline of 2026-11-19); the only successful job ran on a project-specific runner (`is_shared = false`). A CI file would only produce pending pipelines.
- **Tests T8 and T9 had no red step:** they verify MLX and code already committed. Recorded in the log.

## 4. Phase report (bilan)

### Built
- `kspace_mlx/backend.py`: `get_backend("numpy" | "mlx")`, classes `NumpyBackend` (float64/complex128) and `MlxBackend` (float32/complex64); `asarray`, `to_numpy`, `eval`; FFT wrappers `fft`, `ifft`, `fftn`, `ifftn`, `rfft`, `irfft`, `rfftn`, `irfftn` with explicit axes.
- `pyproject.toml`, `README.md` (development install only), `tests/conftest.py` (backend fixture), pytest markers `validation` and `gpu`.
- Empty folders `tests/reference/`, `matlab/`, `benchmarks/`, `examples/` (`.gitkeep`).
- `CLAUDE.md`: install command, `python` alias pitfall, k-Wave version, CI decision.

### Test results

`pytest -q`: 100 passed (49 numpy, 50 mlx/gpu, 1 backend-independent). `pytest -m validation`: 0 tests (none yet).

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| T1 `get_backend` | unit | numpy, mlx | exact | — | — | pass |
| T2 dtype policy | unit | numpy, mlx | exact | — | — | pass |
| T3 round trip | unit | numpy | e_rel | 0 | 0 | pass |
| T3 round trip | unit | mlx | e_rel | ≤ 2⁻²⁴ | 2⁻²⁴ (√2·2⁻²⁴ complex) | pass |
| T4 `fft`/`ifft` | unit | numpy / mlx | e_rel | 0 / 5.2e-7 | 1e-12 / 1e-5 | pass |
| T5 `fftn`/`ifftn` | unit | numpy / mlx | e_rel | 0 / 7.5e-7 | 1e-12 / 1e-5 | pass |
| T6 `rfft`/`irfft` | unit | numpy / mlx | e_rel | 0 / 5.0e-7 | 1e-12 / 1e-5 | pass |
| T7 `rfftn`/`irfftn` | unit | numpy / mlx | e_rel | 0 / 6.8e-7 | 1e-12 / 1e-5 | pass |
| T8 spectral derivative | unit | numpy / mlx | e_rel | 2.3e-14 / 3.0e-6 | 1e-12 / 1e-5 | pass |
| T9 FFT on GPU stream | unit | mlx | e_rel | < 1e-5 | 1e-5 | pass |

MLX FFTs work on the GPU for every size tested, including primes (127, 131) and non-smooth sizes (100, 54, 250).

### Benchmarks
- None (Phase 4).

### Measurement outside the tests: float32 spectral derivative vs N
Same case as T8 (m = 5 periods, one axis), MLX backend:

| N | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|
| e_rel | 4.5e-7 | 7.7e-7 | 1.8e-6 | 4.0e-6 | 1.4e-5 | 2.9e-5 | 4.4e-5 |

The error grows roughly like N/m: float32 rounding noise is spread over all wavenumbers, and the derivative weights it by k up to π/Δx, whereas the signal sits at k₀ = 2πm/L. Ratio k_max/k₀ = N/(2m). The 1e-5 tolerance of `CLAUDE.md` holds only for N ≲ 512 at m = 5. Consequence for Phase 1: see open question 3.

Sweep after the `/ship` review (every N from 16 to 256, MLX): the error also depends on the factorisation of N (prime or badly factored N are 2–3 times worse at equal N/m).

| Condition on the test function | Worst e_rel | Where | Within 1e-5 |
|---|---|---|---|
| N ≤ 256 only (m = 1) | 1.07e-5 | N = 256, m = 1 | no |
| m ≥ 2 | 1.98e-5 | N = 199, m = 2 | no (32 sizes fail, incl. N = 245 = 5·7²) |
| m ≥ 3 | 1.27e-5 | N = 251, m = 3 | no |
| m ≥ 4, or N/(2m) ≤ 32 | 9.98e-6 | N = 199, m = 4 | no margin |
| N/(2m) ≤ 16 | 6.0e-6 | N = 199, m = 7 | yes, margin ×1.7 |

Rule chosen by Romain: N ≤ 256 and N/(2m) ≤ 16 with tolerance 1e-5 (`CLAUDE.md`, Open questions → Tolerances).

### `/ship` review: findings and how they were handled
`/ship` (review only, `/code-review high main...HEAD`), run by Romain on 2026-12-07. 9 findings, each checked against the code; decisions by Romain.

| # | Finding | Handling |
|---|---|---|
| 1 | float32 rule "N ≤ 256" insufficient (N = 256, m = 1: 1.07e-5) | confirmed; sweep above; rule N ≤ 256 and N/(2m) ≤ 16 in `CLAUDE.md` |
| 2 | T3 tolerance differs from the plan, not reported | listed under "Deviations from the plan" |
| 3 | `python benchmarks/run.py` in `CLAUDE.md` would use Spyder's interpreter | changed to `python3`; the venv and Romain's `python` alias are unchanged |
| 4 | bilan: copyright "see below" with nothing below; licence "still open" | answers updated; copyright holder added as open question |
| 5 | "(working name)" left in `README.md` and `CLAUDE.md` | removed |
| 6 | `DEMARRAGE_fr.md` (personal notes) tracked in a public repo | untracked and added to `.gitignore`; see open question on history |
| 7 | `asarray` cast masks/indices to float and copied MLX arrays through the host | fixed by TDD (T3b), aaee6c0 |
| 8 | `HAS_MLX` only checked that the package exists | `conftest.py` now imports `mlx.core` (79a1ee9) |
| 9 | French titles of `DEMARRAGE_fr.md` vs Romain's writing rules | not applicable (rules target courses and reports); no change |

### Deviations from the plan
- T3 tolerance: the plan says `1e-7` relative for the float32 cast; the test uses `2⁻²⁴` ≈ 5.96e-8 (real) and `√2·2⁻²⁴` (complex), the bound of a single round-to-nearest float32 cast. Stricter than planned. Confirmed by Romain (2026-12-07).
- T3b added after the `/ship` review (bool/int dtypes kept, no host copy of backend arrays).
- T8 and T9 had no red step (see §3).

### Answers from Romain (2026-12-07)
1. `/ship`: Romain runs it after the points below are handled.
2. Environment: `KWAVE_PATH` and the MATLAB `PATH` moved to `~/.zshenv` by Romain. `CLAUDE.md`, `INSTALL_macOS_fr.md` updated (f00c667). Takes effect when Claude Code is restarted (before Phase 1).
3. float32 tolerance: option A — keep `1e-5` with N ≤ 256 in unit tests of spectral operators. Refined after the `/ship` review: N ≤ 256 and N/(2m) ≤ 16. Recorded in `CLAUDE.md` (Open questions → Tolerances). T8 (N ≤ 127, m = 5, N/(2m) ≤ 12.7) complies.
4. Empty file `claude` removed (50391ee).
5. Licence: MIT. `LICENSE`, `pyproject.toml` licence metadata, README (see the licence commit). Copyright line: "Copyright (c) 2026 École Centrale de Lyon" (Romain, answer A).
- Project name settled: kspace-mlx; remote `rrieger/kspace-mlx` written in `CLAUDE.md`.
- `DEMARRAGE_fr.md` (Romain's personal notes) checked and corrected (f00c667), then untracked and ignored after the `/ship` review (finding 6).

### Open questions for Romain (initial list, answered above)
1. `/ship`: type `/ship` at the Claude Code prompt on branch `phase-0-scaffolding`. Claude then processes its findings with the TDD cycle and completes this section.
2. Environment for Phase 1 (blocking for the k-Wave references): in Claude Code's shell, `matlab` is not on the `PATH` and `KWAVE_PATH` is empty, because a non-interactive zsh does not read `~/.zshrc`. Proposed fix: move the two `export` lines to `~/.zshenv`.
3. float32 unit-test tolerance for spectral operators: keep 1e-5 with N ≤ 256 in unit tests, or define a tolerance that scales with N (e.g. `C · N · eps32`)? This also bears on the mlx-vs-k-Wave-single validation tolerance (1e-3, provisional).
4. The repository contains an empty tracked file `claude` at the root (committed in 9c7b2ef, probably by accident). Delete it in Phase 1?
5. Licence (MIT or LGPL-3.0): answered — MIT.

### Open questions for Romain (current)
Answers (2026-12-07): A. copyright holder École Centrale de Lyon (`LICENSE` updated). B. squash-merge the phase branch into `main`. C. T3 tolerance confirmed. D. `INSTALL_macOS_fr.md` excluded (untracked, `.gitignore`), with no trace in the published history either.

`INSTALL_macOS_fr.md` was also in the two initial commits of `main`. With Romain's explicit go-ahead (2026-12-07), these unpushed commits were rewritten without the file (`git filter-branch --index-filter`); the previous state is kept in the local branch `backup-main-before-rewrite` (never pushed).

### Proposed next phase
Phase 1 — 2D Cartesian, linear, lossless, homogeneous (C1, C2):
1. `grid.py`: `KGrid` (N, d, k vectors, |k|, `makeTime` with CFL) — unit tests vs k-Wave `kWaveGrid` values (small MATLAB check).
2. `operators.py`: κ, staggered shift operators `i k κ e^{±i k Δ/2}`; unit tests on band-limited functions; settle the Nyquist treatment for even N against k-Wave.
3. `pml.py`: split-field PML profiles (`PMLSize`, `PMLAlpha`, `PMLInside`), checked against k-Wave values.
4. `source.py` (p0 with smoothing), `sensor.py` (binary mask, column-major order), `solver2d.py`.
5. `io_kwave.py` + `matlab/ref_C1.m`, `ref_C2.m`; validation C1 (both DataCast), C2 (reflection level in dB).

