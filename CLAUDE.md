# CLAUDE.md — kspace-mlx

## Purpose

GPU-accelerated k-space pseudospectral acoustic solver for Apple Silicon (Metal, through Apple's MLX framework), reproducing the numerical formulation of k-Wave (Treeby & Cox).

- **End target:** an axisymmetric solver equivalent to k-Wave `kspaceFirstOrderAS`, used to simulate the pressure field of a planar ultrasound transducer in water and compare it with hydrophone maps and radiation-force-balance measurements.
- **Starting point:** a 2D Cartesian solver equivalent to `kspaceFirstOrder2D`.
- **Distribution:** public Git repository on the ECL PMCS2I GitLab forge (`https://gitlab.pmcs2i.ec-lyon.fr/rrieger`), for the ultrasound / k-Wave community.

**How we work:** test-driven development, one phase at a time, fully autonomous within a phase, with a report (bilan) at its end. Skills: `/ship` reviews each phase at its end. See "Development workflow" below: it governs every task.

Detailed equations: `docs/formulation.md`. Read it before touching `operators.py`, `pml.py`, `source.py` or any solver.

## Working with Romain

- Talk to Romain in **French** (tutoiement). Code, comments, docstrings, commit messages and repository docs are in **English** (public repo).
- Romain is a mechanics researcher (solid mechanics, biomechanics, ultrasound). Expert level: no basic tutorials. Justify numerical choices with equations and references.
- Choices that affect the physics, the accuracy or the public API must rest on `docs/formulation.md`, on this file, or on a test that settles them. Record each such choice in the phase file and list it in the bilan. A choice that none of these can settle is a reason to stop (see "When to stop during a phase").
- Never state that something is validated without running the corresponding test and showing the numbers.
- When asking Romain to run a command himself, say explicitly where to run it: macOS Terminal (prompt `user@host … %`), MATLAB Command Window (prompt `>>`, MATLAB code only, never shell commands), or the Claude Code prompt (`❯`). The default place for shell commands is the macOS Terminal. Pre-fill every value already known (paths, names, branch names…) so that the commands can be copy-pasted as they are.
- When unsure about a k-Wave convention, say so and propose a test that settles it instead of guessing.

## Development workflow (TDD, phase by phase)

### Autonomy level

Mode: **phase-level autonomy**. Romain is not consulted during a phase. He is consulted once, at its end.

1. **Phase plan (written, not submitted).** Before writing any code for a phase, write `docs/progress/phase-<n>.md` from `docs/progress/TEMPLATE.md`. The file contains:
   - the tasks, in order;
   - every test to be written: unit tests (with their analytical reference) and validation tests (with the k-Wave case or analytical solution);
   - the metric and the tolerance of each test;
   - the physical assumptions and k-Wave conventions the phase relies on.

   Commit it as the first commit of the phase branch, then start working **without waiting**. Romain may read it at any time.
2. **Autonomous execution.** Work through the whole phase without asking for confirmation: TDD cycles, local commits, refactoring, documentation. Stop only in the cases listed below.
3. **End of phase.** Run `/ship` (see below), handle its findings with the TDD cycle, then present the bilan (format below) and wait. Nothing is pushed before Romain approves the bilan.

### When to stop during a phase

Stop and report to Romain, instead of working around the problem, when:

- a test cannot pass without changing a tolerance, reference, metric or physical assumption already written in this file or in the phase plan;
- a k-Wave convention is ambiguous and no test can settle it;
- a change would touch the public API, or a module outside the phase scope;
- an operation would delete data or rewrite git history.

**Never** relax a tolerance, regenerate or edit a reference file, mark a test `skip`/`xfail`, or modify a test written earlier in order to make it pass.

Exception (Romain, 2026-12-09, after Phase 4): a reference **not yet committed** may be regenerated so that its recorded outputs stay above the float32 floor (an output decayed to about 1e-5 of the field maximum is not a meaningful validation quantity). Record the regeneration and its reason in §3 of `docs/progress/phase-<n>.md`. Committed references are never regenerated without asking.

Tolerances: validation tests use those of the "Validation protocol" section. A tolerance that this file does not define yet may be set in the phase plan, but it must be flagged "to be confirmed by Romain" in the bilan.

### TDD cycle (every task)

1. **Red.** Write the test. Run it. Check that it fails *for the expected reason* (not an import error or a typo). For a validation test, the red step starts by generating the k-Wave reference (`matlab -batch …`) and saving it in `tests/reference/`.
2. **Green.** Write the minimal implementation that makes the test pass. Run that test, then the whole fast suite (`pytest -q`).
3. **Refactor.** Clean up without changing behaviour. Re-run the fast suite on both backends.
4. **Commit.** One local commit per green cycle (test + implementation together), Conventional Commits style: `feat:`, `fix:`, `test:`, `refactor:`, `docs:`, `perf:`, `chore:`. The message names the test(s) involved.
5. **Log.** Append one line to `docs/progress/phase-<n>.md`: test → result (key number) → commit hash.

Tolerances for numerical unit tests are set relative to the dtype: about `1e-12` (float64) and `1e-5` (float32) for operations that are exact in exact arithmetic (e.g. the spectral derivative of a band-limited sine). Validation tolerances: see "Validation protocol" and the phase plan.

### Phase report (bilan) format

- What was built: modules, public functions, examples.
- Test table: name | type (unit / validation) | backend | metric | value | tolerance | status.
- Benchmarks, if the phase includes any.
- Deviations from the plan, and decisions taken during the phase, with their reasons.
- Open questions for Romain.
- Proposed plan outline for the next phase.

### Git and publication

- Remote: `https://gitlab.pmcs2i.ec-lyon.fr/rrieger/kspace-mlx` (GitLab, **public** project; git remote `origin` = `git@gitlab.pmcs2i.ec-lyon.fr:rrieger/kspace-mlx.git`). Use `git` and, when needed, `glab` (GitLab CLI). GitLab has *merge requests*, not pull requests. Never use `gh` (GitHub CLI).
- One branch per phase: `phase-<n>-<slug>`, created from `main`.
- During a phase: commit locally as often as the TDD cycle requires. **No push.**
- After Romain approves the report: squash-merge the phase branch into `main`, tag `phase-<n>`, push `main`, the tag **and the phase branch** (decided by Romain, 2026-12-09, from Phase 3 on: the commit hashes of the TDD log in `docs/progress/phase-<n>.md` must resolve on the public project). Before pushing the phase branch, check that none of its commits holds personal data or paths. Ask for confirmation before the push itself.
- Exception: `phase-2-sources-sensors` stays local (commit f633a72 holds a personal path); its TDD log hashes do not resolve publicly.
- Never force-push. Never rewrite history that has been pushed.
- Everything pushed is public (rule revised by Romain, 2026-12-09). **Forbidden:** personal data and credentials, personal paths (use environment variables such as `KWAVE_PATH`). **Allowed:** simulation parameters, geometry and material properties, including those of Romain's real case (they give the work a concrete context). **Unpublished raw measurements** (hydrophone maps, radiation-force-balance results and anything derived directly from them): only after publication or explicit agreement of Romain. Agreement given (Romain, 2026-12-18, Phase 6a review): the radiation-force-balance table (peak-to-peak voltage → acoustic power, `examples/sylgard_absorber/case.py`) and the values derived from it in the repository (operating-point powers, piston velocity amplitude u0, `tests/reference/P6_*.h5`) are public. Personal paths and unpublished measurements live in `CLAUDE.local.md` (not tracked).

### Skills

**Choosing skills.** Pick the installed skills that fit each task yourself; do not run `/skill-workflow` on your own. Romain runs `/skill-workflow` himself at key moments (e.g. before Phase 4 and Phase 5) to look for new skills. Never install a skill or plugin during a phase: if one would help, recommend it in the bilan. Record in the phase file which skills were used and for which tasks.

**`/ship`: at the end of every phase.**

`/ship` is built into Claude Code. Run it before the bilan, on the phase branch.
- Before running it, check `git status`: `/ship` commits **all** modified and new files. Nothing unrelated to the phase may be left in the working tree.
- `/ship` is designed for GitHub: it pushes the branch and opens a pull request with `gh`. Without a GitHub project, it reviews the code but does not open a pull request. This repository is on GitLab, so here `/ship` is used for its **review**: process every review finding with the TDD cycle (or justify in the bilan why a finding is not addressed).
- Never add a GitHub remote, and never let `/ship` push anywhere, unless Romain decides otherwise.
- `/ship`'s checks come on top of the validation protocol, never in place of it.
- If an instruction of a skill conflicts with this file, follow this file and say so in the bilan.

## Ground rules

1. **Validation first.** Every feature has a reference: an analytical solution where one exists, otherwise a k-Wave MATLAB run with identical inputs. A feature is not done until its validation test passes.
2. **No copying of k-Wave source code.** k-Wave is LGPL-3.0. Re-implement from the published papers and the k-Wave manual, and cite them. Reading k-Wave code to understand a convention is fine; transcribing it is not. (This repository is MIT-licensed: see `LICENSE`.)
3. **Two backends, one algorithm.** `numpy` (float64, CPU) is the reference for numerical correctness. `mlx` (float32 / complex64, GPU) is for performance. Both run the same code path through a thin backend layer (`backend.py`). Any difference between the backends must be explainable by precision alone.
4. **SI units internally.** Convert units (dB/(MHz^y cm), mm, kPa…) only at input/output boundaries.
5. **k-Wave naming for user-facing objects** (`kgrid`, `medium`, `source`, `sensor`; fields `sound_speed`, `density`, `alpha_coeff`, `alpha_power`, `BonA`, `p0`, `p_mask`, `p`, `p_mode`, `mask`, `record`…), so that k-Wave users can port their scripts easily. Index order follows k-Wave: first array axis = x (axial direction in the axisymmetric case), second = y (radial direction in the axisymmetric case).
6. **Small, reviewable commits.** Generated data is not committed, except small reference files (< 5 MB each) in `tests/reference/`.

## Environment

- macOS, Apple Silicon (MacBook Pro M5, 32 GB unified memory).
- Claude Code is launched from the **macOS Terminal**, in the repo root (`cd ~/Recherches/kspace-mlx && claude`). git and all shell tools come from that environment.
- Python ≥ 3.11, virtual environment `.venv/` at the repo root. Activate before running anything: `source .venv/bin/activate`. In Romain's shell, `python` is an alias to Spyder's interpreter and shadows the venv: call `python3`, `.venv/bin/python` or `pytest`, never bare `python`.
- Core dependencies: `mlx`, `numpy`, `scipy`, `h5py`, `matplotlib`, `pytest`.
- MATLAB + k-Wave installed locally. The k-Wave toolbox folder (the one containing `kspaceFirstOrder2D.m`) is given by the environment variable `KWAVE_PATH`, set in `~/.zshenv` (with the MATLAB `bin` folder on `PATH`), never written in the repository. `~/.zshenv` is read by every zsh, including the non-interactive shells of Claude Code; `~/.zshrc` is not. In MATLAB scripts: `addpath(genpath(getenv('KWAVE_PATH')))`. If `KWAVE_PATH` is empty, stop and tell Romain.
- MATLAB access:
  - short checks: MATLAB MCP server tools (e.g. `evaluate_matlab_code`);
  - reference runs (long): `matlab -batch "..."` in a background shell, not the shared interactive MATLAB session (a busy session freezes the MATLAB terminal).

## Commands

| Task | Command |
|---|---|
| Create venv + install (once) | `/opt/homebrew/bin/python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"` |
| Fast tests | `pytest -q` |
| Validation vs k-Wave references | `pytest -m validation` |
| GPU-only tests | `pytest -m gpu` |
| Generate one k-Wave reference | `matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_<case>"` |
| Benchmarks | `python3 benchmarks/run.py --case <name>` |
| Export a benchmark case for k-Wave | `python3 benchmarks/run.py --case <name> --export benchmarks/results/<name>.h5 --steps 300` |
| k-Wave timing of an exported case | `matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; bench_as('../benchmarks/results/<name>.h5', [100 300], '../benchmarks/results/kwave_<name>.csv')"` |
| Same, plus the k-Wave C++ binary (folder of `kspaceFirstOrder-OMP` in `KWAVE_CPP_BIN`) | `matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; bench_as('../benchmarks/results/<name>.h5', [100 300], '../benchmarks/results/kwave_<name>_cpp.csv', getenv('KWAVE_CPP_BIN'))"` |
| Export a production case for k-Wave | `python3 -m examples.sylgard_absorber.export --case P20_a2_plan --dx 0.3e-3 --out <inputs>.h5` (options `--record`, `--t-end`, `--preset romain_2026_12`) |
| k-Wave reference of a production case | `matlab -batch "addpath(genpath(getenv('KWAVE_PATH'))); cd matlab; ref_P6('<inputs>.h5', '../tests/reference/P6_<case>.h5')"` |
| Grid convergence of the production case | `python3 -m examples.sylgard_absorber.convergence --dx 0.1e-3 0.05e-3` |

(Update this table as soon as a command changes.)

## Repository layout (target)

```
kspace_mlx/
  backend.py      # numpy/mlx namespace, FFT wrappers, eval/sync, dtype policy
  grid.py         # KGrid: N, d, k vectors, k magnitude, dt/Nt (makeTime, CFL)
  medium.py       # sound_speed, density, absorption, BonA; staggered-grid density
  operators.py    # kappa, staggered spectral gradient/divergence
  pml.py          # split-field PML coefficients
  source.py       # p0, time-varying p/u sources: additive, additive-no-correction, dirichlet
  sensor.py       # masks, recorded quantities, preallocated buffers
  solver2d.py     # kspaceFirstOrder2D equivalent
  solver_as.py    # later: kspaceFirstOrderAS equivalent
  io_kwave.py     # read k-Wave inputs/outputs (.mat v7.3 = HDF5, k-Wave HDF5 format)
matlab/           # one k-Wave reference script per validation case: ref_<case>.m
tests/
  reference/      # small .h5 reference files produced by matlab/ref_<case>.m
benchmarks/
docs/formulation.md
docs/progress/    # phase-<n>.md: plan, TDD log, bilan
examples/
```

## MLX specifics and pitfalls

- **Lazy evaluation.** MLX builds a graph and only computes it on `mx.eval`. Call `mx.eval(...)` on the updated state at every time step (or compile the step function with `mx.compile`). Otherwise the graph grows without bound.
- **Precision.** On the GPU, MLX computes in float32 / complex64. Use the numpy backend for float64 reference runs.
- **FFT coverage.** At the start of Phase 0, check every FFT call used (`mx.fft.fftn`, `ifftn`, `rfftn`, `irfftn` along chosen axes) on the GPU, with unit tests against `numpy.fft`. Do not assume support: verify it.
- **Precompute operators.** Build all k-space operators (shift factors, kappa, PML coefficients, absorption operators) once as device arrays. No host↔device conversion inside the time loop.
- **Sensors.** Write into preallocated arrays. Convert to numpy only after the time loop.
- **Grid sizes.** Prefer FFT-friendly sizes (small prime factors, as k-Wave's `checkFactors` does). Report the timing impact in benchmarks.

## Validation protocol

For each case `<case>`:

1. `matlab/ref_<case>.m` builds the case in k-Wave and saves **all inputs** (grid, medium, source, sensor, dt, Nt, PML settings, flags) **and** the recorded sensor data to `tests/reference/<case>.h5`. Run it twice: `DataCast='off'` (double) and `DataCast='single'`.
2. The Python test rebuilds the case **from the saved inputs** (no retyped parameters) and runs both backends.
3. Metrics, per sensor point and globally:
   - `e_inf = max|p − p_ref| / max|p_ref|`
   - `e_2 = ||p − p_ref||_2 / ||p_ref||_2`
4. Tolerances (confirmed by Romain after Phase 1, 2026-12-08; reviewed and kept after Phase 3, 2026-12-09: Phase 3 maxima 2.1e-13 numpy, 9.2e-5 mlx):
   - numpy backend vs k-Wave double: `e_inf < 1e-6`
   - mlx backend vs k-Wave single: `e_inf < 1e-3`
   - multi-step analytical tests (e.g. k-space exactness over many time steps): `1e-10` (float64), `1e-3` (float32)
5. Report the numbers in a table (in the commit message or PR description).

Validation cases (2D Cartesian unless stated):

- **C1** — homogeneous, lossless, smoothed initial pressure `p0`, a few point sensors. (Phase 1, done.)
- **C2** — PML performance: the same case on a large domain (no reflection in the time window) vs a small domain with PML; report the reflection level in dB. (Phase 1, done.)
- **C2b** — harder PML case: broadband pulse, grazing incidence (corners), sweep of PML size and alpha; both backends asserted. (Phase 2.)
- **C3** — time-varying sources: pressure (tone burst, `p_mode='additive'`, `'additive-no-correction'`, `'dirichlet'`; one signal or one signal per point), velocity (`u_mode='additive'`, `'dirichlet'`); line source representing a transducer; 2D piston vs analytical solution. (Phase 2.)
- **C4** — two-layer heterogeneous medium (water/PDMS-like c, ρ): reflection/transmission coefficients vs analytical values and vs k-Wave. (Phase 3.)
- **C4b** — strong density contrast: stability limit vs density ratio (e.g. 2, 10, 100), kspace-mlx and k-Wave. (Phase 3.)
- **C4c** — free surface as `p_mode='dirichlet'` with p = 0: R = −1, position of the reflecting plane, oblique incidence. (Phase 3.)
- **C5s** — Stokes absorption (`alpha_mode='stokes'`, y = 2): plane-wave attenuation vs analytical and vs k-Wave. (Phase 3.)
- **AS1–AS3** — axisymmetric: vs `kspaceFirstOrderAS` (double and single); on-axis pressure of a baffled piston (exact Rayleigh solution); energy conservation; generic piston + PDMS cylinder + free surface case. (Phase 4.)
- **C5** — power-law absorption: attenuation and dispersion vs analytical (Kramers–Kronig) and vs k-Wave. (Phase 7.)
- **C6** — nonlinearity (B/A). (Phase 7.)

## Roadmap

- **Phase 0 — scaffolding:** repo, venv, backend layer, MLX FFT checks, pytest markers, `docs/progress/`. CI: check whether the PMCS2I GitLab provides shared runners. If it does, add a `.gitlab-ci.yml` that runs the numpy-backend tests only (no Apple GPU on runners; the GPU is tested locally). If it does not, record that in the phase report.
- **Phase 1 — 2D Cartesian, linear, lossless, homogeneous:** C1, C2.
Revised after the Phase 1 review (2026-12-08). Rule set by Romain: no axisymmetric solver before heterogeneous media, velocity and Dirichlet pressure sources, per-point source signals and Stokes absorption are available and validated.

- **Phase 2 — sources and sensors (2D Cartesian):** precision feasibility first (k-space exactness test at the target size, about 2000 × 1000 points and 26 000 steps; k-Wave double vs single on Romain's coarse case, run locally); pressure and velocity sources (C3); sensors `u`, `u_non_staggered`, `p_max`, `p_rms`, `p_max_all`, `u_final`, intensity; C2b. May be split into 2a (sources) and 2b (sensors) if needed.
- **Phase 3 — heterogeneous media and Stokes absorption (2D):** heterogeneous `sound_speed`, `density` (ρ0 on the staggered grids), `alpha_coeff`; sharp interfaces; Dirichlet free surface; C4, C4b, C4c, C5s.
- **Phase 4 — axisymmetric solver** (see `docs/formulation.md` §5), equivalent to `kspaceFirstOrderAS` (`RadialSymmetry='WSWA-FFT'`, PML outside, all Phase 2–3 features): AS1–AS3.
- **Phase 5 — benchmarks and optimisation** on target sizes (axisymmetric, about 2000 × 250 points, 26 000 steps): `mx.compile`, run time and memory vs k-Wave MATLAB (CPU) and, if it builds on macOS and matches k-Wave MATLAB, the C++ OpenMP binary.
- **Phase 6 — production case:** Romain's transducer and sample (parameters in "Target case" below; scripts and measurements local, see `CLAUDE.local.md`): convergence (dx = 0.1, 0.05 mm), comparison with hydrophone maps and radiation-force-balance measurements, source fitted point by point on measured fields, uncertainty budget.
- **Phase 7 — community features and release:** power-law absorption (C5), nonlinearity (C6), packaging, README, examples (including a call from MATLAB through `pyenv`), `CITATION.cff`, first versioned release on the public GitLab project.

Do not start a phase before Romain has approved the previous phase report.

## Definition of done (per feature)

- Tests pass on both backends.
- Validation numbers are reported.
- The docstring references the equation (`docs/formulation.md` §…) and the source paper.
- The example is updated if the feature is user-facing.

## Open questions (fill in as they are settled)

- Project name: settled — kspace-mlx.
- Licence: settled — MIT (`LICENSE`).
- Host: settled — GitLab PMCS2I (`gitlab.pmcs2i.ec-lyon.fr/rrieger`), public project.
- Workflow: settled — TDD, full autonomy within a phase (no approval at the start), bilan at the end, push after each approved bilan; `/ship` (review) at phase end; `/skill-workflow` run by Romain himself at key moments.
- Tolerances: float32 (mlx) unit tests of spectral operators keep the `1e-5` tolerance, and their test functions must satisfy N ≤ 256 and N/(2m) ≤ 16 (m = number of periods of the test function over the grid, i.e. at least 8 periods for N = 256). Reason (Phase 0, `docs/progress/phase-0.md`): the float32 error of a spectral derivative grows with N/m and is 2–3 times larger for prime or badly factored N; worst measured value under this rule: 6.0e-6 (N = 199, m = 7). Validation tolerances: confirmed after Phase 1 (see "Validation protocol"); Phase 1 maxima: 4.2e-13 (numpy vs double), 2.9e-4 (mlx vs single).
- Target case (Romain, 2026-12-08; public since 2026-12-09): axisymmetric simulation of a planar piston transducer in water, with an absorbing sample, water/sample interfaces and a free surface.
  - f0 = 1 MHz; planar piston Ø 28.575 mm (a = 14.29 mm, near-field length a²/λ ≈ 138 mm); water at 18.5 °C (c = 1477.7 m/s); bursts of 20 or 200 cycles, Tukey 0.2, PRF 1 kHz, duty cycle 20 %.
  - Sylgard 184 sample (c ≈ 1050 m/s, ρ = 1030 kg/m³, α = 1–4 dB/cm at 1 MHz) at 157 mm from the piston; water/PDMS interfaces; air as a free surface (`p_mode='dirichlet'`, p = 0).
  - k-Wave options in use: velocity source (`u_mask`, one `ux` signal, `u_mode='additive'`), Dirichlet p = 0 on air cells, `PMLInside=false`, `PMLSize=20`, `DataCast='single'`, `RadialSymmetry='WSWA-FFT'`; recorded `p`, `u_non_staggered`, `p_max_all`, `p_final`, `u_final`. Planned: per-point pressure source (matrix N_pts × Nt, dirichlet/additive) fitted on measured fields.
  - Grids: dx = 0.1 mm, about 2000 × 250 + PML, Nt ≈ 17 000–26 000; water only: dx = 0.3 mm.
  - Location of Romain's scripts and the measurements: `CLAUDE.local.md` (private).
- Typical target grid sizes: axisymmetric, about 2000 × 250 points + PML, Nt ≈ 17 000–26 000.
- Nonlinearity: weak in the target case; C6 not required (estimate in `CLAUDE.local.md`).
- Absorption: `kspaceFirstOrderAS` only supports Stokes absorption (y = 2, `kspaceFirstOrder_inputChecking.m`); power-law absorption is not on the path to the target.
- Hydrophone map parameters and hydrophone characteristics (type, effective element diameter, sensitivity vs frequency, directivity, acquisition chain): to be given by Romain; Claude reminds him at every phase until given.
- k-Wave version installed: settled — k-Wave 1.4.1 (17-Dec-2025), MATLAB R2026a Update 5.
- CI: settled — the PMCS2I GitLab has no shared runners (Phase 0 check); no `.gitlab-ci.yml`. Tests run locally.

## References (check the bibliographic details before citing them in public docs)

- B. E. Treeby, B. T. Cox, "k-Wave: MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields", J. Biomed. Opt. 15(2), 021314 (2010).
- B. E. Treeby, B. T. Cox, "Modeling power law absorption and dispersion for acoustic propagation using the fractional Laplacian", J. Acoust. Soc. Am. 127(5), 2741–2748 (2010).
- B. E. Treeby, J. Jaros, A. P. Rendell, B. T. Cox, "Modeling nonlinear ultrasound propagation in heterogeneous media with power law absorption using a k-space pseudospectral method", J. Acoust. Soc. Am. 131(6), 4324–4336 (2012).
- B. E. Treeby, E. S. Wise, B. T. Cox, "Nonlinear ultrasound simulation in an axisymmetric coordinate system using a k-space pseudospectral method", J. Acoust. Soc. Am. 148(4), 2288–2300 (2020).
- M. Tabei, T. D. Mast, R. C. Waag, "A k-space method for coupled first-order acoustic propagation equations", J. Acoust. Soc. Am. 111(1), 53–63 (2002).
- k-Wave User Manual (version matching the installed toolbox).
