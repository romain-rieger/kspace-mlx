# Phase 5 — Benchmarks and optimisation

Status: plan written
Branch: `phase-5-benchmarks`

## 1. Plan (written before any code; Romain is not asked to approve it)

### Skills used
- `matlab -batch` in a background shell: k-Wave timing runs (`matlab/bench_*.m`).
- End of phase: `/ship` (review only), typed by Romain.

### Scope
- In scope: a benchmark harness (`benchmarks/run.py --case <name>`) with run time per step, total time and peak memory; k-Wave MATLAB timings on the same cases (CPU, `DataCast='single'` and `'off'`); a profile of one time step on the GPU; optimisations of the mlx path that keep the algorithm (`mx.compile`, fewer FFTs through real-signal symmetries, fewer synchronisations); target size: axisymmetric, 2000 × 250 points + PML 20 outside, 26 000 steps (CLAUDE.md, "Target case").
- Out of scope: changes of the numerical scheme or of the results beyond float32 rounding; DCT/DST kernels (only proposed for a later phase if the profile shows that the mirrored FFTs dominate and the gain is large); the k-Wave C++ binary (checked for availability on macOS only; if it does not build, recorded and skipped); new physics.

Baseline measured before writing the plan (scratch script, target size, ux source on a disc, sensors p on the axis + p_max_all + p_final): mlx 25.0 ms/step (≈ 10.8 min for 26 000 steps); numpy 252 ms/step (≈ 1 h 49 min).

### Tasks (in order)
1. Plan (this file).
2. Benchmark harness: `benchmarks/run.py --case <name> [--backend] [--steps]`; cases `as_target` (2000 × 250, dx 0.1 mm, piston ux source, Dirichlet air and Sylgard cylinder as in AS3 scaled to dx = 0.1 mm), `as_water` (600 × 100, dx 0.3 mm, water only), `cart2d` (2D, 1024 × 1024); results written to `benchmarks/results/<case>_<backend>.json` (not committed); the time per step is measured on a run of N steps after a warm-up run, extrapolated to Nt of the case.
3. k-Wave timings: `matlab/bench_as.m` runs the same cases with `kspaceFirstOrderAS` (`'single'` and `'off'`), for the same number of steps; C++ binary: check whether `kspaceFirstOrder-OMP` exists or builds on macOS.
4. Profile of one mlx time step: share of FFTs, element-wise operations, source injection, sensor recording and `mx.eval` synchronisation.
5. Optimisations, one TDD cycle each, kept only if the benchmark improves: (a) `mx.compile` of the step function; (b) two real transforms in one complex FFT where the scheme transforms two real fields (forward) or produces two real fields (inverse); (c) recording and source injection without host synchronisation; (d) others suggested by the profile.
6. Precision check at the target length after the optimisations (float32 exactness test of Phase 2 over 26 000 steps).
7. Bilan with the benchmark table; stop for `/ship`.

### Tests

| ID | Test | Type | Reference | Metric | Tolerance | Backends |
|---|---|---|---|---|---|---|
| B1 | Harness: a case runs, the JSON holds time per step, total, extrapolated time, peak memory, grid and Nt | unit | – | fields present, values > 0 | exact | numpy, mlx |
| B2 | Each optimisation leaves the numpy results unchanged | unit | results before the optimisation (same run, saved in the test) | max \|Δ\| / max \|ref\| | 1e-14 | numpy |
| B3 | Each optimisation keeps the mlx results within float32 rounding of the unoptimised mlx path, on an AS case with every feature (ux and p sources, Dirichlet, Stokes, heterogeneous medium, all sensor outputs) | unit | unoptimised mlx path, same inputs | e_inf per output | 1e-5 | mlx |
| B4 | All validation cases still pass (AS1, AS3, C1–C5s) | validation | k-Wave references | e_inf | 1e-6 / 1e-3 (unchanged) | numpy, mlx |
| B5 | Float32 precision at the target length (Phase 2 F-test: k-space exactness, 26 000 steps) | analytical | exact solution | e_inf | 1e-3 (unchanged) | mlx |
| B6 | Benchmarks (no pass criterion): time per step, extrapolated time for 26 000 steps, peak memory, speed-up vs k-Wave MATLAB single and double | benchmark | k-Wave MATLAB 1.4.1 | – | – | numpy, mlx |

### Physical assumptions and k-Wave conventions relied upon
- None new: the algorithm of Phases 1–4 is unchanged (`docs/formulation.md` §2–§5). An optimisation that changes the numbers by more than float32 rounding is a bug.
- k-Wave timings are taken from `kspaceFirstOrderAS` itself (its reported loop time), on the same grid, number of steps and outputs; `PlotSim=false`.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|

## 3. Decisions taken during the phase

## 4. Phase report (bilan)
(written at the end of the phase)
