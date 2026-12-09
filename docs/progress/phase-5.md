# Phase 5 — Benchmarks and optimisation

Status: in progress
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
| B2 | Each optimisation leaves the numpy results unchanged | unit | reference path (module switch off), 120 steps | max \|Δ\| / max \|ref\| | 1e-12 (Romain, 2026-12-09; was 1e-14) | numpy |
| B3 | Each optimisation keeps the mlx results within float32 rounding of the unoptimised mlx path, on an AS case with every feature (ux and p sources, Dirichlet, Stokes, heterogeneous medium, all sensor outputs) | unit | unoptimised mlx path, same inputs, 120 steps | e_inf per output | 1e-4 (Romain, 2026-12-09; was 1e-5) | mlx |
| B4 | All validation cases still pass (AS1, AS3, C1–C5s) | validation | k-Wave references | e_inf | 1e-6 / 1e-3 (unchanged) | numpy, mlx |
| B5 | Float32 precision at the target length (Phase 2 F-test: k-space exactness, 26 000 steps) | analytical | exact solution | e_inf | 1e-3 (unchanged) | mlx |
| B6 | Benchmarks (no pass criterion): time per step, extrapolated time for 26 000 steps, peak memory, speed-up vs k-Wave MATLAB single and double | benchmark | k-Wave MATLAB 1.4.1 | – | – | numpy, mlx |

### Physical assumptions and k-Wave conventions relied upon
- None new: the algorithm of Phases 1–4 is unchanged (`docs/formulation.md` §2–§5). An optimisation that changes the numbers by more than float32 rounding is a bug.
- k-Wave timings are taken from `kspaceFirstOrderAS` itself (its reported loop time), on the same grid, number of steps and outputs; `PlotSim=false`.

## 2. TDD log

| Date | Test | Red (reason of failure) | Green (key number) | Commit |
|---|---|---|---|---|
| 2026-12-09 | B1 test_case_runs_and_reports, test_target_case_has_the_target_size, test_export_holds_the_inputs | ModuleNotFoundError benchmarks.run | 8 passed; baseline mlx as_target 23.4 ms/step (10.1 min for 26 000 steps, 1.7 GiB), as_water 3.1, cart2d 7.7; numpy as_target 266 ms/step | 35aefda |
| 2026-12-09 | B6 k-Wave timings (`matlab/bench_as.m`, slope between 100 and 300 steps) | – | as_target single 58–86 ms/step, double 55–79 ms/step (3 runs, noisy); as_water single 17.2, double 20.3; cart2d single 18.6, double 21.5 | see next commit |
| 2026-12-09 | B2/B3 test_optimised_step_reproduces_the_reference_path (AXIAL_FFT_FIRST) | AttributeError: no AXIAL_FFT_FIRST | stopped (numpy 2.4e-14 > 1e-14, mlx 1.2e-5 > 1e-5), then green with the tolerances set by Romain: numpy 2.4e-14 < 1e-12, mlx 1.2e-5 < 1e-4; as_target 19.8 → 13.0–13.7 ms/step; AS1/AS3 validation pass | see next commit |
| 2026-12-09 | B2/B3 test_optimised_step_reproduces_the_reference_path[COMPILE_STEP] | AttributeError: no COMPILE_STEP | difference 0.0 (numpy and mlx); interleaved A/B, 3 runs: as_target 17.6–17.9 → 16.1–16.6 ms/step, cart2d 8.6 → 7.3–7.9 ms/step, peak memory as_target 720–760 → 590–650 MiB; fast suite 330 passed, validation 74 passed | see next commit |
| 2026-12-09 | B2/B3 test_optimised_step_reproduces_the_reference_path[PRECOMPUTED_SOURCE_CORRECTION] (+ case cartesian-sources: additive p with one signal, ux with one signal per point) | AttributeError: no PRECOMPUTED_SOURCE_CORRECTION | numpy 2.4e-14, mlx 9.6e-6; interleaved A/B, 3 runs: as_target 17.8–18.8 → 13.5–15.0 ms/step; fast suite 340 passed, validation 74 passed | see next commit |

## 3. Decisions taken during the phase

- Paired real FFTs (two real fields in one complex FFT, Hermitian multipliers at the Nyquist bins): implemented and measured, then **dropped**. On the GPU the extra element-wise work (splitting the spectra with Z(-k)) costs as much as the FFT saved: as_target 20.3 → 20.8 ms/step, cart2d 6.3 → 6.6 ms/step. Not committed.
- Profile of one step at the target size (mlx, 2040 × 1080 mirrored grid): a 2D complex FFT costs 1.2–1.5 ms, of which 0.96 ms along x and 0.5 ms along r; each element-wise pass on the mirrored grid 0.4–0.7 ms (memory bound). grad_p 5.5 ms, div_u 11 ms. `mx.compile` of a simplified step: 15.9 → 14.6 ms (−8 %).
- Axial FFT first (`radial.AXIAL_FFT_FIRST`): the x-FFT is taken on Nx × Ny before mirroring, and the inverse after truncation (linear maps on different axes commute). as_target 19.8 → 13.0–13.7 ms/step (−33 %), as_water 2.3 → 1.5 ms/step. Validation unchanged in substance: AS1 and AS3 pass (AS3 mlx e_inf 6.2e-5, numpy 1.2e-13; 11 validation tests passed).
- **Stop (CLAUDE.md, "When to stop"): B2/B3 fail on the tolerances written in this plan.** On the 120-step axisymmetric case of `tests/test_optimisations.py`, the optimised path differs from the reference path by 1.3e-14 to 2.4e-14 (numpy, limit 1e-14) and 1.2e-5 (mlx `p_final`, limit 1e-5). One application of an operator differs by 4e-16 (numpy) and 2e-7 (mlx); the difference grows with the number of steps (rounding accumulation, as for any reordering of floating-point operations). The tolerances 1e-14 / 1e-5 were set by me in this plan without a measured floor. Proposal for Romain: B2 `1e-12` and B3 `1e-4` over 120 steps (two orders of magnitude below the validation tolerances 1e-6 / 1e-3, about 50× above the measured differences), or a per-operator test (single application, 1e-14 / 1e-6) plus the unchanged validation tests.
- **Romain (2026-12-09): B2 1e-12, B3 1e-4 over 120 steps** (option a). Next steps confirmed: `mx.compile`, sensors and sources without host synchronisation, memory, B5.
- Timing noise: the same build measured 13.0 ms/step (as_target) in one session and 17.9 ms/step two hours later (other load on the machine). Speed-ups are therefore measured as interleaved A/B runs in the same session; absolute times in the bilan come from one final series.
- `mx.compile` is applied to the source-free parts of the step only (u update, rho update, pressure): source injection indexes the signal with the step number, which would retrace a compiled function at every step.
- Profile with sensors and sources (as_target): the sensors cost nothing measurable (all outputs vs p_final only); the additive `ux` source cost 3–4 ms/step (a forward and an inverse FFT of the source matrix for the k-space source correction). For a source with one signal the correction is precomputed once (`PRECOMPUTED_SOURCE_CORRECTION`); sources with one signal per point keep the FFT path (Romain's planned per-point source will pay that cost: about 25 % at the target size).
- The precomputation is placed after the last host-to-device copy, so that `test_no_host_to_device_copy_inside_the_time_loop` (which takes the first FFT as the start of the loop) keeps its meaning; the test is unchanged.

## 4. Phase report (bilan)
(written at the end of the phase)
