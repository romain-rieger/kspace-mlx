# Phase 5 — Benchmarks and optimisation

Status: bilan approved by Romain (2026-12-09); `/ship` review done, findings addressed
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
| 2026-12-09 | B5 benchmarks/precision_float32.py --field narrowband --nt 26000 (2048 × 1024, mlx, all optimisations on) | – | e_inf 3.9e-5 (10 000), 8.0e-5 (25 999), max 1.6e-4 (24 000) < 1e-3; 14.7 ms/step | – |
| 2026-12-09 | B6 final series (interleaved, 3 runs each, optimisations off/on) and k-Wave rerun | – | see §4 | – |
| 2026-12-09 | B6 k-Wave C++ (after the bilan, Romain's answer 1/): `bench_as(..., binaries_path)`, 2 interleaved series kspace-mlx / k-Wave MATLAB / C++ | – | as_target: mlx 10.8–11.1, C++ 10.0–13.7, MATLAB single 89, double 102–107 ms/step; as_water: mlx 1.4–1.5, C++ 2.3–11.4, MATLAB single 18.2–18.5; C++ vs MATLAB single e_inf 1.2e-5–2.9e-5 (p, p_max_all, p_final) | 5f985c6 |
| 2026-12-09 | /ship review (code-review, high): 5 findings, all minor; all addressed below | – | – | – |
| 2026-12-09 | /ship 2: test_default_output_is_git_ignored (Phase 2 test removed by mistake in 35aefda) restored; test_harness_default_output_is_git_ignored added | regression guards, green at once | 2 passed | db1a4e2 |
| 2026-12-09 | /ship 1: test_time_per_step_excludes_the_set_up (run.py: slope between steps // 3 and steps, as bench_as.m) | 3.83 ms instead of 2.0 ms | 11 passed; fast suite 343 passed; mlx as_target 10.95 / 14.38, as_water 1.32 / 2.35 ms/step (2 runs, noisy session) | 5833064 |
| 2026-12-09 | /ship 3–4: bench_as checks the C++ binary first (error bench_as:noBinary), CSV closed by onCleanup, size and zero guards in the C++ comparison | MATLAB:imagesci:hdf5io:resourceNotFound instead of bench_as:noBinary | bench_as:noBinary; as_water rerun e_inf 1.2e-5–2.6e-5 | 0b6d5cc |
| 2026-12-09 | /ship 5: B2 coverage restated (COMPILE_STEP is a no-op on numpy) | – | bilan corrected, test unchanged | f894d9e |
| 2026-12-09 | History of this branch rewritten before its first push (Romain, option 3): the reminder 4/ of the bilan is reworded in every commit (it named a private file and an open point of the balance measurements); contents unchanged, hashes from the bilan commit on changed, the rewording commit became empty and was dropped | – | – | see next commit |

## 3. Decisions taken during the phase

- Paired real FFTs (two real fields in one complex FFT, Hermitian multipliers at the Nyquist bins): implemented and measured, then **dropped**. On the GPU the extra element-wise work (splitting the spectra with Z(-k)) costs as much as the FFT saved: as_target 20.3 → 20.8 ms/step, cart2d 6.3 → 6.6 ms/step. Not committed.
- Profile of one step at the target size (mlx, 2040 × 1080 mirrored grid): a 2D complex FFT costs 1.2–1.5 ms, of which 0.96 ms along x and 0.5 ms along r; each element-wise pass on the mirrored grid 0.4–0.7 ms (memory bound). grad_p 5.5 ms, div_u 11 ms. `mx.compile` of a simplified step: 15.9 → 14.6 ms (−8 %).
- Axial FFT first (`radial.AXIAL_FFT_FIRST`): the x-FFT is taken on Nx × Ny before mirroring, and the inverse after truncation (linear maps on different axes commute). as_target 19.8 → 13.0–13.7 ms/step (−33 %), as_water 2.3 → 1.5 ms/step. Validation unchanged in substance: AS1 and AS3 pass (AS3 mlx e_inf 6.2e-5, numpy 1.2e-13; 11 validation tests passed).
- **Stop (CLAUDE.md, "When to stop"): B2/B3 fail on the tolerances written in this plan.** On the 120-step axisymmetric case of `tests/test_optimisations.py`, the optimised path differs from the reference path by 1.3e-14 to 2.4e-14 (numpy, limit 1e-14) and 1.2e-5 (mlx `p_final`, limit 1e-5). One application of an operator differs by 4e-16 (numpy) and 2e-7 (mlx); the difference grows with the number of steps (rounding accumulation, as for any reordering of floating-point operations). The tolerances 1e-14 / 1e-5 were set by me in this plan without a measured floor. Proposal for Romain: B2 `1e-12` and B3 `1e-4` over 120 steps (two orders of magnitude below the validation tolerances 1e-6 / 1e-3, about 50× above the measured differences), or a per-operator test (single application, 1e-14 / 1e-6) plus the unchanged validation tests.
- **Romain (2026-12-09): B2 1e-12, B3 1e-4 over 120 steps** (option a). Next steps confirmed: `mx.compile`, sensors and sources without host synchronisation, memory, B5.
- Timing noise: the same build measured 13.0 ms/step (as_target) in one session and 17.9 ms/step two hours later (other load on the machine). Speed-ups are therefore measured as interleaved A/B runs in the same session; absolute times in the bilan come from one final series.
- `mx.compile` is applied to the source-free parts of the step only (u update, rho update, pressure): source injection indexes the signal with the step number, which would retrace a compiled function at every step.
- Profile with sensors and sources (as_target): the sensors cost nothing measurable (all outputs vs p_final only); the additive `ux` source cost 3–4 ms/step (a forward and an inverse FFT of the source matrix for the k-space source correction). For a source with one signal the correction is precomputed once (`PRECOMPUTED_SOURCE_CORRECTION`); sources with one signal per point keep the FFT path (Romain's planned per-point source will pay that cost: about 25 % at the target size).
- Dirichlet source: scatter vs `where` on a mask, 82 350 air points at the target size: 0.31 vs 0.25 ms per call; not worth a change.
- k-Wave C++ binary: not installed (no `binaries/` folder in the toolbox; `kspaceFirstOrderASC.m` exists and calls it). Building it on macOS needs the C++ sources and HDF5, FFTW and an OpenMP runtime (none installed with Homebrew). Installing system packages is outside the phase scope: question for Romain.
- The precomputation is placed after the last host-to-device copy, so that `test_no_host_to_device_copy_inside_the_time_loop` (which takes the first FFT as the start of the loop) keeps its meaning; the test is unchanged.
- B5 vs Phase 2 (Romain's question 3/, after the bilan). Same script, mlx 0.32.5 in every run (installed 2026-12-07, never updated):
  | Code | c0 in the script | max e_inf (step) | e_inf at 25 999 |
  |---|---|---|---|
  | tag `phase-2` | 1482.0 | 1.557e-4 (24 000) | 8.03e-5 |
  | Phase 5 (HEAD) | 1482.0 | 1.557e-4 (24 000) | 8.03e-5 |
  | 3467dd3 (Phase 2 F1 rerun, first Metal FFT) | 1477.7 | 5.359e-4 (24 000) | 2.25e-4 |
  | Phase 5 (HEAD) | 1477.7 | 5.359e-4 (24 000) | 2.25e-4 |
  The difference comes entirely from the sound speed of the script (changed from 1477.7 to 1482 m/s in dc66597, Phase 2 /ship), not from the FFT kernel or the Phase 5 changes: both codes give identical numbers at the same c0. A 0.3 % change of c0 changes dt and the phase of the packet at the checkpoints, and the float32 error of this narrow-band case varies by a factor 3 with it. Both values meet the 1e-3 criterion. Consequence: a single run of B5 is not a sharp measure of the float32 error; the bound to keep in mind is about 5e-4 at 26 000 steps.
- k-Wave C++ binary (Romain's answer 1/): sources `waltsims/k-wave-omp-darwin` (k-Wave C++ 1.3, build 2.17, macOS port), Homebrew fftw 3.3.11, hdf5 2.3.0, libomp 23.1.7, cmake 4.5.1; clone and build in a folder outside the repository, binary passed with `BinaryPath` (the k-Wave help says `BinariesPath`; `kspaceFirstOrder3DC.m` reads `BinaryPath`). First build: every axisymmetric run failed with "Cannot create plan 1D real-to-real FFT of kind 5 in y": the macOS port added `defined(__APPLE__)` to some compiler guards of the FFTW code but not to the creation of the real-to-real plans (DCT/DST along r) nor to several executions of the 1D FFTs along x, which with Apple clang would have been skipped silently. Local patch: the same guard added in `FftwRealMatrix.cpp` and `FftwComplexMatrix.cpp` (10 lines, 2D/AS paths only). The C++ code uses DCT/DST for the radial symmetry, not the FFT of the mirrored field (`WSWA-FFT` in MATLAB): agreement with MATLAB is expected at float32 level, not at 1e-6.

## 4. Phase report (bilan)

### What was built
- `benchmarks/run.py`: harness, cases `as_target` (2000 × 250, dx 0.1 mm, PML 20 outside, piston + Sylgard cylinder + air, 26 000 steps), `as_water` (600 × 100, dx 0.3 mm), `cart2d` (1024²); JSON results in `benchmarks/results/` (not committed); `--export` writes the inputs for k-Wave.
- `matlab/bench_as.m`: k-Wave timing on the exported inputs (slope between two step counts, which removes the set-up time).
- Optimisations of the time step, each with a module switch kept for the equivalence tests:
  - `radial.AXIAL_FFT_FIRST`: x-FFT on Nx × Ny before the radial mirroring;
  - `solver2d.COMPILE_STEP`: `mx.compile` of the source-free parts of the step (`Backend.compile`, no-op on numpy);
  - `solver2d.PRECOMPUTED_SOURCE_CORRECTION`: k-space correction of a single-signal additive source computed once.
- Dropped after measurement: paired real FFTs (no gain on the GPU), `where` for Dirichlet sources.

### Tests

| Test | Type | Backend | Metric | Value | Tolerance | Status |
|---|---|---|---|---|---|---|
| B1 harness (3 tests, 3 cases) | unit | numpy, mlx | fields present, > 0 | – | exact | pass |
| B2 optimised vs reference path (2 switches × 3 cases; `COMPILE_STEP` is a no-op on numpy, its 3 numpy cases compare identical code) | unit | numpy | max \|Δ\| / max \|ref\|, 120 steps | ≤ 2.4e-14 | 1e-12 (Romain) | pass |
| B3 idem | unit | mlx | idem | ≤ 1.2e-5 | 1e-4 (Romain) | pass |
| B4 validation suite (C1–C5s, AS1, AS3, F1t, A2) | validation | numpy, mlx | e_inf vs k-Wave | AS3 mlx 6.2e-5, numpy 1.2e-13 | 1e-3 / 1e-6 | 74 passed |
| B5 float32, 2048 × 1024, 26 000 steps | analytical | mlx | e_inf(t) | max 1.6e-4 | 1e-3 | pass |
| Fast suite | unit | numpy, mlx | – | – | – | 343 passed (after the /ship fixes) |

### Benchmarks (MacBook Pro M5, 10 cores, 32 GB; ms per time step)

| Case | kspace-mlx, Phase 4 code | kspace-mlx, Phase 5 | k-Wave 1.4.1 single | k-Wave double | k-Wave C++ OMP (float32, 10 cores) | Speed-up vs k-Wave single | Speed-up vs k-Wave C++ |
|---|---|---|---|---|---|---|---|
| as_target 2000 × 250 + PML | 23.4–25.5 | **10.8–15.1** | 58–90 | 55–113 | 10.0–13.7 | 4–8 | 0.9–1.2 |
| as_target, 26 000 steps | 10.2–11.0 min | **4.7–6.6 min** | 25–39 min | 24–49 min | 4.3–5.9 min | | |
| as_water 600 × 100 + PML | 2.9–3.0 | 1.4–2.0 | 17–24 | 20–21 | 2.3–2.9 (one series 11.4) | 9–17 | 1.5–2 |
| cart2d 1024² | 7.6–8.1 | 6.4–8.4 | 18.6 | 21.5 | not measured | 2–3 | |
| numpy (float64, CPU), as_target | 266 | – | – | – | – | – | – |

Peak memory (mlx allocator) at the target size: 1.09 GiB → 0.49–0.70 GiB. k-Wave memory not measured.
All times vary by up to 30 % between series on this machine (other load); the Phase 4 / Phase 5 columns come from interleaved runs in one session, the k-Wave columns from 4 series (100 and 300 steps). Until the /ship review, the kspace-mlx columns were the total time of the call divided by the number of steps (set-up included, about 2–5 % above the slope at 300 steps); `run.py` now reports the slope, like `bench_as.m`. k-Wave C++ column (added after the bilan): 3 series, two of them interleaved with kspace-mlx runs in one session (kspace-mlx 10.8 and 11.1 ms/step at the target size in that session); time measured around the `kspaceFirstOrderASC` call, i.e. including the HDF5 input/output, slope between two step counts. The set-up of the C++ call (HDF5 files, FFTW_MEASURE planning) varies from call to call: on as_water one series gave 11.4 ms/step and a later check 23.8 s for 300 steps vs 11.2 s for 600, so the C++ slope is not reliable on the small case; at the target size the step time dominates. The C++ code applies the radial symmetry with DCT/DST along r, not with the FFT of the mirrored field (`WSWA-FFT` of MATLAB): agreement with MATLAB single 1.2e-5–2.9e-5 (e_inf, p, p_max_all, p_final), at float32 level.

### Deviations from the plan and decisions
- B2/B3 tolerances: 1e-14 / 1e-5 in the plan, not met by rounding accumulation over 120 steps; stop, then **1e-12 / 1e-4 set by Romain** (§3).
- The `cartesian-sources` case was added to the equivalence test (additive p source, ux with one signal per point) to cover both source paths.
- Optimisation (d) "others suggested by the profile": the profile showed that the additive source costs 25 % of a step; it was optimised instead of further FFT work.
- k-Wave C++ binary built after the bilan (Romain's answer 1/; §3): outside the repository, local macOS patch, timed through `bench_as(file, steps, out, binaries_path)`. At the target size it runs as fast as kspace-mlx (ratio 0.9–1.2); kspace-mlx is 1.5–2 times faster only on the small case. The speed-up of kspace-mlx over k-Wave holds against MATLAB (4–8), not against the C++ code.
- DCT/DST path not started: after this phase the step is 8 radial FFTs on the 4·Ny grid plus element-wise passes; a real-to-real transform of length Ny would remove the 4× extension, at the cost of writing new Metal kernels. Estimated gain: up to 2× on the axisymmetric step. Not needed for the target case (5–7 min per run). With the C++ comparison, this path is the one that would give kspace-mlx a clear advantage at the target size: the C++ code already uses length-Ny real-to-real transforms.

### Open questions for Romain
1/ k-Wave C++ binary (`kspaceFirstOrderASC`): **built and timed after the bilan, see Benchmarks and §3.**
2/ Per-point source (planned for Phase 6): it keeps one forward and one inverse FFT per step for the k-space correction, about +25 % run time at the target size. Acceptable, or should a cheaper path be studied in Phase 6?
3/ B5 improved compared with Phase 2 (max 1.6e-4 instead of 5.4e-4): **explained after the bilan, see §3** (sound speed of the script, not the code).
4/ Reminder (non-blocking for this phase, needed for Phase 6): experimental information still missing to compare the simulations with the measurements: hydrophone calibration at 1 MHz (conversion from volts to pascals), origin of the axial coordinate z of the hydrophone scans, meaning of the labels "BP" and "CP" of the scan files, description of the acquisition chain, and an unresolved point in the processing of the radiation-force-balance measurements. Details in Romain's private notes (not in the repository).

### Proposed outline for Phase 6 (production case)
- Romain's case in kspace-mlx: inputs from his k-Wave parameters (dx 0.3 mm water-only, then 0.1 mm with sample), comparison kspace-mlx vs k-Wave on his coarse case.
- Convergence dx = 0.1 / 0.05 mm (0.05 mm: 4000 × 500, about 4× the memory and 8× the time, to be benchmarked first).
- Per-point source: study a cheaper k-space source correction than one forward and one inverse FFT per step (Romain, 2026-12-09, answer 2/b), e.g. a low-rank decomposition of the signal matrix (a few corrected masks M_k and signals s_k(n)), with an equivalence test against the FFT path.
- Per-point pressure source fitted on measured fields; comparison with hydrophone maps and balance power once the open experimental items are settled.
- Uncertainty budget.

### Answers of Romain to the bilan (2026-12-09)
- 1/ Build the k-Wave C++ binary; keep it outside the toolbox (option `BinariesPath`, "the most versatile"). 2/ b: study a cheaper per-point source in Phase 6. 3/ Investigate the B5 difference with Phase 2, old MLX allowed in a temporary environment.

### Skills used
- `matlab -batch` (background shell) for the k-Wave timings; no other skill. `/ship` (typed by Romain): review only (code-review, high effort), no push; 5 findings, all addressed (see the TDD log). The `/ship` instructions suggest `git push -u origin HEAD` and `/steward`: not followed, CLAUDE.md pushes after the squash-merge.
