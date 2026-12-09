"""Benchmark harness (Phase 5): run time per step, extrapolated run time and peak memory.

    python3 benchmarks/run.py --case as_target [--backend mlx] [--steps 300]
    python3 benchmarks/run.py --case as_target --export benchmarks/results/as_target.h5 --steps 300

Cases (docs/progress/phase-5.md):
- ``as_target``: axisymmetric, 2000 x 250 points, dx = 0.1 mm, PML 20 outside
  (the target size of CLAUDE.md); 28.575 mm piston (``ux``, additive, 20-cycle
  Tukey burst at 1 MHz), Sylgard 184 cylinder (Stokes absorption) at 157 mm, air
  behind it (Dirichlet p = 0), sensors on the axis plus p_max_all and p_final;
  full run 26 000 steps.
- ``as_water``: the same piston in water only, 600 x 100 points, dx = 0.3 mm
  (the coarse water-only grid of the target case); full run 2463 steps.
- ``cart2d``: 2D Cartesian, 1024 x 1024 points, p0 disc, PML 20 inside; full run 2000 steps.

The time per step is the slope between a run of ``steps`` steps and a run of
``steps // 3`` steps, as in ``matlab/bench_as.m``: the set-up of each call
(operators, ``mx.compile`` tracing, which is redone at every call, copy of the
sensor data to the host) cancels out. A short warm-up run comes first (FFT
plans, kernel caches). The time per step is then extrapolated to the full
number of steps (set-up excluded). For a handful of steps (tests) the slope can be
dominated by timing noise; if it is not positive, the total time divided by
``steps`` is reported instead (field ``method``). Peak memory: the MLX allocator peak (mlx), or the maximum
resident set size of the process (numpy). Results are written as JSON to
``benchmarks/results/<case>_<backend>.json`` (not committed).

``--export`` writes the inputs of a case to HDF5 for ``matlab/bench_as.m``, so
that k-Wave runs exactly the same case.
"""

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d
from kspace_mlx.solver_as import kspace_first_order_as

RESULTS = Path(__file__).with_name("results")
C_W, RHO_W = 1477.7, 998.5  # water at 18.5 degC
C_S, RHO_S, ALPHA_S = 1050.0, 1030.0, 2.0  # Sylgard 184 (CLAUDE.md, Target case)
F0, U0, A_PISTON = 1e6, 0.05, 28.575e-3 / 2
WARMUP_STEPS = 3


def tukey_burst(dt, f0, n_cycles, ratio=0.2):
    """Sine burst of ``n_cycles`` at ``f0`` with a Tukey window (cosine ramps on ``ratio`` of it)."""
    nb = int(round(n_cycles / f0 / dt))
    x = np.arange(nb) / (nb - 1)
    w = np.ones(nb)
    lo, hi = x < ratio / 2, x > 1 - ratio / 2
    w[lo] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[lo] - ratio / 2)))
    w[hi] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[hi] - 1 + ratio / 2)))
    return np.sin(2 * np.pi * f0 * np.arange(nb) * dt) * w


def _piston_case(Nx, Ny, dx, steps, nt_full, sample):
    kgrid = KGrid(Nx, dx, Ny, dx)
    kgrid.make_time(C_W, cfl=0.3)
    kgrid.set_time(steps, kgrid.dt)
    ix_p = 8
    n_a = int(round(A_PISTON / dx - 0.5))  # effective radius (n_a + 1/2) dx (formulation §5)
    disc = np.zeros((Nx, Ny), dtype=bool)
    disc[ix_p, : n_a + 1] = True
    signal = np.zeros(steps)
    burst = U0 * tukey_burst(kgrid.dt, F0, 20)
    signal[: min(steps, burst.size)] = burst[:steps]
    source = {"u_mask": disc, "ux": signal[None, :], "u_mode": "additive"}
    medium = {"sound_speed": C_W, "density": RHO_W}
    if sample:
        c = np.full((Nx, Ny), C_W)
        rho = np.full((Nx, Ny), RHO_W)
        alpha = np.zeros((Nx, Ny))
        ix1 = ix_p + int(round(157e-3 / dx))
        ix2 = ix1 + int(round(15e-3 / dx))
        n_s = int(round(15e-3 / dx - 0.5))
        c[ix1:ix2, : n_s + 1], rho[ix1:ix2, : n_s + 1], alpha[ix1:ix2, : n_s + 1] = C_S, RHO_S, ALPHA_S
        medium = {"sound_speed": c, "density": rho, "alpha_coeff": alpha}
        air = np.zeros((Nx, Ny), dtype=bool)
        air[ix2:, :] = True
        source.update({"p_mask": air, "p": np.zeros((1, steps)), "p_mode": "dirichlet"})
    mask = np.zeros((Nx, Ny), dtype=bool)
    mask[ix_p + 1 :, 0] = True
    sensor = {"mask": mask, "record": ("p", "p_max_all", "p_final")}
    return {
        "solver": "as", "kgrid": kgrid, "medium": medium, "source": source, "sensor": sensor,
        "options": {"pml_inside": False, "pml_size": 20}, "nt_full": nt_full,
    }


def _cart2d_case(N, steps, nt_full):
    dx = 1e-4
    kgrid = KGrid(N, dx, N, dx)
    kgrid.make_time(C_W, cfl=0.3)
    kgrid.set_time(steps, kgrid.dt)
    g = np.arange(N) - N // 2
    p0 = 1e5 * ((g[:, None] ** 2 + g[None, :] ** 2) <= 25)
    mask = np.zeros((N, N), dtype=bool)
    mask[N // 2, N // 2 :: 16] = True
    return {
        "solver": "2d", "kgrid": kgrid, "medium": {"sound_speed": C_W, "density": RHO_W},
        "source": {"p0": p0.astype(float)}, "sensor": {"mask": mask, "record": ("p", "p_final")},
        "options": {"pml_inside": True, "pml_size": 20}, "nt_full": nt_full,
    }


CASES = {
    "as_target": lambda steps, small: _piston_case(*((400, 60, 5e-4) if small else (2000, 250, 1e-4)), steps, 26000, True),
    "as_water": lambda steps, small: _piston_case(*((200, 50, 6e-4) if small else (600, 100, 3e-4)), steps, 2463, False),
    "cart2d": lambda steps, small: _cart2d_case(128 if small else 1024, steps, 2000),
}


def build_case(name, steps, small=False):
    """Inputs of case ``name`` with ``steps`` time steps; ``small``: a reduced grid for the tests."""
    return CASES[name](steps, small)


def _run(case, backend):
    fn = kspace_first_order_as if case["solver"] == "as" else kspace_first_order_2d
    return fn(case["kgrid"], case["medium"], case["source"], case["sensor"], backend=backend, **case["options"])


def run_case(name, backend="mlx", steps=300, small=False, out=None):
    """Time per step of case ``name`` (slope between ``steps // 3`` and ``steps`` steps); return (and save) the results."""
    _run(build_case(name, WARMUP_STEPS, small), backend)
    short = max(1, steps // 3)
    t0 = time.perf_counter()
    _run(build_case(name, short, small), backend)
    total_short = time.perf_counter() - t0
    case = build_case(name, steps, small)
    mx = None
    if backend == "mlx":
        import mlx.core as mx

        mx.reset_peak_memory()
    t0 = time.perf_counter()
    _run(case, backend)
    total = time.perf_counter() - t0
    if mx is not None:
        peak = int(mx.get_peak_memory())
    else:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = int(rss if sys.platform == "darwin" else rss * 1024)  # bytes on macOS, KiB on Linux
    kgrid = case["kgrid"]
    slope = (total - total_short) / (steps - short) if steps > short else 0.0
    # The slope is not meaningful for a handful of steps (timing noise): total / steps then.
    method = "slope" if slope > 0 else "total/steps"
    ms = 1e3 * (slope if slope > 0 else total / steps)
    res = {
        "case": name, "backend": backend, "small": small,
        "grid": [kgrid.Nx, kgrid.Ny], "pml": case["options"], "nt_full": case["nt_full"], "steps": steps, "steps_short": short, "method": method,
        "ms_per_step": ms, "total_s": total, "extrapolated_s": ms * 1e-3 * case["nt_full"],
        "peak_memory_bytes": peak, "machine": platform.machine(), "python": platform.python_version(),
    }
    out = Path(out) if out is not None else RESULTS / f"{name}_{backend}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    return res


def export_case(name, steps, path, small=False):
    """Write the inputs of case ``name`` to HDF5 for the k-Wave timing script."""
    import h5py

    case = build_case(name, steps, small)
    kgrid, med, src, sen = case["kgrid"], case["medium"], case["source"], case["sensor"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h["solver"] = case["solver"]
        for k, v in (("Nx", kgrid.Nx), ("Ny", kgrid.Ny), ("dx", kgrid.dx), ("dt", kgrid.dt), ("Nt", kgrid.Nt),
                     ("pml_size", case["options"]["pml_size"]), ("pml_inside", int(case["options"]["pml_inside"]))):
            h[k] = v
        for k, v in med.items():
            h[k] = np.asarray(v, dtype=float)
        for k, v in src.items():
            h[k] = np.asarray(v).astype(np.uint8) if np.asarray(v).dtype == bool else (v if isinstance(v, str) else np.asarray(v, dtype=float))
        h["sensor_mask"] = sen["mask"].astype(np.uint8)
        h["record"] = ",".join(sen["record"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    ap.add_argument("--backend", default="mlx", choices=("mlx", "numpy"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--export", help="write the inputs to this HDF5 file instead of running")
    a = ap.parse_args(argv)
    if a.export:
        export_case(a.case, a.steps, a.export)
        print(f"inputs of {a.case} ({a.steps} steps) written to {a.export}")
        return
    r = run_case(a.case, a.backend, a.steps)
    print(f"{r['case']} {r['backend']}: grid {r['grid']} (+ PML {r['pml']['pml_size']}, "
          f"{'inside' if r['pml']['pml_inside'] else 'outside'}), {r['steps']} steps: {r['ms_per_step']:.2f} ms/step; "
          f"{r['nt_full']} steps: {r['extrapolated_s'] / 60:.1f} min; peak memory {r['peak_memory_bytes'] / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
