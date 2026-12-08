"""Float32 accuracy of the k-space scheme at the target size and duration (Phase 2, F1).

Periodic domain (no PML), homogeneous water, initial pressure p0, no smoothing.
The exact discrete solution is p(t) = F^-1{cos(c0 |k| t) F p0} (docs/formulation.md
§2), computed in float64 at checkpoints. The run itself uses the chosen backend.

    python3 benchmarks/precision_float32.py --field narrowband --nt 26000
    python3 benchmarks/precision_float32.py --field broadband --nt 26000

Writes a CSV (step, t, e_inf, e_2) next to this script unless --out is given.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

C0, RHO0 = 1482.0, 998.2  # water at 20 degC [m/s], [kg/m^3]
F0 = 1e6  # [Hz]


def initial_field(kgrid, kind, seed=0):
    x = kgrid.x_vec[:, None]
    y = kgrid.y_vec[None, :]
    if kind == "narrowband":
        # Gaussian-windowed 1 MHz packet: about 15 points per wavelength at dx = 0.1 mm
        k0 = 2 * np.pi * F0 / C0
        lam = C0 / F0
        return np.exp(-(x**2) / (2 * (5 * lam) ** 2) - y**2 / (2 * (8 * lam) ** 2)) * np.cos(k0 * x)
    if kind == "broadband":
        return np.random.default_rng(seed).standard_normal((kgrid.Nx, kgrid.Ny))
    raise ValueError(kind)


def run(Nx=2048, Ny=1024, dx=1e-4, nt=26000, every=1000, kind="narrowband", backend="mlx", sensor_step=32):
    kgrid = KGrid(Nx, dx, Ny, dx)
    kgrid.make_time(C0, cfl=0.3)
    kgrid.set_time(nt, kgrid.dt)
    p0 = initial_field(kgrid, kind)
    mask = np.zeros((Nx, Ny), dtype=bool)
    mask[::sensor_step, ::sensor_step] = True
    t0 = time.perf_counter()
    out = kspace_first_order_2d(
        kgrid, {"sound_speed": C0, "density": RHO0}, {"p0": p0}, {"mask": mask, "record": ("p",)},
        backend=backend, pml_alpha=0.0, smooth_p0=False,
    )
    run_time = time.perf_counter() - t0
    p = out["p"]  # (n_points, nt), MATLAB column-major order of the mask
    order = np.flatnonzero(mask.ravel(order="F"))
    p0_k = np.fft.fft2(p0)
    k = np.fft.ifftshift(kgrid.k)
    rows = []
    for n in list(range(0, nt, every)) + ([nt - 1] if (nt - 1) % every else []):
        ref = np.real(np.fft.ifft2(np.cos(C0 * k * n * kgrid.dt) * p0_k)).ravel(order="F")[order]
        e_inf = np.max(np.abs(p[:, n] - ref)) / np.max(np.abs(ref))
        e_2 = np.linalg.norm(p[:, n] - ref) / np.linalg.norm(ref)
        rows.append((n, n * kgrid.dt, e_inf, e_2))
    return np.array(rows), run_time


def default_output(field, nx, ny, nt):
    """CSV path in benchmarks/results/ (git-ignored)."""
    return Path(__file__).parent / "results" / f"precision_float32_{field}_{nx}x{ny}_{nt}.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="narrowband", choices=["narrowband", "broadband"])
    ap.add_argument("--nt", type=int, default=26000)
    ap.add_argument("--nx", type=int, default=2048)
    ap.add_argument("--ny", type=int, default=1024)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--backend", default="mlx")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows, run_time = run(a.nx, a.ny, nt=a.nt, every=a.every, kind=a.field, backend=a.backend)
    out = Path(a.out) if a.out else default_output(a.field, a.nx, a.ny, a.nt)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, rows, delimiter=",", header="step,t_s,e_inf,e_2", comments="")
    print(f"{a.field}: {a.nx} x {a.ny}, {a.nt} steps, backend {a.backend}: {run_time:.1f} s "
          f"({1e3 * run_time / a.nt:.2f} ms/step)")
    for n, t, e_inf, e_2 in rows:
        print(f"  step {int(n):6d}  t = {t * 1e6:7.2f} us  e_inf = {e_inf:.3e}  e_2 = {e_2:.3e}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
