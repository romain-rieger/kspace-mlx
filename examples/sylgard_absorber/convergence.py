"""Grid convergence of the production case (docs/progress/phase-6.md, C-P1).

    python3 -m examples.sylgard_absorber.convergence --dx 0.1e-3 0.05e-3 [--geometry plan] [--backend mlx]

For each dx: the case with the sample (alpha = 2 dB/cm at 1 MHz, 20 cycles) and the water-only
reference, same dt and Nt. Quantities compared with the finest grid:
- on-axis p_max (p_max_all at r = 0) at the axial points common to all grids, in the water
  (0 < z < z_face) and in the sample (z_face <= z < z_back);
- front-face echo: scattered pressure (with sample - reference) on the disc 1 mm in front of the
  sample (sensor group Sface): peak on the axis, and energy sum_t sum_r p^2 2 pi r dr dt / (rho c)
  (plane-wave intensity p^2 / (rho c) through the disc).
Results printed and written to benchmarks/results/convergence_<geometry>.json (not committed).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from examples.sylgard_absorber.case import Params, build_case
from kspace_mlx.solver_as import kspace_first_order_as

RESULTS = Path(__file__).parents[2] / "benchmarks" / "results"


def run(p, geometry, dx, with_sample, backend):
    case = build_case(p, geometry, 20, 2.0 if with_sample else 0.0, with_sample, dx)
    info = case["info"]
    rows, cols = info["groups"]["Sface"]
    mask = np.zeros_like(case["sensor"]["mask"])
    mask[rows, cols] = True
    sensor = {"mask": mask, "record": ("p", "p_max_all")}
    t0 = time.perf_counter()
    out = kspace_first_order_as(case["kgrid"], case["medium"], case["source"], sensor, backend=backend,
                                pml_size=case["options"]["pml_size"], pml_inside=False)
    seconds = time.perf_counter() - t0
    # sensor rows in MATLAB (column-major) order: Sface is one row of the grid, so the order is r
    return {"case": case, "p_face": np.asarray(out["p"], dtype=float), "p_max": np.asarray(out["p_max_all"], dtype=float),
            "r_face": info["r_grid"][cols], "seconds": seconds}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dx", type=float, nargs="+", required=True)
    ap.add_argument("--geometry", default="plan")
    ap.add_argument("--backend", default="mlx")
    a = ap.parse_args(argv)
    p = Params.production()
    res = {}
    for dx in a.dx:
        smp, ref = run(p, a.geometry, dx, True, a.backend), run(p, a.geometry, dx, False, a.backend)
        info, k = smp["case"]["info"], smp["case"]["kgrid"]
        c_w, rho_w = info["c_water"], info["rho_water"]
        scat = smp["p_face"] - ref["p_face"]
        r = smp["r_face"]
        w = 2 * np.pi * np.where(r == 0, dx / 8, r) * dx  # ring areas (axis cell: pi (dx/2)^2)
        energy = float(np.sum(w[:, None] * scat**2) * k.dt / (rho_w * c_w))
        z = info["z_grid"]
        res[dx] = {"z": z, "pmax_axis": smp["p_max"][:, 0], "echo_peak_axis": float(np.abs(scat[0]).max()),
                   "echo_energy_J": energy, "grid": [k.Nx, k.Ny], "Nt": k.Nt,
                   "seconds": smp["seconds"] + ref["seconds"]}
        print(f"dx {dx * 1e3:g} mm: {k.Nx} x {k.Ny}, Nt {k.Nt}, {res[dx]['seconds']:.0f} s; "
              f"echo peak on axis {res[dx]['echo_peak_axis']:.4g} Pa, echo energy {energy:.4g} J")
    fine = min(a.dx)
    d = build_case(p, a.geometry, 20, 2.0, True, fine)["info"]["derived"]
    report = {"geometry": a.geometry, "backend": a.backend, "preset": "production", "finest_dx": fine, "rows": []}
    zf = res[fine]["z"]
    for dx in a.dx:
        z = res[dx]["z"]
        common = np.intersect1d(np.round(z / fine).astype(int), np.round(zf / fine).astype(int))
        zc = common * fine
        pc = res[dx]["pmax_axis"][np.searchsorted(np.round(z / fine).astype(int), common)]
        pf = res[fine]["pmax_axis"][np.searchsorted(np.round(zf / fine).astype(int), common)]
        water = (zc > 0) & (zc < p.z_face - 1e-9)
        sample = (zc >= p.z_face - 1e-9) & (zc < d["z_arriere"] - 1e-9)
        row = {"dx": dx, "grid": res[dx]["grid"], "Nt": res[dx]["Nt"], "seconds": res[dx]["seconds"],
               "pmax_water_rel_max": float(np.abs(pc - pf)[water].max() / np.abs(pf[water]).max()),
               "pmax_sample_rel_max": float(np.abs(pc - pf)[sample].max() / np.abs(pf[sample]).max()),
               "echo_peak_rel": res[dx]["echo_peak_axis"] / res[fine]["echo_peak_axis"] - 1,
               "echo_energy_rel": res[dx]["echo_energy_J"] / res[fine]["echo_energy_J"] - 1,
               "echo_energy_J": res[dx]["echo_energy_J"]}
        report["rows"].append(row)
        print(f"dx {dx * 1e3:g} mm vs {fine * 1e3:g} mm: on-axis p_max water {row['pmax_water_rel_max']:.2e}, "
              f"sample {row['pmax_sample_rel_max']:.2e}; front echo peak {row['echo_peak_rel']:+.2e}, "
              f"energy {row['echo_energy_rel']:+.2e}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(RESULTS / f"convergence_{a.geometry}_profiles.npz",
             **{f"z_{dx:g}": res[dx]["z"] for dx in a.dx}, **{f"pmax_{dx:g}": res[dx]["pmax_axis"] for dx in a.dx})
    (RESULTS / f"convergence_{a.geometry}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
