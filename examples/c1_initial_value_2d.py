"""Initial value problem in 2D: a smoothed disc of pressure in water.

Same grid, medium, p0 and first three sensors as validation case C1a
(matlab/ref_C1.m, docs/progress/phase-1.md; MATLAB's 1-based indices minus 1). Runs the numpy
(float64, CPU) backend and, if available, the mlx (float32, GPU) backend,
prints the run times and saves a figure next to this script.

    python3 examples/c1_initial_value_2d.py
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

Nx = Ny = 128
dx = dy = 0.1e-3  # [m]
kgrid = KGrid(Nx, dx, Ny, dy)
medium = {"sound_speed": 1500.0, "density": 1000.0}  # [m/s], [kg/m^3]
kgrid.make_time(medium["sound_speed"])

ix, iy = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
source = {"p0": (((ix - 57) ** 2 + (iy - 69) ** 2) <= 25).astype(float)}  # disc, 1 Pa

mask = np.zeros((Nx, Ny), dtype=bool)
mask[[63, 82, 37], [63, 50, 89]] = True
sensor = {"mask": mask, "record": ("p", "p_final")}

backends = ["numpy"]
try:
    import mlx.core  # noqa: F401

    backends.append("mlx")
except ImportError:
    pass

results = {}
for name in backends:
    t0 = time.perf_counter()
    results[name] = kspace_first_order_2d(kgrid, medium, source, sensor, backend=name)
    print(f"{name}: {kgrid.Nt} steps on {Nx} x {Ny} in {time.perf_counter() - t0:.2f} s")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
t_us = kgrid.t_array * 1e6
for name, out in results.items():
    for i, trace in enumerate(out["p"]):
        ax1.plot(t_us, trace, "-" if name == "numpy" else "--", label=f"{name}, sensor {i + 1}")
ax1.set(xlabel="t [µs]", ylabel="p [Pa]", title="Pressure at the sensors")
ax1.legend(fontsize=7)
extent = 1e3 * np.array([kgrid.x_vec[0], kgrid.x_vec[-1], kgrid.y_vec[0], kgrid.y_vec[-1]])
im = ax2.imshow(results["numpy"]["p_final"].T, origin="lower", cmap="RdBu_r", extent=extent)
ax2.set(xlabel="x [mm]", ylabel="y [mm]", title="p_final (numpy)")
fig.colorbar(im, ax=ax2, label="Pa")
fig.tight_layout()
out_png = Path(__file__).with_suffix(".png")
fig.savefig(out_png, dpi=120)
print(f"figure: {out_png}")
