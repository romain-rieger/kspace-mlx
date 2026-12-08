"""Line velocity source representing a planar transducer in 2D (Phase 2).

A strip of width 2a = 6 mm radiates a 1 MHz tone burst (10 cycles, Tukey
window) into water, as a velocity source (``u_mode='additive'``: a free force
dipole, see docs/formulation.md §4). Records the pressure on the axis and the
field maximum ``p_max_all``; prints the plane-wave estimate rho0 c0 u0 and the
run times; saves a figure next to this script.

    python3 examples/line_source_2d.py [numpy|mlx]
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

backend = sys.argv[1] if len(sys.argv) > 1 else "mlx"
c0, rho0, f0, u0 = 1482.0, 998.0, 1e6, 0.05  # [m/s], [kg/m^3], [Hz], [m/s]
Nx, Ny, dx = 344, 216, 0.1e-3  # 15 points per wavelength; 384 x 256 with the PML (FFT-friendly)
kgrid = KGrid(Nx, dx, Ny, dx)
kgrid.make_time(c0, cfl=0.3, t_end=1.2 * Nx * dx / c0)

n_cycles, ratio = 10, 0.2
nb = int(round(n_cycles / f0 / kgrid.dt))
x = np.arange(nb) / (nb - 1)
w = np.ones(nb)
lo, hi = x < ratio / 2, x > 1 - ratio / 2
w[lo] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[lo] - ratio / 2)))
w[hi] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[hi] - 1 + ratio / 2)))
signal = u0 * np.sin(2 * np.pi * f0 * np.arange(nb) * kgrid.dt) * w

a_cells = 30  # half width 3 mm
strip = np.zeros((Nx, Ny), dtype=bool)
strip[10, Ny // 2 - a_cells : Ny // 2 + a_cells + 1] = True
source = {"u_mask": strip, "ux": signal[None, :], "u_mode": "additive"}

axis_points = np.arange(20, Nx - 20, 20)
mask = np.zeros((Nx, Ny), dtype=bool)
mask[axis_points, Ny // 2] = True
sensor = {"mask": mask, "record": ("p", "p_max_all")}

t0 = time.perf_counter()
out = kspace_first_order_2d(
    kgrid, {"sound_speed": c0, "density": rho0}, source, sensor, backend=backend, pml_inside=False
)
print(f"{backend}: {kgrid.Nt} steps on {Nx} x {Ny} (+ PML) in {time.perf_counter() - t0:.2f} s")
z0_mm = (axis_points[0] - 10) * dx * 1e3
print(f"rho0 c0 u0 = {rho0 * c0 * u0 / 1e3:.1f} kPa; on-axis max|p| at {z0_mm:.0f} mm: {np.abs(out['p'][0]).max() / 1e3:.1f} kPa")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
z_mm = (axis_points - 10) * dx * 1e3
ax1.plot(z_mm, np.abs(out["p"]).max(axis=1) / 1e3, "o-")
ax1.axhline(rho0 * c0 * u0 / 1e3, ls="--", c="k", label="ρ0 c0 u0")
ax1.set(xlabel="distance from the source [mm]", ylabel="max |p| [kPa]", title="On-axis pressure")
ax1.legend()
extent = 1e3 * np.array([kgrid.x_vec[0], kgrid.x_vec[-1], kgrid.y_vec[0], kgrid.y_vec[-1]])
im = ax2.imshow(out["p_max_all"].T / 1e3, origin="lower", cmap="viridis", extent=extent)
ax2.set(xlabel="x [mm]", ylabel="y [mm]", title=f"p_max_all ({backend})")
fig.colorbar(im, ax=ax2, label="kPa")
fig.tight_layout()
path = Path(__file__).with_name("line_source_2d.png")
fig.savefig(path, dpi=120)
print(f"figure: {path}")
