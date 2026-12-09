"""Plane wave through a water / PDMS-like layer with Stokes absorption (Phase 3).

A full-width line velocity source (1 MHz, 10-cycle Tukey burst) sends a plane
wave from water (c = 1500 m/s, rho = 1000 kg/m^3) onto a 10 mm layer of a
PDMS-like material (c = 1030 m/s, rho = 1050 kg/m^3, alpha = 3 dB/(MHz^2 cm),
Stokes absorption: generic literature values) backed by water. Prints the
reflection and transmission coefficients at the first face vs plane-wave theory
and saves a figure (pressure traces, p_max_all on the axis) next to this script.

    python3 examples/two_layer_2d.py [numpy|mlx]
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
c1, rho1 = 1500.0, 1000.0  # water
c2, rho2, alpha2 = 1030.0, 1050.0, 3.0  # PDMS-like layer, alpha in dB/(MHz^2 cm)
f0, u0, dx = 1e6, 0.05, 0.1e-3
Nx, Ny = 984, 16  # quasi-1D (periodic along y); 1024 x 16 with the PML
x_src, x_in, x_out = 100, 450, 550  # source, faces of the 10 mm layer
x_a, x_b = 300, 700  # sensors before and after the layer

kgrid = KGrid(Nx, dx, Ny, dx)
kgrid.make_time(c1, cfl=0.3, t_end=1.0 * Nx * dx / c2)
c = np.full((Nx, Ny), c1)
rho = np.full((Nx, Ny), rho1)
alpha = np.zeros((Nx, Ny))
c[x_in:x_out], rho[x_in:x_out], alpha[x_in:x_out] = c2, rho2, alpha2
medium = {"sound_speed": c, "density": rho, "alpha_coeff": alpha, "alpha_power": 2.0, "alpha_mode": "stokes"}

n_cycles, ratio = 10, 0.2
nb = int(round(n_cycles / f0 / kgrid.dt))
x = np.arange(nb) / (nb - 1)
w = np.ones(nb)
lo, hi = x < ratio / 2, x > 1 - ratio / 2
w[lo] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[lo] - ratio / 2)))
w[hi] = 0.5 * (1 + np.cos(2 * np.pi / ratio * (x[hi] - 1 + ratio / 2)))
line = np.zeros((Nx, Ny), dtype=bool)
line[x_src] = True
source = {"u_mask": line, "ux": u0 * (np.sin(2 * np.pi * f0 * np.arange(nb) * kgrid.dt) * w)[None, :]}

mask = np.zeros((Nx, Ny), dtype=bool)
mask[[x_a, x_b], Ny // 2] = True
sensor = {"mask": mask, "record": ("p", "p_max_all")}

t0 = time.perf_counter()
out = kspace_first_order_2d(kgrid, medium, source, sensor, backend=backend, pml_inside=False,
                            pml_size=(20, 0), pml_alpha=(2.0, 0.0))
print(f"{backend}: {kgrid.Nt} steps on {Nx} x {Ny} (+ PML) in {time.perf_counter() - t0:.2f} s")

# separate the pulses at x_a (incident, reflected by the first face) by their arrival times
p_a = out["p"][0].astype(float)
t = np.arange(kgrid.Nt) * kgrid.dt
T = nb * kgrid.dt
inc = p_a * ((t > (x_a - x_src) * dx / c1 - 0.2 * T) & (t < (x_a - x_src) * dx / c1 + 1.2 * T))
t_r = (2 * x_in - x_src - x_a) * dx / c1
ref = p_a * ((t > t_r - 0.2 * T) & (t < t_r + 1.2 * T))
Z1, Z2 = rho1 * c1, rho2 * c2
print(f"first face: |R| = {np.abs(ref).max() / np.abs(inc).max():.4f} "
      f"(plane-wave theory {abs(Z2 - Z1) / (Z2 + Z1):.4f}; O((k dx)^2) bias at a sharp interface, "
      "docs/formulation.md §1)")
loss_db = 20 * np.log10(np.abs(inc).max() / np.abs(out["p"][1]).max())
loss_th = alpha2 * (f0 / 1e6) ** 2 * (x_out - x_in) * dx * 100 - 20 * np.log10(1 - ((Z2 - Z1) / (Z2 + Z1)) ** 2)
print(f"insertion loss of the layer: {loss_db:.2f} dB (absorption + two faces, plane-wave theory: {loss_th:.2f} dB)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(t * 1e6, out["p"][0] / 1e3, label=f"x = {x_a * dx * 1e3:.0f} mm (before)")
ax1.plot(t * 1e6, out["p"][1] / 1e3, label=f"x = {x_b * dx * 1e3:.0f} mm (after)")
ax1.set(xlabel="t [µs]", ylabel="p [kPa]", title="Pressure traces")
ax1.legend()
xm = kgrid.x_vec * 1e3 - kgrid.x_vec[0] * 1e3
ax2.plot(xm, out["p_max_all"][:, Ny // 2] / 1e3)
ax2.axvspan(x_in * dx * 1e3, x_out * dx * 1e3, color="0.85", label="PDMS-like layer")
ax2.set(xlabel="x [mm]", ylabel="max |p| [kPa]", title=f"p_max_all on the axis ({backend})")
ax2.legend()
fig.tight_layout()
path = Path(__file__).with_name("two_layer_2d.png")
fig.savefig(path, dpi=120)
print(f"figure: {path}")
