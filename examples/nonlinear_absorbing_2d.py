"""Harmonics of a plane wave: nonlinearity and power-law absorption (Phase 7).

A full-width line pressure source (1 MHz, 2 MPa) radiates a plane wave in a tissue-like
medium (generic literature values: B/A = 7, alpha = 0.5 dB/(MHz^1.1 cm)). Prints the
amplitudes of harmonics 1-3 at 20 and 40 mm and saves a figure next to this script.

    python3 examples/nonlinear_absorbing_2d.py [numpy|mlx]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

backend = sys.argv[1] if len(sys.argv) > 1 else "mlx"
c0, f0, p0, dx = 1500.0, 1e6, 2e6, 50e-6
Nx, Ny, i_src = 960, 4, 60
kgrid = KGrid(Nx, dx, Ny, dx)
kgrid.set_time(int((45e-3 / c0 + 10 / f0) / (0.1 * dx / c0)), 0.1 * dx / c0)
t = np.arange(kgrid.Nt) * kgrid.dt
p_mask, mask = np.zeros((Nx, Ny), dtype=bool), np.zeros((Nx, Ny), dtype=bool)
p_mask[i_src] = True
distances = np.array([20e-3, 40e-3])
mask[i_src + np.rint(distances / dx).astype(int), 0] = True
ramp = 0.5 * (1 - np.cos(np.pi * np.clip(t * f0 / 3, 0, 1)))
medium = {"sound_speed": c0, "density": 1000.0, "BonA": 7.0, "alpha_coeff": 0.5, "alpha_power": 1.1}
p = kspace_first_order_2d(kgrid, medium, {"p_mask": p_mask, "p": (p0 * ramp * np.sin(2 * np.pi * f0 * t))[None, :]},
                          {"mask": mask}, pml_size=(40, 0), backend=backend)["p"].astype(float)

last = t > t[-1] - 4 / f0
M = np.stack([fun(2 * np.pi * n * f0 * t[last]) for n in range(1, 7) for fun in (np.sin, np.cos)], axis=1)
coef, *_ = np.linalg.lstsq(M, p[:, last].T, rcond=None)
amplitude = np.hypot(coef[0::2], coef[1::2])  # (harmonic, distance)
for d, a in zip(distances, amplitude.T):
    print(f"{d * 1e3:.0f} mm: harmonics 1-3 = {a[0] / 1e6:.3f}, {a[1] / 1e6:.3f}, {a[2] / 1e6:.3f} MPa")

fig, ax = plt.subplots(figsize=(8, 4))
for d, trace in zip(distances, p):
    ax.plot((t[last] - t[last][0]) * 1e6, trace[last] / 1e6, label=f"{d * 1e3:.0f} mm")
ax.set(xlabel="t [µs]", ylabel="p [MPa]", title=f"Last four periods ({backend})")
ax.legend()
fig.tight_layout()
path = Path(__file__).with_name("nonlinear_absorbing_2d.png")
fig.savefig(path, dpi=120)
print(f"figure: {path}")
