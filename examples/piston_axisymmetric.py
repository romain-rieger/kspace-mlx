"""Planar piston transducer in water, axisymmetric solver (Phase 4).

A circular piston of diameter 28.575 mm (the target case of CLAUDE.md) radiates
a 1 MHz continuous wave, switched on with a raised-cosine ramp, into water at
18.5 degC. The source is a velocity disc (``u_mask``, ``ux``,
``u_mode='additive'``) on one axial plane; with the mask r_j <= N_a dr it
radiates as a piston of radius (N_a + 1/2) dr (docs/formulation.md §5, test
AS2). The on-axis amplitude at steady state is compared with the exact
solution for a baffled piston (Kinsler et al., Fundamentals of Acoustics §7.4):

    |p(z)| = 2 P |sin(k (sqrt(z^2 + a^2) - z) / 2)|,

where P is the plane-wave amplitude radiated by the source layer, fitted by
least squares on the axis and compared with rho0 c0 u0.
Close to the piston (z < 30 mm) the axial maxima and minima are under-resolved
with 7.4 points per wavelength; the comparison therefore starts at a^2/(2 lambda).
The script prints the run time and the error on the axis, and saves a figure
next to this script.

    python3 examples/piston_axisymmetric.py [numpy|mlx]
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.solver_as import kspace_first_order_as

backend = sys.argv[1] if len(sys.argv) > 1 else "mlx"
c0, rho0, f0, u0 = 1477.7, 998.5, 1e6, 0.05  # water at 18.5 degC; [m/s], [kg/m^3], [Hz], [m/s]
dx = 0.2e-3  # 7.4 points per wavelength
Nx, Ny = 824, 140  # 165 mm x 28 mm; 864 x 160 = (2^5 3^3) x (2^5 5) with the PML outside
x_src = 10
n_a = 71  # effective radius (71 + 1/2) dx = 14.30 mm, i.e. 28.6 mm diameter
a_eff = (n_a + 0.5) * dx

kgrid = KGrid(Nx, dx, Ny, dx)
kgrid.make_time(c0, cfl=0.3)
t_ramp, n_steady = 5e-6, 8  # ramp duration; periods kept at steady state
kgrid.set_time(int(np.ceil(((Nx - x_src) * dx / c0 + t_ramp + n_steady / f0) / kgrid.dt)), kgrid.dt)
t = np.arange(kgrid.Nt) * kgrid.dt
ramp = 0.5 * (1 - np.cos(np.pi * np.clip(t / t_ramp, 0, 1)))
signal = u0 * ramp * np.sin(2 * np.pi * f0 * t)

disc = np.zeros((Nx, Ny), dtype=bool)
disc[x_src, : n_a + 1] = True
source = {"u_mask": disc, "ux": signal[None, :], "u_mode": "additive"}

axis = np.zeros((Nx, Ny), dtype=bool)
axis[x_src + 1 :, 0] = True
sensor = {"mask": axis, "record": ("p", "p_max_all")}

t0 = time.perf_counter()
out = kspace_first_order_as(
    kgrid, {"sound_speed": c0, "density": rho0}, source, sensor,
    pml_inside=False, pml_size=20, backend=backend,
)
print(f"{backend}: {kgrid.Nt} steps on {Nx} x {Ny} (+ PML) in {time.perf_counter() - t0:.1f} s")

# steady-state amplitude at f0: least squares over the last periods
p = np.asarray(out["p"], dtype=float)
sel = t > t[-1] - n_steady / f0
M = np.stack([np.sin(2 * np.pi * f0 * t[sel]), np.cos(2 * np.pi * f0 * t[sel])], axis=1)
coef, *_ = np.linalg.lstsq(M, p[:, sel].T, rcond=None)
amp = np.hypot(*coef)
z = np.arange(1, Nx - x_src) * dx

k = 2 * np.pi * f0 / c0
shape = 2 * np.abs(np.sin(k * (np.sqrt(z**2 + a_eff**2) - z) / 2))
near = a_eff**2 * f0 / c0
far = (z > 0.5 * near) & (z < (Nx - x_src - 30) * dx)  # leaves the end of the grid out
P = np.sum(amp[far] * shape[far]) / np.sum(shape[far] ** 2)  # least-squares plane-wave amplitude
err = np.abs(amp - P * shape)[far].max() / (2 * P)
print(f"plane-wave amplitude P = {P / 1e3:.1f} kPa (rho0 c0 u0 = {rho0 * c0 * u0 / 1e3:.1f} kPa)")
print(f"a^2/lambda = {near * 1e3:.1f} mm; on-axis error for z in [{0.5 * near * 1e3:.0f}, "
      f"{z[far][-1] * 1e3:.0f}] mm: max |p - p_exact| / (2 P) = {err:.1e}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5))
ax1.plot(z * 1e3, amp / 1e3, label=f"kspace-mlx ({backend})")
ax1.plot(z * 1e3, P * shape / 1e3, "--k", lw=1, label="exact (baffled piston)")
ax1.axvline(near * 1e3, c="0.6", ls=":", label="a²/λ")
ax1.set(xlabel="z [mm]", ylabel="|p| at f0 [kPa]", title="On-axis amplitude at steady state")
ax1.legend(loc="lower right")
pm = np.asarray(out["p_max_all"], dtype=float)
full = np.concatenate([pm[:, :0:-1], pm], axis=1)  # mirror about the axis for display
r_max = (Ny - 1) * dx * 1e3
im = ax2.imshow(full.T / 1e3, origin="lower", cmap="viridis", aspect="auto",
                extent=[-x_src * dx * 1e3, (Nx - 1 - x_src) * dx * 1e3, -r_max, r_max])
ax2.set(xlabel="z [mm]", ylabel="r [mm]", title="p_max_all (mirrored about the axis)")
fig.colorbar(im, ax=ax2, label="kPa")
fig.tight_layout()
path = Path(__file__).with_name("piston_axisymmetric.png")
fig.savefig(path, dpi=120)
print(f"figure: {path}")
