"""Production case of kspace-mlx (Phase 6a): planar piston, water, Sylgard 184 sample, air.

Axisymmetric k-Wave model of an ultrasound absorber test: a 1 MHz planar piston
(Panametrics V394-SU, diameter 28.575 mm) radiates in water towards a Sylgard 184
sample (body of diameter 30 mm and length 15 mm, flange of diameter 34 mm and
length 3.5 mm, front face 157 mm from the piston, immersed over 2 mm). Air (above
the water surface and behind the sample) is a free surface: Dirichlet p = 0 on the
air cells, which keep the water properties. Optional textures: rings on the front
face (``entree_pyr``), a cone (``sortie_cone``) or V grooves (``sortie_nerv``) on
the back face. Coordinates: x = z (axis of revolution, z = 0 on the piston), y = r.

This module rebuilds, parameter by parameter, the k-Wave inputs of Romain Rieger's
MATLAB scripts (``parametres_simu.m``, ``lancer_cas.m``, ``geometrie_plot.m``,
``taille_fft.m``; docs/progress/phase-6.md, task 1), with the water temperature,
the operating voltage and the power as parameters. The geometry follows the
current drawing of the sample; it may change.

Units: SI. References: Bilaniuk & Wong, JASA 93(3) 1609 (1993) (sound speed of
water); Kell, J. Chem. Eng. Data 20(1) 97 (1975) (density of water).
"""

import json
import os
from dataclasses import dataclass, field, replace

import numpy as np

from kspace_mlx.grid import KGrid

from . import source_fit

GEOMETRIES = ("plan", "entree_pyr", "sortie_cone", "sortie_nerv")
TOL = 1e-9  # tolerance on the coordinates [m], as in the MATLAB scripts

# Radiation-force balance: peak-to-peak voltage [mVpp] -> acoustic power during the burst [W]
V_TABLE = np.array([25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300], dtype=float)
W_TABLE = np.array([0.081796914, 0.350306259, 0.790022524, 1.394392424, 2.130838503, 2.992689720,
                    3.970974678, 4.933488488, 6.032471065, 7.218566028, 8.494573514, 9.866531966])


def mround(x):
    """MATLAB round (halves away from zero), so that indices match the MATLAB scripts."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def water_properties(T):
    """(c [m/s], rho [kg/m^3]) of pure water at T [degC]: Bilaniuk & Wong (1993), Kell (1975)."""
    c = 1402.388 + 5.03830 * T - 5.81090e-2 * T**2 + 3.3432e-4 * T**3 - 1.47797e-6 * T**4 + 3.1419e-9 * T**5
    rho = (999.842594 + 6.793952e-2 * T - 9.095290e-3 * T**2 + 1.001685e-4 * T**3
           - 1.120083e-6 * T**4 + 6.536332e-9 * T**5)
    return c, rho


def fft_friendly_size(n_min, n_pml):
    """Smallest n >= n_min such that n + n_pml has no prime factor above 7."""
    n = int(n_min)
    while _largest_prime_factor(n + n_pml) > 7:
        n += 1
    return n


def _largest_prime_factor(n):
    best, d = 1, 2
    while d * d <= n:
        while n % d == 0:
            best, n = d, n // d
        d += 1
    return max(best, n) if n > 1 else best


@dataclass(frozen=True)
class Params:
    """Physical and numerical parameters (names and defaults of ``parametres_simu.m``)."""

    T_water: float = 18.5  # [degC]
    V_star: float = 150.0  # operating voltage [mVpp]
    power_mode: str = "fit"  # "fit": W = k V^2 (least squares through 0); "interp": linear in the table
    # Sylgard 184
    rho_pdms: float = 1030.0
    c_pdms: float = 1050.0
    # transducer and burst
    f0: float = 1e6
    D_tx: float = 28.575e-3
    tukey_alpha: float = 0.20
    # fitted source (phase 6c): tapered disc of radius source_a and edge width source_delta [m];
    # None: uniform disc of diameter D_tx. The fitted values are private (with_fitted_source).
    source_a: float = None
    source_delta: float = None
    # geometry [m]
    z_face: float = 157e-3
    D_entree: float = 30e-3
    H_corps: float = 15e-3
    D_collerette: float = 34e-3
    H_collerette: float = 3.5e-3
    h_immersion: float = 2e-3
    pyr_b: float = 3e-3
    pyr_h: float = 7.5e-3
    cone_beta: float = 30.0  # [deg]
    nerv_pas: float = 4e-3
    nerv_beta: float = 30.0  # [deg]
    # control surfaces and grid extent [m]
    dz_Sin: float = 20e-3
    dz_apres: float = 10e-3
    z_min: float = -1e-3
    # numerics
    cfl: float = 0.3
    pml: int = 20
    marge_t: float = 10e-6
    marge_piegeage: float = 50e-6
    notes: tuple = field(default=())

    @classmethod
    def romain_2026_12(cls):
        """Values of Romain's ``parametres_simu.m`` (2026-12): 18.5 degC, 150 mVpp, k V^2 fit (2.59 W)."""
        return cls()

    @classmethod
    def production(cls):
        """Romain's decisions of 2026-12-09: water at 22.25 degC, 165 mVpp, power interpolated in the table."""
        return cls(T_water=22.25, V_star=165.0, power_mode="interp")

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def u0(self):
        """Piston velocity amplitude from W = rho c u0^2 A / 2 [m/s]."""
        c, rho = water_properties(self.T_water)
        return float(np.sqrt(2 * power_at(self) / (rho * c * np.pi * (self.D_tx / 2) ** 2)))


def power_at(p):
    """Acoustic power at the operating voltage [W]."""
    if p.power_mode == "fit":
        k = np.sum(W_TABLE * V_TABLE**2) / np.sum(V_TABLE**4)
        return float(k * p.V_star**2)
    if p.power_mode == "interp":
        return float(np.interp(p.V_star, V_TABLE, W_TABLE))
    raise ValueError(f"unknown power_mode {p.power_mode!r}")


def with_fitted_source(p, path=None):
    """``p`` with the source of the JSON file ``path`` (keys ``a``, ``delta`` in m).

    ``path`` defaults to the environment variable ``SYLGARD_SOURCE_FILE``. The file holds
    values fitted on unpublished measurements and stays out of the repository.
    """
    path = path or os.environ.get("SYLGARD_SOURCE_FILE")
    if not path:
        raise ValueError("no source file: give a path or set SYLGARD_SOURCE_FILE")
    with open(path) as f:
        q = json.load(f)
    return p.with_(source_a=float(q["a"]), source_delta=float(q["delta"]))


def _derived(p):
    r30, r34 = p.D_entree / 2, p.D_collerette / 2
    cone_h = r34 * np.tan(np.radians(p.cone_beta))
    nerv_h = p.nerv_pas / 2 * np.tan(np.radians(p.nerv_beta))
    d = {"r30": r30, "r34": r34, "R_tx": p.D_tx / 2, "H_total": p.H_corps + p.H_collerette,
         "h_avant_max": p.pyr_h, "h_arriere_max": max(cone_h, nerv_h)}
    d["z_arriere"] = p.z_face + d["H_total"]
    d["z_surface_eau"] = p.z_face + p.h_immersion
    d["Rc"] = r34 + 3e-3
    d["z_Sin"] = p.z_face - d["h_avant_max"] - p.dz_Sin
    d["z_Sface"] = p.z_face - d["h_avant_max"] - 1e-3
    d["z_Sout"] = d["z_arriere"] + d["h_arriere_max"] + p.dz_apres
    d["z_max"] = d["z_Sout"] + 2e-3
    d["r_max"] = d["Rc"] + 4e-3
    return d


def sample_mask(p, geometry, Z, R):
    """Cells occupied by the Sylgard (profile of ``geometrie_plot.m``)."""
    d = _derived(p)
    r30, r34, z_back = d["r30"], d["r34"], d["z_arriere"]
    body = (Z >= p.z_face - TOL) & (Z < p.z_face + p.H_corps - TOL) & (R <= r30 + TOL)
    flange = (Z >= p.z_face + p.H_corps - TOL) & (Z < z_back - TOL) & (R <= r34 + TOL)
    m = body | flange
    if geometry == "plan":
        pass
    elif geometry == "entree_pyr":
        f = p.pyr_h * (1 - 2 * np.abs(R / p.pyr_b - mround(R / p.pyr_b)))
        m |= (R <= r30 + TOL) & (Z >= p.z_face - f - TOL) & (Z < p.z_face - TOL)
    elif geometry == "sortie_cone":
        g = (r34 - R) * np.tan(np.radians(p.cone_beta))
        m |= (R <= r34 + TOL) & (Z >= z_back - TOL) & (Z < z_back + g - TOL)
    elif geometry == "sortie_nerv":
        h = p.nerv_pas / 2 * np.tan(np.radians(p.nerv_beta))
        g = h * (1 - np.abs(2 * np.mod(R / p.nerv_pas, 1) - 1))
        m |= (R <= r34 + TOL) & (Z >= z_back - TOL) & (Z < z_back + g - TOL)
    else:
        raise ValueError(f"unknown geometry {geometry!r}")
    return m


def tukey(n, a):
    """Tukey window of n points, cosine ramps over the fraction a (formula of ``lancer_cas.m``)."""
    w = np.ones(n)
    if a <= 0 or n < 2:
        return w
    x = np.arange(n) / (n - 1)
    m1, m2 = x < a / 2, x > 1 - a / 2
    w[m1] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[m1] - a / 2)))
    w[m2] = 0.5 * (1 + np.cos(2 * np.pi / a * (x[m2] - 1 + a / 2)))
    return w


def build_case(p, geometry="plan", n_cycles=20, alpha_1MHz=2.0, with_sample=True, dx=0.1e-3):
    """k-Wave inputs of one case (``lancer_cas.m``): kgrid, medium, source, sensor, options, info.

    ``with_sample=False`` gives the reference case (water everywhere, same dt and Nt).
    ``info``: z_grid, r_grid [m], i_src (0-based axial index of the piston), material map
    (0 water, 1 Sylgard, 2 air) and the sensor groups as (rows, cols) index arrays.
    """
    d = _derived(p)
    c_w, rho_w = water_properties(p.T_water)
    Nx = fft_friendly_size(int(np.ceil((d["z_max"] - p.z_min) / dx)) + 1, 2 * p.pml)
    Nr = fft_friendly_size(int(np.ceil(d["r_max"] / dx)) + 1, p.pml)
    kgrid = KGrid(Nx, dx, Nr, dx)
    i_src = int(mround(-p.z_min / dx))  # 0-based (MATLAB: round(-z_min/dx) + 1)
    z = (np.arange(Nx) - i_src) * dx
    r = np.arange(Nr) * dx
    Z, R = np.meshgrid(z, r, indexing="ij")

    material = np.zeros((Nx, Nr), dtype=np.uint8)
    if with_sample:
        material[(Z >= d["z_surface_eau"] - TOL) & (R > d["r30"] + TOL)] = 2
        material[Z >= d["z_arriere"] - TOL] = 2
        material[sample_mask(p, geometry, Z, R)] = 1
    c = np.full((Nx, Nr), c_w)
    rho = np.full((Nx, Nr), rho_w)
    alpha = np.zeros((Nx, Nr))
    c[material == 1], rho[material == 1] = p.c_pdms, p.rho_pdms
    if with_sample:
        alpha[material == 1] = alpha_1MHz / (p.f0 / 1e6) ** 2
    medium = {"sound_speed": c, "density": rho}
    if np.any(alpha > 0):
        medium["alpha_coeff"], medium["alpha_power"] = alpha, 2.0

    dt = p.cfl * dx / c_w
    t_end = (2 * p.z_face / c_w + 2 * (d["H_total"] + d["h_arriere_max"]) / p.c_pdms
             + n_cycles / p.f0 + p.marge_t + p.marge_piegeage)
    Nt = int(mround(t_end / dt)) + 1
    kgrid.set_time(Nt, dt)
    t = np.arange(Nt) * dt

    n_b = int(mround(n_cycles / p.f0 / dt))
    signal = np.zeros(Nt)
    signal[:n_b] = p.u0 * np.sin(2 * np.pi * p.f0 * t[:n_b]) * tukey(n_b, p.tukey_alpha)
    u_mask = np.zeros((Nx, Nr), dtype=bool)
    if (p.source_a is None) != (p.source_delta is None):
        raise ValueError("source_a and source_delta must be given together")
    if p.source_a is None:
        u_mask[i_src, r <= d["R_tx"] + TOL] = True
        ux = signal[None, :]
    else:  # tapered disc: one signal per point, amplitude from the same power
        # TOL: a sharp edge lying on a cell keeps it, as for the uniform piston
        w = source_fit.tapered_disc(p.source_a + (TOL if p.source_delta == 0 else 0), p.source_delta)(r)
        u_mask[i_src, w > 0] = True
        U = source_fit.velocity_for_power(power_at(p), p.source_a, p.source_delta, c_w, rho_w)
        ux = w[w > 0, None] * (U / p.u0 * signal)[None, :]
    source = {"u_mask": u_mask, "ux": ux, "u_mode": "additive"}
    if np.any(material == 2):
        source.update(p_mask=material == 2, p=np.zeros((1, Nt)), p_mode="dirichlet")

    iz = lambda zz: int(mround(zz / dx)) + i_src  # noqa: E731
    ir = lambda rr: np.flatnonzero(r <= rr + TOL)  # noqa: E731
    i_Sin, i_Sface, i_Sout = iz(d["z_Sin"]), iz(d["z_Sface"]), iz(d["z_Sout"])
    i_Rc = int(np.flatnonzero(r >= d["Rc"] - TOL)[0])
    if i_Sout >= Nx or i_Rc >= Nr:
        raise ValueError("control surface outside the grid")
    rows = lambda i, cols: np.full(cols.size, i)  # noqa: E731
    groups = {
        "axe": (np.arange(i_src + 1, i_Sout + 1), np.zeros(i_Sout - i_src, dtype=int)),
        "Sin": (rows(i_Sin, ir(d["Rc"])), ir(d["Rc"])),
        "Sface": (rows(i_Sface, ir(d["r30"])), ir(d["r30"])),
        "Sout": (rows(i_Sout, ir(d["Rc"])), ir(d["Rc"])),
        "lat": (np.arange(i_Sin, i_Sout + 1), np.full(i_Sout - i_Sin + 1, i_Rc)),
        "tx": (rows(i_src + 2, ir(d["R_tx"])), ir(d["R_tx"])),
    }
    mask = np.zeros((Nx, Nr), dtype=bool)
    for g in groups.values():
        mask[g] = True
    sensor = {"mask": mask, "record": ("p", "u_non_staggered", "p_max_all", "p_final", "u_final")}
    options = {"pml_size": p.pml, "pml_inside": False}
    info = {"z_grid": z, "r_grid": r, "i_src": i_src, "material": material, "groups": groups,
            "derived": d, "t_end": t_end, "power_W": power_at(p), "c_water": c_w, "rho_water": rho_w}
    return {"kgrid": kgrid, "medium": medium, "source": source, "sensor": sensor, "options": options, "info": info}


def reference_points(case):
    """A few sensor points for the k-Wave reference files (< 5 MB each): (row, col) indices.

    On the axis at z = 100, 140, 150 mm and 1 mm in front of the sample; inside the sample
    (z = 165 mm); in the plane S_in at r = 10 mm; on the lateral wall at the water surface;
    on the piston face (tx plane) at r = 5 mm.
    """
    info = case["info"]
    z, r, d = info["z_grid"], info["r_grid"], info["derived"]
    dx = z[1] - z[0]
    iz = lambda zz: int(mround(zz / dx)) + info["i_src"]  # noqa: E731
    ir = lambda rr: int(mround(rr / dx))  # noqa: E731
    lat_rows, lat_col = info["groups"]["lat"]
    pts = [(iz(100e-3), 0), (iz(140e-3), 0), (iz(150e-3), 0), (iz(d["z_Sface"]), 0), (iz(165e-3), 0),
           (iz(d["z_Sin"]), ir(10e-3)), (iz(d["z_surface_eau"]), int(lat_col[0])), (info["i_src"] + 2, ir(5e-3))]
    return pts


def export_inputs(case, path, points=None, record=None):
    """Write the k-Wave inputs of a case to HDF5 for matlab/ref_P6.m (datasets in MATLAB order).

    ``points``: sensor points (default: ``reference_points``); ``record``: recorded quantities
    (default: those of the case).
    """
    import h5py

    kgrid, med, src = case["kgrid"], case["medium"], case["source"]
    mask = np.zeros_like(case["sensor"]["mask"])
    for i, j in points if points is not None else reference_points(case):
        mask[i, j] = True
    rec = record if record is not None else case["sensor"]["record"]
    with h5py.File(path, "w") as h:
        for k, v in (("Nx", kgrid.Nx), ("Ny", kgrid.Ny), ("dx", kgrid.dx), ("dt", kgrid.dt), ("Nt", kgrid.Nt),
                     ("pml_size", case["options"]["pml_size"]), ("pml_inside", int(case["options"]["pml_inside"]))):
            h[k] = v
        for k, v in med.items():
            h[k] = np.asarray(v, dtype=float).T
        for k, v in src.items():
            if isinstance(v, str):
                h[k] = v
            else:
                v = np.asarray(v)
                h[k] = (v.astype(np.uint8) if v.dtype == bool else v.astype(float)).T
        h["sensor_mask"] = mask.astype(np.uint8).T
        h["record"] = ",".join(rec)


def truncate(case, t_end):
    """Stop the case at t_end [s] (Nt = round(t_end / dt) + 1, source signals cut), in place."""
    kgrid = case["kgrid"]
    nt = int(mround(t_end / kgrid.dt)) + 1
    if nt > kgrid.Nt:
        raise ValueError(f"t_end = {t_end} s is beyond the case duration")
    kgrid.set_time(nt, kgrid.dt)
    for k in ("ux", "p"):
        if k in case["source"]:
            case["source"][k] = case["source"][k][:, :nt]
    return case
