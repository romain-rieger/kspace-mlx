"""Case builder of the production case (Phase 6a, S1-S3): planar piston, water, Sylgard 184 sample, air.

docs/progress/phase-6.md. References: polynomials of Bilaniuk & Wong (1993) and Kell (1975);
balance table and formulas of Romain's k-Wave parameter script; analytical sample profiles.
"""

import numpy as np
import pytest

from examples.sylgard_absorber.case import (
    GEOMETRIES,
    Params,
    build_case,
    fft_friendly_size,
    power_at,
    water_properties,
)


def test_water_properties_match_the_polynomials():
    """S1: 18.5 degC gives Romain's values (1477.7 m/s, 998.5 kg/m^3); 22.25 degC about 1489 m/s."""
    c, rho = water_properties(18.5)
    assert c == pytest.approx(1477.7, abs=0.05) and rho == pytest.approx(998.5, abs=0.05)
    T = 22.25
    c_ref = 1402.388 + 5.03830 * T - 5.81090e-2 * T**2 + 3.3432e-4 * T**3 - 1.47797e-6 * T**4 + 3.1419e-9 * T**5
    rho_ref = (999.842594 + 6.793952e-2 * T - 9.095290e-3 * T**2 + 1.001685e-4 * T**3
               - 1.120083e-6 * T**4 + 6.536332e-9 * T**5)
    c, rho = water_properties(T)
    assert c == pytest.approx(c_ref, rel=1e-9) and rho == pytest.approx(rho_ref, rel=1e-9)
    assert c == pytest.approx(1489, abs=1)


def test_operating_point():
    """S2: 165 mVpp -> 3.5797 W (linear interpolation of the table); k V^2 fit at 150 mVpp -> 2.586 W."""
    prod = Params.production()
    assert power_at(prod) == pytest.approx(2.992689720 + 0.6 * (3.970974678 - 2.992689720), rel=1e-9)
    assert power_at(prod) == pytest.approx(3.5797, abs=1e-4)
    old = Params.romain_2026_12()
    assert power_at(old) == pytest.approx(2.586, abs=1e-3)
    c, rho = water_properties(prod.T_water)
    area = np.pi * (prod.D_tx / 2) ** 2
    assert prod.u0 == pytest.approx(np.sqrt(2 * power_at(prod) / (rho * c * area)), rel=1e-12)


@pytest.mark.parametrize("n_min, n_pml, n", [(1867, 40, 1880), (7, 0, 7), (11, 0, 12), (101, 20, 105)])
def test_fft_friendly_size(n_min, n_pml, n):
    """S3: smallest n >= n_min whose n + n_pml has no prime factor above 7 (example of Romain's taille_fft.m)."""
    assert fft_friendly_size(n_min, n_pml) == n


def _profile_inside(p, geometry, z, r):
    """Analytical Sylgard profile (Romain's geometrie_plot.m), with the same tolerance."""
    tol = 1e-9
    r30, r34 = p.D_entree / 2, p.D_collerette / 2
    z_back = p.z_face + p.H_corps + p.H_collerette
    inside = ((z >= p.z_face - tol) & (z < p.z_face + p.H_corps - tol) & (r <= r30 + tol)) | (
        (z >= p.z_face + p.H_corps - tol) & (z < z_back - tol) & (r <= r34 + tol))
    if geometry == "entree_pyr":
        f = p.pyr_h * (1 - 2 * np.abs(r / p.pyr_b - np.round(r / p.pyr_b)))
        inside |= (r <= r30 + tol) & (z >= p.z_face - f - tol) & (z < p.z_face - tol)
    elif geometry == "sortie_cone":
        g = (r34 - r) * np.tan(np.radians(p.cone_beta))
        inside |= (r <= r34 + tol) & (z >= z_back - tol) & (z < z_back + g - tol)
    elif geometry == "sortie_nerv":
        h = p.nerv_pas / 2 * np.tan(np.radians(p.nerv_beta))
        g = h * (1 - np.abs(2 * np.mod(r / p.nerv_pas, 1) - 1))
        inside |= (r <= r34 + tol) & (z >= z_back - tol) & (z < z_back + g - tol)
    return inside


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_case_layout(geometry):
    """S3: grid sizes, piston plane, sample profile, air, Dirichlet mask and sensor groups."""
    p = Params.romain_2026_12()
    case = build_case(p, geometry=geometry, n_cycles=20, alpha_1MHz=2.0, with_sample=True, dx=0.3e-3)
    kgrid, med, src, sen, info = case["kgrid"], case["medium"], case["source"], case["sensor"], case["info"]
    assert all(max(_prime_factors(n + m)) <= 7 for n, m in ((kgrid.Nx, 2 * p.pml), (kgrid.Ny, p.pml)))
    z, r = info["z_grid"], info["r_grid"]
    assert z[info["i_src"]] == 0.0 and r[0] == 0.0
    Z, R = np.meshgrid(z, r, indexing="ij")
    pdms = _profile_inside(p, geometry, Z, R)
    z_back = p.z_face + p.H_corps + p.H_collerette
    air = ((Z >= p.z_face + p.h_immersion - 1e-9) & (R > p.D_entree / 2 + 1e-9)) | (Z >= z_back - 1e-9)
    air &= ~pdms
    assert np.array_equal(info["material"] == 1, pdms) and np.array_equal(info["material"] == 2, air)
    assert np.array_equal(src["p_mask"], air) and src["p_mode"] == "dirichlet" and not np.any(src["p"])
    assert np.all(med["sound_speed"][pdms] == p.c_pdms) and np.all(med["density"][pdms] == p.rho_pdms)
    c_w, rho_w = water_properties(p.T_water)
    assert np.all(med["sound_speed"][~pdms] == c_w) and np.all(med["density"][~pdms] == rho_w)
    assert np.all(med["alpha_coeff"][pdms] == 2.0) and not np.any(med["alpha_coeff"][~pdms])
    piston = np.zeros_like(pdms)
    piston[info["i_src"], r <= p.D_tx / 2 + 1e-9] = True
    assert np.array_equal(src["u_mask"], piston) and src["u_mode"] == "additive"
    n_b = round(20 / p.f0 / kgrid.dt)
    assert np.count_nonzero(src["ux"]) <= n_b and np.max(np.abs(src["ux"])) <= p.u0
    assert kgrid.dt == pytest.approx(p.cfl * 0.3e-3 / c_w, rel=1e-15)
    for name in ("axe", "Sin", "Sface", "Sout", "lat", "tx"):
        assert np.all(sen["mask"][info["groups"][name]]), name
    assert set(sen["record"]) == {"p", "u_non_staggered", "p_max_all", "p_final", "u_final"}


def test_reference_case_has_water_only():
    """REF case (with_sample=False): water everywhere, no Dirichlet source, same dt and Nt as with the sample."""
    p = Params.production()
    ref = build_case(p, geometry="plan", n_cycles=20, alpha_1MHz=0.0, with_sample=False, dx=0.3e-3)
    smp = build_case(p, geometry="plan", n_cycles=20, alpha_1MHz=2.0, with_sample=True, dx=0.3e-3)
    assert not np.any(ref["info"]["material"]) and "p_mask" not in ref["source"]
    assert ref["kgrid"].dt == smp["kgrid"].dt and ref["kgrid"].Nt == smp["kgrid"].Nt
    assert np.ndim(ref["medium"]["sound_speed"]) == 0 or np.ptp(ref["medium"]["sound_speed"]) == 0


def _prime_factors(n):
    out, d = [], 2
    while d * d <= n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1
    return out + ([n] if n > 1 else [])
