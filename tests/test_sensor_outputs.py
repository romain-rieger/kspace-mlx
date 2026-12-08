"""Sensor outputs beyond p and p_final (Phase 2, S1-S5). docs/formulation.md §4."""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.operators import shift_half_cell
from kspace_mlx.sensor import fourier_shift_time
from kspace_mlx.solver2d import kspace_first_order_2d

TOL = {"numpy": 1e-12, "mlx": 1e-5}


def _case(Nx=64, Ny=56, Nt=120):
    kgrid = KGrid(Nx, 1e-4, Ny, 8e-5)
    kgrid.make_time(1500.0)
    kgrid.set_time(Nt, kgrid.dt)
    ix, iy = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
    p0 = np.exp(-((ix - 30) ** 2 + (iy - 25) ** 2) / (2 * 3.0**2))
    mask = np.zeros((Nx, Ny), dtype=bool)
    mask[[40, 30, 12, 45], [25, 40, 20, 10]] = True
    medium = {"sound_speed": 1500.0, "density": 1000.0}
    return kgrid, medium, {"p0": p0}, mask


def _run(backend, record, mask=None, **kw):
    kgrid, medium, source, m = _case()
    sensor = {"mask": m if mask is None else mask, "record": record}
    sensor.update(kw.pop("sensor_extra", {}))
    return kspace_first_order_2d(kgrid, medium, source, sensor, backend=backend, pml_size=10, smooth_p0=False, **kw)


def _rel(a, b):
    return np.max(np.abs(np.asarray(a, float) - b)) / np.max(np.abs(b))


def test_p_statistics(backend_name):
    """S1: p_max, p_min, p_rms at the sensors."""
    out = _run(backend_name, ("p", "p_max", "p_min", "p_rms"))
    p = out["p"].astype(float)
    assert out["p_max"].shape == (p.shape[0],)
    assert _rel(out["p_max"], p.max(axis=1)) < TOL[backend_name]
    assert _rel(out["p_min"], p.min(axis=1)) < TOL[backend_name]
    assert _rel(out["p_rms"], np.sqrt(np.mean(p**2, axis=1))) < TOL[backend_name]


@pytest.mark.parametrize("pml_inside", [True, False])
def test_field_extrema(backend_name, pml_inside):
    """S2: p_max_all, p_min_all = extrema over time of the whole (user) field."""
    kgrid, *_ = _case()
    full = np.ones((kgrid.Nx, kgrid.Ny), dtype=bool)
    out = _run(backend_name, ("p", "p_max_all", "p_min_all"), mask=full, pml_inside=pml_inside)
    p = out["p"].astype(float)  # rows in column-major order of the full mask
    pmax = p.max(axis=1).reshape((kgrid.Nx, kgrid.Ny), order="F")
    pmin = p.min(axis=1).reshape((kgrid.Nx, kgrid.Ny), order="F")
    assert out["p_max_all"].shape == (kgrid.Nx, kgrid.Ny)
    assert _rel(out["p_max_all"], pmax) < TOL[backend_name]
    assert _rel(out["p_min_all"], pmin) < TOL[backend_name]


@pytest.mark.parametrize("n, m", [(64, 3), (65, 4)])
def test_half_cell_shift_of_a_sine(backend_name, n, m):
    """S3: F^-1{exp(-i k d/2) F f}(x) = f(x - d/2) for a band-limited sine (u_non_staggered)."""
    from kspace_mlx.backend import get_backend

    be = get_backend(backend_name)
    d = 1e-4
    x = np.arange(n) * d
    k0 = 2 * np.pi * m / (n * d)
    f = np.sin(k0 * x)[:, None] * np.ones((1, 5))
    op = shift_half_cell(KGrid(n, d, 5, d).kx_vec, d, -1)[:, None]
    out = be.to_numpy(be.xp.real(be.ifft(be.asarray(op) * be.fft(be.asarray(f), axis=0), axis=0)))
    ref = np.sin(k0 * (x - d / 2))[:, None] * np.ones((1, 5))
    assert _rel(out, ref) < TOL[backend_name]


def test_u_non_staggered_is_the_shifted_final_velocity(backend_name):
    """S3 (solver level): last column of ux_non_staggered = half-cell shift of ux_final."""
    kgrid, *_ = _case()
    full = np.ones((kgrid.Nx, kgrid.Ny), dtype=bool)
    out = _run(backend_name, ("u_non_staggered", "u_final"), mask=full)
    for comp, axis, d, kvec in (("x", 0, kgrid.dx, kgrid.kx_vec), ("y", 1, kgrid.dy, kgrid.ky_vec)):
        op = shift_half_cell(kvec, d, -1)
        op = op[:, None] if axis == 0 else op[None, :]
        ref = np.real(np.fft.ifft(op * np.fft.fft(out[f"u{comp}_final"].astype(float), axis=axis), axis=axis))
        last = out[f"u{comp}_non_staggered"][:, -1].reshape((kgrid.Nx, kgrid.Ny), order="F")
        assert _rel(last, ref) < 10 * TOL[backend_name], comp


@pytest.mark.parametrize("Nt", [64, 65])
def test_fourier_shift_time(Nt):
    """S4: fourierShift(data, 1/2) along time = band-limited signal at t + dt/2."""
    n = np.arange(Nt)
    m = 5
    data = np.vstack([np.sin(2 * np.pi * m * n / Nt), np.cos(2 * np.pi * 3 * n / Nt)])
    ref = np.vstack([np.sin(2 * np.pi * m * (n + 0.5) / Nt), np.cos(2 * np.pi * 3 * (n + 0.5) / Nt)])
    assert _rel(fourier_shift_time(data, 0.5), ref) < 1e-12


def test_intensity(backend_name):
    """S4: Ix = p * fourierShift(ux_non_staggered, 1/2), Ix_avg = time mean; p and u not returned unless asked."""
    out = _run(backend_name, ("I", "I_avg"))
    full = _run(backend_name, ("p", "u_non_staggered"))
    for c in ("x", "y"):
        I = full["p"].astype(float) * fourier_shift_time(full[f"u{c}_non_staggered"].astype(float), 0.5)
        assert _rel(out[f"I{c}"], I) < 10 * TOL[backend_name]
        assert _rel(out[f"I{c}_avg"], I.mean(axis=1)) < 10 * TOL[backend_name]
    assert set(out) == {"Ix", "Iy", "Ix_avg", "Iy_avg"}


def test_record_start_index(backend_name):
    """S5: record_start_index (1-based, as in k-Wave) keeps the last Nt - start + 1 steps."""
    full = _run(backend_name, ("p", "u", "p_max"))
    start = 31
    part = _run(backend_name, ("p", "u", "p_max"), sensor_extra={"record_start_index": start})
    assert part["p"].shape[1] == full["p"].shape[1] - start + 1
    np.testing.assert_array_equal(part["p"], full["p"][:, start - 1 :])
    np.testing.assert_array_equal(part["ux"], full["ux"][:, start - 1 :])
    np.testing.assert_array_equal(part["p_max"], full["p"][:, start - 1 :].max(axis=1))


@pytest.mark.gpu
def test_p_rms_float32_over_a_long_record():
    """S1 (after /ship): float32 p_rms over Nt = 26 000 steps stays within 2e-6 of the
    float64 value and within 1e-5 of k-Wave's running formula sqrt((r^2 (n-1) + p^2) / n)
    evaluated in float32 (whose own error vs float64 is about 4e-6)."""
    pytest.importorskip("mlx.core")
    from kspace_mlx.backend import get_backend
    from kspace_mlx.sensor import SensorRecorder

    be = get_backend("mlx")
    Nt = 26000
    rng = np.random.default_rng(0)
    n = np.arange(Nt)
    series = np.stack([1e5 * np.sin(2 * np.pi * n / 37.3) * (1 + 0.1 * rng.standard_normal(Nt)),
                       3e3 * np.cos(2 * np.pi * n / 51.1)]).astype(np.float32)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 2] = mask[3, 2] = True  # column-major order: (1, 2), (3, 2)
    rec = SensorRecorder(be, mask, Nt, record=("p_rms",))
    field = np.zeros((4, 4), dtype=np.float32)
    for k in range(Nt):
        field[1, 2], field[3, 2] = series[:, k]
        rec.record(k, be.asarray(field))
        be.eval(*rec.buffers())
    got = rec.result()["p_rms"]
    exact = np.sqrt(np.mean(series.astype(np.float64) ** 2, axis=1))
    running = np.zeros(2, dtype=np.float32)
    for k in range(Nt):
        running = np.sqrt((running * running * np.float32(k) + series[:, k] ** 2) / np.float32(k + 1)).astype(np.float32)
    print(f"p_rms float32: vs float64 {np.max(np.abs(got / exact - 1)):.2e}, vs k-Wave running {np.max(np.abs(got / running - 1)):.2e}")
    assert np.max(np.abs(got / exact - 1)) < 2e-6
    assert np.max(np.abs(got / running - 1)) < 1e-5
