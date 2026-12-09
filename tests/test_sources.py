"""Time-varying pressure and velocity sources (Phase 2, P1-P4, U1-U3). docs/formulation.md §4."""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.source import prepare_source
from kspace_mlx.solver2d import kspace_first_order_2d

C0, RHO0 = 1500.0, 1000.0
TOL = {"numpy": 1e-12, "mlx": 1e-5}


def _grid(Nt=80):
    kgrid = KGrid(48, 1e-4, 40, 8e-5)
    kgrid.make_time(C0)
    kgrid.set_time(Nt, kgrid.dt)
    return kgrid


def _mask(points, shape=(48, 40)):
    m = np.zeros(shape, dtype=bool)
    for ix, iy in points:
        m[ix, iy] = True
    return m


def _run(backend, source, mask, record=("p",), Nt=80):
    kgrid = _grid(Nt)
    return kspace_first_order_2d(
        kgrid, {"sound_speed": C0, "density": RHO0}, source, {"mask": mask, "record": record},
        backend=backend, pml_size=8,
    )


def test_pressure_source_scaling():
    """P2: additive 2 dt/(N c0 dx) (dx also along y), dirichlet 1/(N c0^2)."""
    kgrid = _grid()
    sig = np.sin(np.linspace(0, 3, 50))[None, :]
    mask = _mask([(10, 10), (11, 10)])
    for mode, factor in [("additive", 2 * kgrid.dt / (2 * C0 * kgrid.dx)),
                         ("additive-no-correction", 2 * kgrid.dt / (2 * C0 * kgrid.dx)),
                         ("dirichlet", 1 / (2 * C0**2))]:
        src = prepare_source({"p_mask": mask, "p": sig, "p_mode": mode}, kgrid, C0, kgrid.dt)
        np.testing.assert_allclose(src.p.signal, sig * factor, rtol=1e-15, atol=0)
        assert src.p.mode == mode and src.p.length == 50


def test_velocity_source_scaling():
    """U1: additive 2 c0 dt/dx (ux), 2 c0 dt/dy (uy); dirichlet unscaled."""
    kgrid = _grid()
    sig = np.cos(np.linspace(0, 3, 30))[None, :]
    mask = _mask([(10, 10)])
    for mode in ("additive", "additive-no-correction", "dirichlet"):
        src = prepare_source({"u_mask": mask, "ux": sig, "uy": 2 * sig, "u_mode": mode}, kgrid, C0, kgrid.dt)
        fx = 1.0 if mode == "dirichlet" else 2 * C0 * kgrid.dt / kgrid.dx
        fy = 1.0 if mode == "dirichlet" else 2 * C0 * kgrid.dt / kgrid.dy
        np.testing.assert_allclose(src.ux.signal, sig * fx, rtol=1e-15, atol=0)
        np.testing.assert_allclose(src.uy.signal, 2 * sig * fy, rtol=1e-15, atol=0)


def test_dirichlet_pressure_per_point_in_mask_order(backend_name):
    """P1 + P3: one signal per point, rows in column-major order of p_mask; p equals the signal."""
    points = [(30, 5), (10, 20), (20, 20), (5, 33)]  # column-major order: (30,5), (10,20), (20,20), (5,33)
    mask = _mask(points)
    Nt = 60
    t = np.arange(Nt)
    rows = np.vstack([np.sin(0.1 * (i + 1) * t) for i in range(4)])
    out = _run(backend_name, {"p_mask": mask, "p": rows, "p_mode": "dirichlet"}, mask, Nt=Nt)
    rel = np.max(np.abs(out["p"] - rows)) / np.max(np.abs(rows))
    assert rel < TOL[backend_name], f"e_rel = {rel:.3e}"


def test_source_active_only_during_its_signal(backend_name):
    """P4: a signal shorter than Nt acts while t_index <= its length."""
    mask = _mask([(24, 20)])
    sensor = _mask([(30, 20), (24, 20)])
    L, Nt = 25, 80
    sig = np.sin(np.linspace(0, 2 * np.pi, L))[None, :]
    padded = np.zeros((1, Nt))
    padded[:, :L] = sig
    short = _run(backend_name, {"p_mask": mask, "p": sig}, sensor, Nt=Nt)
    full = _run(backend_name, {"p_mask": mask, "p": padded}, sensor, Nt=Nt)
    np.testing.assert_array_equal(short["p"], full["p"])
    d = _run(backend_name, {"p_mask": mask, "p": sig, "p_mode": "dirichlet"}, sensor, Nt=Nt)["p"]
    row = 0 if np.flatnonzero(sensor.ravel(order="F"))[0] == 20 * 48 + 24 else 1  # row of the source point
    assert np.max(np.abs(d[row, :L] - sig[0])) < TOL[backend_name]
    assert np.max(np.abs(d[row, L:])) > 1e-3 * np.max(np.abs(sig))  # no longer forced


def test_dirichlet_velocity_per_point(backend_name):
    """U2 + U3: dirichlet ux and uy, one signal per point, at the staggered points."""
    points = [(20, 10), (20, 11), (21, 30)]
    mask = _mask(points)
    Nt = 50
    t = np.arange(Nt)
    ux = np.vstack([1e-3 * np.sin(0.2 * (i + 1) * t) for i in range(3)])
    uy = np.vstack([1e-3 * np.cos(0.15 * (i + 1) * t) for i in range(3)])
    out = _run(backend_name, {"u_mask": mask, "ux": ux, "uy": uy, "u_mode": "dirichlet"}, mask, record=("u",), Nt=Nt)
    for got, ref in ((out["ux"], ux), (out["uy"], uy)):
        rel = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
        assert rel < TOL[backend_name], f"e_rel = {rel:.3e}"


def test_invalid_source_inputs():
    kgrid = _grid()
    mask = _mask([(10, 10), (11, 10)])
    with pytest.raises(ValueError, match="p_mode"):
        prepare_source({"p_mask": mask, "p": np.ones((1, 5)), "p_mode": "neumann"}, kgrid, C0, kgrid.dt)
    with pytest.raises(ValueError, match="rows"):
        prepare_source({"p_mask": mask, "p": np.ones((3, 5))}, kgrid, C0, kgrid.dt)


def test_signal_without_its_mask_is_an_error():
    """As in k-Wave 1.4.1 ('The field source.p_mask must be defined')."""
    kgrid = _grid()
    with pytest.raises(ValueError, match="source.p_mask must be defined"):
        prepare_source({"p": np.ones((1, 5))}, kgrid, C0, kgrid.dt)
    with pytest.raises(ValueError, match="source.u_mask must be defined"):
        prepare_source({"ux": np.ones((1, 5))}, kgrid, C0, kgrid.dt)


def test_mask_without_signal_and_empty_source_warn(backend_name):
    """k-Wave 1.4.1 runs both silently; kspace-mlx runs them too but warns."""
    kgrid = _grid(Nt=5)
    mask = _mask([(10, 10)])
    with pytest.warns(UserWarning, match="source.p_mask is given without source.p"):
        prepare_source({"p_mask": mask}, kgrid, C0, kgrid.dt)
    with pytest.warns(UserWarning, match="source.u_mask is given without"):
        prepare_source({"u_mask": mask}, kgrid, C0, kgrid.dt)
    with pytest.warns(UserWarning, match="no source"):
        out = _run(backend_name, {}, mask, Nt=5)
    assert np.all(out["p"] == 0)


def test_p0_and_time_varying_pressure_source_are_exclusive():
    """As in k-Wave 1.4.1: "source.p0 and source.p can't be defined in the same simulation"."""
    kgrid = _grid(Nt=5)
    mask = _mask([(10, 10)])
    p0 = np.zeros((48, 40))
    p0[20, 20] = 1.0
    with pytest.raises(ValueError, match="source.p0 and source.p"):
        _run("numpy", {"p0": p0, "p_mask": mask, "p": np.ones((1, 3))}, mask, Nt=5)


def test_dirichlet_pressure_on_absorbing_cells_warns():
    """/ship review (Phase 3): with Stokes absorption, p = c0^2 (rho_x + rho_y + tau rho0 div u) at a
    Dirichlet point, so p differs from the imposed signal where alpha_coeff > 0 (k-Wave behaves the same)."""
    kgrid = _grid(Nt=5)
    mask = _mask([(10, 10)])
    medium = {"sound_speed": 1500.0, "density": 1000.0, "alpha_coeff": 1.0, "alpha_mode": "stokes"}
    source = {"p_mask": mask, "p": np.zeros((1, 5)), "p_mode": "dirichlet"}
    with pytest.warns(UserWarning, match="alpha_coeff > 0"):
        kspace_first_order_2d(kgrid, medium, source, {"mask": mask}, pml_size=4)
