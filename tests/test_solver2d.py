"""2D solver: analytical and backend-consistency tests (Phase 1, T10-T11).

docs/formulation.md §2. For a homogeneous, linear, lossless medium the
k-space scheme with kappa = sinc(c0 |k| dt / 2) is exact in time (Tabei, Mast
& Waag, JASA 2002): with zero initial velocity,
p(n dt) = F^-1{ cos(c0 |k| n dt) F p0 } on the periodic grid.
"""

import numpy as np
import pytest

from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

TOL_EXACT = {"numpy": 1e-10, "mlx": 1e-3}  # to be confirmed by Romain (phase-1.md, T10)


@pytest.mark.parametrize("shape, d", [((64, 64), (1e-4, 1e-4)), ((65, 48), (1e-4, 8e-5))], ids=str)
def test_kspace_scheme_is_exact_in_periodic_domain(backend_name, shape, d):
    c0, rho0 = 1500.0, 1000.0
    kgrid = KGrid(shape[0], d[0], shape[1], d[1])
    kgrid.make_time(c0, cfl=0.3)
    Nt = 200
    kgrid.set_time(Nt, kgrid.dt)
    rng = np.random.default_rng(0)
    p0 = rng.standard_normal(shape)  # broadband: every wavenumber of the grid is tested
    out = kspace_first_order_2d(
        kgrid,
        {"sound_speed": c0, "density": rho0},
        {"p0": p0},
        {"mask": np.ones(shape, dtype=bool), "record": ("p_final",)},
        backend=backend_name,
        pml_alpha=0.0,
        smooth_p0=False,
    )
    t = (Nt - 1) * kgrid.dt
    k = np.fft.ifftshift(kgrid.k)
    ref = np.real(np.fft.ifft2(np.cos(c0 * k * t) * np.fft.fft2(p0)))
    err = np.max(np.abs(out["p_final"] - ref)) / np.max(np.abs(ref))
    assert err < TOL_EXACT[backend_name], f"e_inf = {err:.3e}"


@pytest.mark.gpu
@pytest.mark.skipif(not __import__("tests.conftest", fromlist=["HAS_MLX"]).HAS_MLX, reason="MLX not installed")
def test_mlx_matches_numpy_on_C1a():
    """T11: same algorithm on both backends; the difference is float32 rounding only."""
    from tests.cases import errors, load, run_from_inputs

    inputs = load("C1")["C1a"]["inputs"]
    ref = run_from_inputs(inputs, "numpy")
    out = run_from_inputs(inputs, "mlx")
    for field in ("p", "p_final"):
        e_inf, _ = errors(out[field], ref[field])
        assert e_inf < 1e-3, f"{field}: e_inf = {e_inf:.3e}"


def _small_case(**sensor_extra):
    kgrid = KGrid(48, 1e-4, 48, 1e-4)
    kgrid.set_time(5, 2e-8)
    p0 = np.zeros((48, 48))
    p0[24, 24] = 1.0
    mask = np.zeros((48, 48), dtype=bool)
    mask[30, 24] = True
    sensor = {"mask": mask, **sensor_extra}
    return kgrid, {"sound_speed": 1500.0, "density": 1000.0}, {"p0": p0}, sensor


def test_record_given_as_a_single_string():
    """/ship finding 2: sensor.record = 'p_final' means ('p_final',), as {'p_final'} in k-Wave."""
    kgrid, medium, source, sensor = _small_case(record="p_final")
    out = kspace_first_order_2d(kgrid, medium, source, sensor, pml_size=10)
    assert set(out) == {"p_final"}


@pytest.mark.parametrize("ref", ["max", "min", "mean"])
def test_sound_speed_ref_keywords(ref):
    """/ship finding 3: k-Wave accepts 'max', 'min', 'mean' for medium.sound_speed_ref."""
    kgrid, medium, source, sensor = _small_case()
    expected = kspace_first_order_2d(kgrid, medium, source, sensor, pml_size=10)["p"]
    medium["sound_speed_ref"] = ref
    out = kspace_first_order_2d(kgrid, medium, source, sensor, pml_size=10)["p"]
    np.testing.assert_array_equal(out, expected)  # homogeneous: every keyword gives c_ref = c0


def test_sound_speed_ref_unknown_keyword():
    kgrid, medium, source, sensor = _small_case()
    medium["sound_speed_ref"] = "median"
    with pytest.raises(ValueError, match="sound_speed_ref"):
        kspace_first_order_2d(kgrid, medium, source, sensor, pml_size=10)


@pytest.mark.parametrize("pml_size", [25, (10, 30), -1])
def test_pml_too_thick_or_negative_is_rejected(pml_size):
    """/ship finding 4 (Phase 2): with the PML inside, 2 * pml_size must not exceed the grid size.
    Limit aligned on kspaceFirstOrder_inputChecking.m (2 * pml > N rejected) after the Phase 4
    review (Romain, 2026-12-09): 2 * pml = N is accepted, as in k-Wave."""
    kgrid, medium, source, sensor = _small_case()
    with pytest.raises(ValueError, match="pml_size"):
        kspace_first_order_2d(kgrid, medium, source, sensor, pml_size=pml_size)


def test_pml_filling_the_grid_is_accepted_as_in_kwave():
    kgrid, medium, source, sensor = _small_case()
    kspace_first_order_2d(kgrid, medium, source, sensor, pml_size=24)


def test_no_host_to_device_copy_inside_the_time_loop(monkeypatch, backend_name):
    """CLAUDE.md (MLX pitfalls): every array is on the device before the time loop
    (first FFT); be.asarray is never called after it (p0 and sources included)."""
    from kspace_mlx import backend as backend_module

    events = []
    for cls in (backend_module.NumpyBackend, backend_module.MlxBackend):
        orig_asarray, orig_fftn = cls.asarray, cls.fftn
        monkeypatch.setattr(cls, "asarray", lambda self, a, _f=orig_asarray: (events.append("asarray"), _f(self, a))[1])
        monkeypatch.setattr(cls, "fftn", lambda self, a, axes, _f=orig_fftn: (events.append("fftn"), _f(self, a, axes))[1])
    kgrid = KGrid(32, 1e-4, 24, 1e-4)
    kgrid.make_time(1500.0)
    kgrid.set_time(4, kgrid.dt)
    p0 = np.zeros((32, 24))
    p0[16, 12] = 1.0
    mask = np.zeros((32, 24), dtype=bool)
    mask[5, 5] = mask[3, 20] = True
    # p0 and source.p are exclusive (k-Wave): one run with p0 + ux, one with p + ux
    # (inputs changed in Phase 3 with Romain's agreement, 2026-12-09; purpose unchanged)
    line = np.ones((1, 3))
    for source in ({"p0": p0, "u_mask": mask, "ux": line}, {"p_mask": mask, "p": line, "u_mask": mask, "ux": line}):
        events.clear()
        kspace_first_order_2d(kgrid, {"sound_speed": 1500.0, "density": 1000.0}, source,
                              {"mask": mask, "record": ("p", "u_non_staggered", "p_max_all")},
                              backend=backend_name, pml_size=4)
        first_fft = events.index("fftn")
        assert "asarray" not in events[first_fft:]
