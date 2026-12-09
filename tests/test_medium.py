"""Medium inputs and conventions (Phase 3, M1-M5). docs/formulation.md §1, §6.1.

Reference: tests/reference/medium.h5 (matlab/ref_medium.m, k-Wave 1.4.1).
"""

import numpy as np
import pytest

from kspace_mlx.io_kwave import read_h5
from kspace_mlx.medium import db2neper, extend, prepare_medium, sound_speed_ref, staggered_density
from tests.cases import REFERENCE_DIR

REF = read_h5(REFERENCE_DIR / "medium.h5")
SHAPE = (16, 12)


def test_medium_input_checks():
    """M1: scalars or (Nx, Ny) arrays; positive c, rho; alpha_coeff >= 0; Stokes only."""
    ok = prepare_medium({"sound_speed": 1500.0, "density": np.full(SHAPE, 1000.0)}, SHAPE)
    assert ok.c0 == 1500.0 and ok.rho0.shape == SHAPE and ok.tau is None
    bad = [
        ({"sound_speed": np.ones((3, 3)), "density": 1000.0}, "shape"),
        ({"sound_speed": -1.0, "density": 1000.0}, "positive"),
        ({"sound_speed": 1500.0, "density": np.zeros(SHAPE)}, "positive"),
        ({"sound_speed": 1500.0, "density": 1000.0, "alpha_coeff": -0.1, "alpha_mode": "stokes"}, "non-negative"),
        ({"sound_speed": 1500.0, "density": 1000.0, "alpha_coeff": 0.5, "alpha_power": 1.5}, "Phase 7"),
        ({"sound_speed": 1500.0}, "density"),
    ]
    for medium, match in bad:
        with pytest.raises((ValueError, NotImplementedError), match=match):
            prepare_medium(medium, SHAPE)
    with pytest.warns(UserWarning, match="alpha_power"):
        m = prepare_medium({"sound_speed": 1500.0, "density": 1000.0, "alpha_coeff": 0.5,
                            "alpha_power": 1.5, "alpha_mode": "stokes"}, SHAPE)
    assert m.tau is not None


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_staggered_density_matches_kwave(case):
    """M2: linear interpolation at x + dx/2 (y + dy/2); last row (column) keeps rho0."""
    c = REF[case]
    for axis, key in ((0, "rho0_sgx"), (1, "rho0_sgy")):
        got = staggered_density(c["rho0"], axis)
        np.testing.assert_allclose(got, c[key], rtol=1e-15, atol=0)


def test_staggered_density_of_a_linear_field():
    """M2: exact for a linear field (away from the last row/column)."""
    x = np.arange(10.0)[:, None] * np.ones((1, 7))
    got = staggered_density(1000 + x, 0)
    np.testing.assert_allclose(got[:-1], 1000 + x[:-1] + 0.5, rtol=1e-15)
    np.testing.assert_array_equal(got[-1], 1000 + x[-1])


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_extension_under_external_pml_matches_kwave(case):
    """M3: edge values replicated, as k-Wave's expandMatrix(mat, [px py])."""
    c = REF[case]
    px, py = (int(v) for v in np.ravel(c["expand_size"]))
    np.testing.assert_array_equal(extend(c["rho0"], px, py), c["rho0_expanded"])


def test_db2neper_matches_kwave():
    """M4: dB/(MHz^2 cm) -> Np/((rad/s)^2 m)."""
    d = REF["db2neper"]
    np.testing.assert_allclose(db2neper(np.ravel(d["alpha_db"]), 2), np.ravel(d["alpha_np_y2"]), rtol=1e-15)


def test_sound_speed_ref():
    """M5: max (default), min, mean, or a number."""
    c = np.array([[1500.0, 1030.0], [1400.0, 1600.0]])
    assert sound_speed_ref(None, c) == 1600.0
    assert sound_speed_ref("max", c) == 1600.0
    assert sound_speed_ref("min", c) == 1030.0
    assert sound_speed_ref("mean", c) == c.mean()
    assert sound_speed_ref(1550, c) == 1550.0
    with pytest.raises(ValueError, match="sound_speed_ref"):
        sound_speed_ref("median", c)


@pytest.mark.parametrize("field", ["BonA", "alpha_sign"])
def test_unsupported_medium_fields_raise(field):
    """/ship review (Phase 3): k-Wave fields not implemented yet must not be ignored silently."""
    with pytest.raises(NotImplementedError, match=field):
        prepare_medium({"sound_speed": 1500.0, "density": 1000.0, field: 5.0}, (8, 8))


def test_sound_speed_ref_from_a_size_one_array():
    """/ship review (Phase 3): a value read from a k-Wave HDF5 file is a (1, 1) array."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sound_speed_ref(np.array([[1450.0]]), np.full((4, 4), 1500.0)) == 1450.0
