"""Sensor mask ordering and recording (Phase 1, T9). docs/formulation.md §4."""

import numpy as np

from kspace_mlx.backend import get_backend
from kspace_mlx.sensor import SensorRecorder, mask_to_indices


def _mask():
    mask = np.zeros((7, 5), dtype=bool)
    for ix, iy in [(6, 0), (1, 3), (2, 0), (0, 4), (5, 3)]:
        mask[ix, iy] = True
    return mask


def test_mask_indices_follow_matlab_column_major_order():
    mask = _mask()
    ix, iy = mask_to_indices(mask)
    # MATLAB find(mask): column-major order, i.e. sorted by y then by x
    order = np.flatnonzero(mask.ravel(order="F"))
    np.testing.assert_array_equal(ix, order % 7)
    np.testing.assert_array_equal(iy, order // 7)


def test_recorder_rows_follow_mask_order(backend_name):
    be = get_backend(backend_name)
    mask = _mask()
    Nt = 3
    rec = SensorRecorder(be, mask, Nt, record=("p", "p_final"))
    field = np.arange(35, dtype=float).reshape(7, 5)
    for t in range(Nt):
        rec.record(t, be.asarray(field * (t + 1)))
    out = rec.result()
    expected = field.ravel(order="F")[np.flatnonzero(mask.ravel(order="F"))]
    assert out["p"].shape == (5, Nt)
    for t in range(Nt):
        np.testing.assert_array_equal(out["p"][:, t], expected * (t + 1))
    np.testing.assert_array_equal(out["p_final"], field * Nt)
    assert isinstance(out["p"], np.ndarray)
