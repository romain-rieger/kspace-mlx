"""HDF5 reader for files written by matlab/kmx_h5write.m (Phase 1, T1)."""

from pathlib import Path

import numpy as np

from kspace_mlx.io_kwave import read_h5

REF = Path(__file__).parent / "reference" / "io.h5"


def test_read_h5_restores_matlab_axis_order():
    d = read_h5(REF)["data"]
    np.testing.assert_array_equal(d["matrix"], np.arange(1, 13).reshape(3, 4, order="F"))
    assert d["matrix"].dtype == np.float64
    np.testing.assert_array_equal(d["single_matrix"], np.arange(1, 7).reshape(2, 3, order="F"))
    assert d["single_matrix"].dtype == np.float32
    mask = np.zeros((4, 5), dtype=bool)
    mask[1, 2] = mask[3, 0] = True
    np.testing.assert_array_equal(d["mask"], mask)
    assert d["mask"].dtype == bool
    assert d["scalar"] == 2.5 and isinstance(d["scalar"], float)
    np.testing.assert_array_equal(d["column"], np.arange(1, 5).reshape(4, 1))
    assert d["label"] == "hello"
    assert d["sub"]["value"] == np.pi
