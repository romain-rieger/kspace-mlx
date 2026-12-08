"""Smoothing of p0 against k-Wave's smooth(p0, true) (Phase 1, T8). docs/formulation.md §4."""

from pathlib import Path

import numpy as np
import pytest

from kspace_mlx.filters import smooth
from kspace_mlx.io_kwave import read_h5

REF = read_h5(Path(__file__).parent / "reference" / "smooth.h5")


@pytest.mark.parametrize("name", sorted(REF))
def test_smooth_matches_kwave(name):
    c = REF[name]
    out = smooth(c["p0"], restore_max=True)
    ref = c["p0_smooth"]
    assert out.shape == ref.shape
    err = np.max(np.abs(out - ref)) / np.max(np.abs(ref))
    assert err < 1e-12, f"e_inf = {err:.3e}"
