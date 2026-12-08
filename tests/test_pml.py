"""PML profiles against k-Wave's getPML (Phase 1, T7). docs/formulation.md §3."""

from pathlib import Path

import numpy as np
import pytest

from kspace_mlx.io_kwave import read_h5
from kspace_mlx.pml import pml_profile

REF = read_h5(Path(__file__).parent / "reference" / "pml.h5")


@pytest.mark.parametrize("name", sorted(REF))
@pytest.mark.parametrize("staggered", [False, True])
def test_pml_profile_matches_kwave(name, staggered):
    c = REF[name]
    prof = pml_profile(int(c["N"]), c["d"], c["dt"], c["c"], int(c["pml_size"]), c["pml_alpha"], staggered)
    ref = np.ravel(c["staggered" if staggered else "regular"])
    assert prof.shape == ref.shape
    assert np.max(np.abs(prof - ref)) < 1e-14
