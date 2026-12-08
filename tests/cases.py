"""Rebuild a validation case from the inputs saved by matlab/ref_<case>.m.

No parameter is retyped: everything comes from the reference file.
"""

from pathlib import Path

import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.io_kwave import read_h5
from kspace_mlx.solver2d import kspace_first_order_2d

REFERENCE_DIR = Path(__file__).parent / "reference"


def load(case):
    return read_h5(REFERENCE_DIR / f"{case}.h5")


def run_from_inputs(inputs, backend):
    kgrid = KGrid(int(inputs["Nx"]), inputs["dx"], int(inputs["Ny"]), inputs["dy"])
    kgrid.set_time(int(inputs["Nt"]), inputs["dt"])
    return kspace_first_order_2d(
        kgrid,
        {"sound_speed": inputs["sound_speed"], "density": inputs["density"]},
        {"p0": inputs["p0"]},
        {"mask": inputs["mask"], "record": tuple(inputs["record"].split(","))},
        backend=backend,
        pml_size=np.ravel(inputs["pml_size"]).astype(int),
        pml_alpha=np.ravel(inputs["pml_alpha"]),
        pml_inside=bool(inputs["pml_inside"]),
        smooth_p0=bool(inputs["smooth_p0"]),
    )


def errors(p, p_ref):
    """(e_inf, e_2) as defined in CLAUDE.md, validation protocol."""
    p, p_ref = np.asarray(p, dtype=float), np.asarray(p_ref, dtype=float)
    e_inf = np.max(np.abs(p - p_ref)) / np.max(np.abs(p_ref))
    e_2 = np.linalg.norm(p - p_ref) / np.linalg.norm(p_ref)
    return e_inf, e_2
