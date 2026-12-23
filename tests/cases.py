"""Rebuild a validation case from the inputs saved by matlab/ref_<case>.m.

No parameter is retyped: everything comes from the reference file.
"""

from pathlib import Path

import numpy as np

from kspace_mlx.grid import KGrid
from kspace_mlx.io_kwave import read_h5
from kspace_mlx.solver2d import kspace_first_order_2d
from kspace_mlx.solver_as import kspace_first_order_as

REFERENCE_DIR = Path(__file__).parent / "reference"
SOURCE_FIELDS = ("p0", "p_mask", "p", "p_mode", "u_mask", "ux", "uy", "u_mode")
MEDIUM_FIELDS = ("sound_speed", "density", "alpha_coeff", "alpha_mode", "alpha_power", "alpha_sign", "alpha_filter",
                 "sound_speed_ref", "BonA")


def load(case):
    return read_h5(REFERENCE_DIR / f"{case}.h5")


def run_from_inputs(inputs, backend):
    kgrid = KGrid(int(inputs["Nx"]), inputs["dx"], int(inputs["Ny"]), inputs["dy"])
    kgrid.set_time(int(inputs["Nt"]), inputs["dt"])
    source = {k: inputs[k] for k in SOURCE_FIELDS if k in inputs}
    sensor = {"mask": inputs["mask"], "record": tuple(inputs["record"].split(","))}
    if "record_start_index" in inputs:
        sensor["record_start_index"] = int(inputs["record_start_index"])
    solver = kspace_first_order_as if bool(inputs.get("axisymmetric", 0)) else kspace_first_order_2d
    return solver(
        kgrid,
        {k: inputs[k] for k in MEDIUM_FIELDS if k in inputs},
        source,
        sensor,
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
