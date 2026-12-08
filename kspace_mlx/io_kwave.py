"""Read HDF5 files written by MATLAB (k-Wave reference cases).

MATLAB stores arrays in column-major order. A row-major reader (h5py) therefore
sees the dimensions of every dataset reversed: a MATLAB ``Nx x Ny`` matrix
appears as ``(Ny, Nx)``. :func:`read_h5` transposes each dataset back, so that
array axis 0 is MATLAB's first dimension (x in k-Wave), as everywhere in this
package (``CLAUDE.md``, ground rule 5).

The files are produced by ``matlab/kmx_h5write.m``:

* numeric datasets keep their class (double -> float64, single -> float32);
* logical arrays are stored as uint8 with the attribute ``MATLAB_class =
  'logical'`` and are returned as bool arrays;
* 1 x 1 datasets are returned as Python scalars;
* char fields are string attributes of their group.
"""

import h5py
import numpy as np


def read_h5(path):
    """Read a whole file into nested dicts (one dict per HDF5 group)."""
    with h5py.File(path, "r") as f:
        return _read_group(f)


def _read_group(group):
    out = {key: _decode_attr(value) for key, value in group.attrs.items()}
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            out[key] = _read_group(item)
        else:
            out[key] = _read_dataset(item)
    return out


def _read_dataset(ds):
    data = ds[()]
    data = np.ascontiguousarray(data.T)  # undo MATLAB's column-major layout
    if _decode_attr(ds.attrs.get("MATLAB_class", "")) == "logical":
        data = data.astype(bool)
    if data.size == 1:
        return data.reshape(()).item()
    return data


def _decode_attr(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray) and value.dtype.kind in "SU":
        return "".join(v.decode() if isinstance(v, bytes) else str(v) for v in value.ravel())
    return value
