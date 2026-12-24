# kspace-mlx

k-space pseudospectral acoustic solver for Apple Silicon, running on the GPU (Metal) through Apple's MLX framework. It reproduces the numerical formulation of k-Wave (Treeby & Cox) and keeps its names (`kgrid`, `medium`, `source`, `sensor`), so that k-Wave scripts port directly.

Version 0.1.0. The API may still change.

## Features

| | 2D Cartesian (`kspace_first_order_2d`) | Axisymmetric (`kspace_first_order_as`) |
|---|---|---|
| Initial pressure; pressure and velocity sources (additive, Dirichlet) | yes | yes |
| Heterogeneous sound speed and density; split-field PML | yes | yes |
| Stokes absorption (y = 2) | yes | yes |
| Power-law absorption (0 ≤ y < 3; y = 1 only with `alpha_mode = 'no_dispersion'`) | yes | no (as in `kspaceFirstOrderAS`) |
| Nonlinearity (`medium.BonA`) | yes | yes |

Not implemented: 1D and 3D, elastic waves, image reconstruction.

Two backends run the same code: `numpy` (float64, CPU, reference) and `mlx` (float32, GPU).

## Validation

Every feature is compared with k-Wave 1.4.1 on identical inputs (`matlab/ref_*.m`, `tests/reference/`), and with analytical solutions where one exists. Tolerances on the maximum error relative to the k-Wave peak: 1e-6 (numpy vs k-Wave double), 1e-3 (mlx vs k-Wave single). Details and measured values: [`docs/progress/`](docs/progress/); equations: [`docs/formulation.md`](docs/formulation.md).

## Performance

MacBook Pro M5 (10 CPU cores, 32 GB), axisymmetric solver, float32, `mlx` backend. k-Wave 1.4.1 runs on the CPU: MATLAB code with `DataCast='single'`, and the C++ OpenMP binary. Times vary by up to 30 % between series on the same machine.

**Parameter study:** 14 runs on a 1904 x 268 grid (absorbing sample in water, free surface, 16528 or 25462 time steps, all sensors), compared with k-Wave MATLAB on identical inputs.

| Solver | Total time of the 14 runs | Time per step |
|---|---|---|
| k-Wave MATLAB | 4 h 12 min | 45–63 ms |
| kspace-mlx | 33 min (7.7 times faster) | 6.3–7.0 ms |

On these runs, the pressure and velocity signals in water and in the sample differ from k-Wave by at most 3.1e-4 of their peak. The velocity recorded inside the air cells, where the pressure is imposed to zero and which has no physical meaning, differs by up to 5.3e-3.

**Against the k-Wave C++ binary** the gain is much smaller ([measurements](docs/progress/phase-6.md), grid of about 2000 x 250 points):

| Case | kspace-mlx | k-Wave C++ OpenMP | k-Wave MATLAB |
|---|---|---|---|
| Time step | 6.8–7.2 ms | 10.0–13.7 ms | 58–90 ms |
| One run with all sensors (17115 steps) | 142–167 s | 198 s | 1304 s |

No comparison with k-Wave on an NVIDIA GPU has been made.

## Installation

Python ≥ 3.11. The `mlx` backend needs macOS on Apple Silicon; the `numpy` backend runs anywhere.

```bash
git clone https://gitlab.pmcs2i.ec-lyon.fr/rrieger/kspace-mlx.git
cd kspace-mlx
python3.11 -m venv .venv
source .venv/bin/activate
pip install .          # use: pip install -e ".[dev]" to develop, then pytest -q
```

## Minimal example

```python
import numpy as np
from kspace_mlx.grid import KGrid
from kspace_mlx.solver2d import kspace_first_order_2d

kgrid = KGrid(128, 1e-4, 128, 1e-4)
kgrid.make_time(1500)
p0 = np.zeros((128, 128))
p0[60:68, 60:68] = 1e5
mask = np.zeros((128, 128), dtype=bool)
mask[100, 64] = True
out = kspace_first_order_2d(kgrid, {"sound_speed": 1500, "density": 1000},
                            {"p0": p0}, {"mask": mask}, backend="mlx")
out["p"]  # (sensor points, time steps)
```

## Examples

| Script (`examples/`) | Content |
|---|---|
| `c1_initial_value_2d.py` | initial pressure in a homogeneous medium |
| `line_source_2d.py` | time-varying source representing a transducer |
| `two_layer_2d.py` | water / PDMS-like layer with Stokes absorption |
| `piston_axisymmetric.py` | baffled piston, on-axis field vs the exact solution |
| `nonlinear_absorbing_2d.py` | harmonics of a plane wave, nonlinearity and power-law absorption |
| `matlab_pyenv.m` | call from MATLAB through `pyenv` |
| `sylgard_absorber/` | research case: ultrasound absorber test |

## Documentation

- [`docs/context.md`](docs/context.md): relation between k-Wave, MATLAB, Python and the Apple GPU.
- [`docs/formulation.md`](docs/formulation.md): discretised equations and k-Wave conventions.

## Citation and licence

Citation: `CITATION.cff`. Licence: MIT (`LICENSE`). kspace-mlx contains no k-Wave code; the formulation follows the published papers:

- Treeby & Cox, J. Biomed. Opt. 15(2), 021314 (2010), [doi](https://doi.org/10.1117/1.3360308)
- Treeby & Cox, J. Acoust. Soc. Am. 127(5), 2741 (2010), [doi](https://doi.org/10.1121/1.3377056); erratum 130(1), 610 (2011)
- Treeby, Jaros, Rendell & Cox, J. Acoust. Soc. Am. 131(6), 4324 (2012), [doi](https://doi.org/10.1121/1.4712021)
- Treeby, Wise, Kuklis, Jaros & Cox, J. Acoust. Soc. Am. 148(4), 2288 (2020), [doi](https://doi.org/10.1121/10.0002177)
- Tabei, Mast & Waag, J. Acoust. Soc. Am. 111(1), 53 (2002), [doi](https://doi.org/10.1121/1.1421344)
