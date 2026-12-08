# kspace-mlx

GPU-accelerated k-space pseudospectral acoustic solver for Apple Silicon (Metal, through Apple's MLX framework), reproducing the numerical formulation of k-Wave (Treeby & Cox).

Status: early development. Phase 1 (2D Cartesian solver, homogeneous lossless medium, initial pressure source) is validated against k-Wave 1.4.1. The API may still change.

How kspace-mlx relates to k-Wave, MATLAB, Python and the Apple GPU: [`docs/context.md`](docs/context.md).

## Development install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Licence

MIT, see `LICENSE`.
