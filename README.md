# kspace-mlx

GPU-accelerated k-space pseudospectral acoustic solver for Apple Silicon (Metal, through Apple's MLX framework), reproducing the numerical formulation of k-Wave (Treeby & Cox).

Status: early development (Phase 0, scaffolding). Not usable yet.

## Development install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Licence

MIT, see `LICENSE`.
