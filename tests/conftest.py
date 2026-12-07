"""Shared pytest fixtures.

The ``backend_name`` fixture runs a test once per backend. The ``mlx`` case is
marked ``gpu`` and skipped when MLX cannot be imported (e.g. Linux CI).
"""

import pytest

try:  # the package can be present while its compiled core fails to load
    import mlx.core  # noqa: F401

    HAS_MLX = True
except (ImportError, OSError):
    HAS_MLX = False

BACKENDS = [
    pytest.param("numpy", id="numpy"),
    pytest.param(
        "mlx",
        id="mlx",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not HAS_MLX, reason="MLX not installed"),
        ],
    ),
]


@pytest.fixture(params=BACKENDS)
def backend_name(request):
    return request.param
