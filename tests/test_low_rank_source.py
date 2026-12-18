"""Low-rank k-space correction of additive sources with one signal per point (Phase 6a, L1).

docs/progress/phase-6.md. The scaled signal matrix S (n_points x L) is factorised on the host,
S = U W with U = left singular vectors and W = Sigma V^T, keeping the K singular values above
max(shape) eps sigma_1 (numerical rank). The k-space source correction is linear, so
correct(scatter(S[:, n])) = sum_k W[k, n] correct(scatter(U[:, k])): K corrected masks computed
once replace a forward and an inverse FFT per step when K <= solver2d.LOW_RANK_MAX.
A source of amplitude A_i and phase phi_i per point on a common envelope has rank 2
(A cos(phi) sin(wt) e(t) + A sin(phi) cos(wt) e(t)).
Tolerances: factorisation exact to 1e-12 (float64); solver vs FFT path over 120 steps 1e-12 / 1e-4
(Phase 5 values set by Romain for the same kind of reordering).
"""

import numpy as np
import pytest

import kspace_mlx.solver2d as solver2d
from kspace_mlx.solver2d import kspace_first_order_2d, low_rank_factors
from kspace_mlx.solver_as import kspace_first_order_as
from tests.test_optimisations import _as_case, _cart_case

TOL = {"numpy": 1e-12, "mlx": 1e-4}


def _phased_signals(n_points, t, rank3=False):
    rng = np.random.default_rng(3)
    amp, phase = rng.uniform(0.5, 1.5, n_points), rng.uniform(0, 2 * np.pi, n_points)
    env = np.sin(np.pi * np.clip(t / 4e-6, 0, 1)) ** 2
    s = amp[:, None] * np.sin(2 * np.pi * 1e6 * t[None, :] + phase[:, None]) * env[None, :]
    if rank3:
        s += rng.uniform(-0.3, 0.3, n_points)[:, None] * np.sin(2 * np.pi * 2e6 * t)[None, :] * env[None, :]
    return s


@pytest.mark.parametrize("rank3", [False, True])
def test_factors_reproduce_the_signals(rank3):
    t = np.arange(400) * 2e-8
    s = _phased_signals(30, t, rank3)
    U, W = low_rank_factors(s, k_max=8)
    assert U.shape == (30, 3 if rank3 else 2) and W.shape == (U.shape[1], 400)
    assert np.abs(U @ W - s).max() / np.abs(s).max() < 1e-12


def test_full_rank_signals_are_not_factorised():
    s = np.random.default_rng(0).standard_normal((20, 300))
    assert low_rank_factors(s, k_max=8) is None


def _run(solver, case, backend, flag, monkeypatch, rank3):
    monkeypatch.setattr(solver2d, "LOW_RANK_SOURCE_CORRECTION", flag)
    kgrid, medium, source, sensor = case()
    t = np.arange(kgrid.Nt) * kgrid.dt
    n = int(np.count_nonzero(source["u_mask"]))
    source = dict(source, ux=0.05 * _phased_signals(n, t, rank3))
    if "uy" in source:
        source["uy"] = 0.02 * _phased_signals(n, t, not rank3)
    return solver(kgrid, medium, source, sensor, backend=backend, pml_size=10)


@pytest.mark.parametrize("rank3", [False, True], ids=["rank2", "rank3"])
@pytest.mark.parametrize("solver, case", [(kspace_first_order_as, _as_case), (kspace_first_order_2d, _cart_case)],
                         ids=["axisymmetric", "cartesian"])
def test_low_rank_correction_reproduces_the_fft_path(solver, case, rank3, backend_name, monkeypatch):
    ref = _run(solver, case, backend_name, False, monkeypatch, rank3)
    new = _run(solver, case, backend_name, True, monkeypatch, rank3)
    assert sorted(ref) == sorted(new)
    worst = 0.0
    for key in ref:
        a, b = np.asarray(ref[key], dtype=float), np.asarray(new[key], dtype=float)
        e = np.abs(a - b).max() / np.abs(a).max()
        worst = max(worst, e)
        assert e < TOL[backend_name], (key, e)
    print(f"low rank {solver.__name__} rank3={rank3} {backend_name}: worst e_inf = {worst:.1e}")


def _rank_k(k, n=200, L=2000):
    rng = np.random.default_rng(k)
    return rng.standard_normal((n, k)) @ rng.standard_normal((k, L))


@pytest.mark.parametrize("rank", [1, 8, 9, 200])
def test_rank_check_never_factors_the_whole_signal_matrix(rank, monkeypatch):
    """/ship review of Phase 6a: the rank check must not run an SVD of the n_points x Nt matrix
    (cost n^2 Nt, memory n Nt): only matrices with at most k_max + 8 rows or columns are
    factorised. Rank <= k_max: exact factors with orthonormal U; rank > k_max: None."""
    calls = []
    svd = np.linalg.svd

    def spy(a, *args, **kwargs):
        calls.append(np.shape(a))
        return svd(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", spy)
    s = _rank_k(rank) if rank < 200 else np.random.default_rng(0).standard_normal((200, 2000))
    f = low_rank_factors(s, k_max=8)
    assert calls and max(min(c) for c in calls) <= 16, calls
    if rank <= 8:
        U, W = f
        assert U.shape == (200, rank) and W.shape == (rank, 2000)
        assert np.abs(U.T @ U - np.eye(rank)).max() < 1e-12
        assert np.abs(U @ W - s).max() / np.abs(s).max() < 1e-12
    else:
        assert f is None
