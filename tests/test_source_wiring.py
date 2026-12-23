"""Phase 6c: fitted source in the production case (docs/progress/phase-6c.md)."""

import json

import numpy as np
import pytest

from examples.sylgard_absorber import rayleigh, source_fit
from examples.sylgard_absorber.case import Params, build_case, power_at, with_fitted_source

C, RHO, F0 = 1488.0, 998.0, 1e6


def test_t1_soft_baffle_uniform_disc_on_axis():
    a, U = 14.0e-3, 0.1
    z = np.linspace(10e-3, 250e-3, 481)
    p = rayleigh.pressure(source_fit.tapered_disc(a, 0.0), a, 0 * z, z, F0, C, RHO, U, n_r=256, baffle="soft")
    k = 2 * np.pi * F0 / C
    s = np.hypot(z, a)
    p_th = RHO * C * U * (np.exp(-1j * k * z) - z / s * np.exp(-1j * k * s))
    assert np.max(np.abs(p - p_th)) / (RHO * C * U) < 1e-4


def _case(p):
    return build_case(p, "plan", 20, 2.0, True, 0.3e-3)


def test_t2_default_is_the_uniform_piston():
    p = Params.production()
    assert p.source_a is None and p.source_delta is None
    case = _case(p)
    info, src = case["info"], case["source"]
    cols = np.flatnonzero(src["u_mask"][info["i_src"]])
    np.testing.assert_array_equal(cols, np.flatnonzero(info["r_grid"] <= p.D_tx / 2 + 1e-9))
    assert src["ux"].shape[0] == 1
    assert np.abs(src["ux"]).max() <= p.u0


def test_t3_sharp_disc_recovers_the_uniform_piston():
    p = Params.production()
    ref, new = _case(p)["source"], _case(p.with_(source_a=p.D_tx / 2, source_delta=0.0))["source"]
    np.testing.assert_array_equal(new["u_mask"], ref["u_mask"])
    np.testing.assert_allclose(new["ux"], np.repeat(ref["ux"], new["ux"].shape[0], axis=0), rtol=1e-12, atol=0)


def test_t4_tapered_piston():
    a, delta = 13.5e-3, 3e-3  # synthetic values
    p = Params.production()
    case = _case(p.with_(source_a=a, source_delta=delta))
    ref = _case(p)["source"]
    info, src = case["info"], case["source"]
    w = source_fit.tapered_disc(a, delta)(info["r_grid"])
    cols = np.flatnonzero(src["u_mask"][info["i_src"]])
    np.testing.assert_array_equal(cols, np.flatnonzero(w > 0))
    U = source_fit.velocity_for_power(power_at(p), a, delta, info["c_water"], info["rho_water"])
    np.testing.assert_allclose(src["ux"], w[cols, None] * U / p.u0 * ref["ux"], rtol=1e-12, atol=0)


def test_source_needs_both_values():
    with pytest.raises(ValueError, match="source_a and source_delta"):
        _case(Params.production().with_(source_a=14e-3))


def test_t5_parameters_from_a_private_file(tmp_path, monkeypatch):
    f = tmp_path / "source.json"
    f.write_text(json.dumps({"a": 13.5e-3, "delta": 3e-3, "note": "synthetic"}))
    p = Params.production()
    q = with_fitted_source(p, f)
    assert (q.source_a, q.source_delta) == (13.5e-3, 3e-3)
    monkeypatch.setenv("SYLGARD_SOURCE_FILE", str(f))
    assert with_fitted_source(p) == q
    monkeypatch.delenv("SYLGARD_SOURCE_FILE")
    with pytest.raises(ValueError, match="SYLGARD_SOURCE_FILE"):
        with_fitted_source(p)
    f.write_text(json.dumps({"a": 13.5e-3}))
    with pytest.raises(KeyError, match="delta"):
        with_fitted_source(p, f)
