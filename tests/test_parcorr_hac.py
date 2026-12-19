# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for ParCorrHAC (partial correlation with a HAC variance)."""

import numpy as np
import pandas as pd
import pytest

from causalts.ci_tests import create_ci_test, list_ci_tests
from causalts.ci_tests.parcorr import ParCorr
from causalts.ci_tests.parcorr_hac import ParCorrHAC


def _confounded(n, seed, beta=0.0):
    """x and y share two confounders z1, z2; y also loads ``beta`` on x."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 2))
    x = Z @ [0.8, -0.5] + rng.standard_normal(n)
    y = Z @ [0.6, 0.7] + beta * x + rng.standard_normal(n)
    return np.column_stack([x, y, Z])


def test_iid_matches_parcorr():
    for seed in range(5):
        data = _confounded(400, seed)
        p_hac, r_hac = ParCorrHAC(data)(0, 1, [2, 3])
        p_pc, r_pc = ParCorr(data, device="cpu")(0, 1, [2, 3])
        assert r_hac == pytest.approx(r_pc, abs=1e-8)
        assert abs(p_hac - float(p_pc)) < 0.1


def test_power_on_clear_dependence():
    data = _confounded(200, 0, beta=0.5)
    for meat in ("restricted", "unrestricted"):
        p, r = ParCorrHAC(data, meat=meat)(0, 1, [2, 3])
        assert p < 1e-4
        assert r > 0.2


def test_chain_conditional_independence():
    rng = np.random.default_rng(1)
    n = 300
    x = rng.standard_normal(n)
    z = 0.8 * x + rng.standard_normal(n)
    y = 0.8 * z + rng.standard_normal(n)
    ci = ParCorrHAC(np.column_stack([x, z, y]))
    assert ci(0, 2)[0] < 1e-4  # marginally dependent
    assert ci(0, 2, [1])[0] > 0.05  # independent given the middle node


def test_unrestricted_runs_and_is_not_less_powerful_when_strong():
    data = _confounded(200, 2, beta=1.0)
    p_r, r_r = ParCorrHAC(data, meat="restricted")(0, 1, [2, 3])
    p_u, r_u = ParCorrHAC(data, meat="unrestricted")(0, 1, [2, 3])
    assert 0.0 <= p_u <= 1.0
    assert r_u == pytest.approx(r_r)
    assert p_u <= p_r
    # unrestricted is not symmetric in X and Y; the call is canonicalised
    ci = ParCorrHAC(_confounded(200, 3, beta=0.2), meat="unrestricted")
    assert ci(0, 1, [2]) == ci(1, 0, [2])


def test_cache_hits_and_follows_data():
    data = _confounded(150, 4)
    ci = ParCorrHAC(data)
    first = ci(0, 1, [2, 3])
    assert ci.n_actual_tests == 1
    assert ci(1, 0, [3, 2]) == first
    assert ci(0, 1, np.array([2, 3])) == first
    assert ci.n_actual_tests == 1
    assert ci.n_tests == 3
    # CDNOTS / Cedar assign .data directly; the cache must not answer for it
    ci.data = _confounded(150, 5, beta=0.5)
    assert ci(0, 1, [2, 3]) != first
    assert ci.n_actual_tests == 2


def test_nan_rows_are_dropped_pairwise():
    data = _confounded(200, 6, beta=0.3)
    holed = data.copy()
    holed[[3, 50, 120], 0] = np.nan
    holed[[7, 80], 3] = np.nan
    p, r = ParCorrHAC(holed)(0, 1, [2, 3])
    keep = ~np.isnan(holed).any(axis=1)
    p_ref, r_ref = ParCorrHAC(data[keep])(0, 1, [2, 3])
    assert np.isfinite(p) and (p, r) == pytest.approx((p_ref, r_ref))
    # a column unused by the test does not drop rows
    assert ParCorrHAC(holed)(1, 2) == ParCorrHAC(data)(1, 2)
    # too few complete rows -> independence, as in ParCorr
    sparse = data.copy()
    sparse[20:, 0] = np.nan
    assert ParCorrHAC(sparse)(0, 1) == (1.0, 0.0)


def test_guard_and_input_checks():
    data = _confounded(25, 7, beta=1.0)
    # resid df 21 < 30: classic t-test with a one-time warning, never p = 1
    with pytest.warns(UserWarning, match="residual degrees of freedom"):
        p, r = ParCorrHAC(data)(0, 1, [2, 3])
    p_ref, r_ref = ParCorr(data, device="cpu")(0, 1, [2, 3])
    assert (p, r) == pytest.approx((p_ref, r_ref), rel=1e-6)
    assert ParCorrHAC(data, min_resid_df=5)(0, 1, [2, 3])[0] < 1.0
    # no residual degrees of freedom left: NaN (the edge is kept), not 1
    tiny = data[:4]
    assert np.isnan(ParCorrHAC(tiny, min_samples=2)(0, 1, [2, 3])[0])
    with pytest.raises(ValueError, match="meat"):
        ParCorrHAC(data, meat="sandwich")
    with pytest.raises(ValueError, match="bandwidth"):
        ParCorrHAC(data, bandwidth=0)
    with pytest.raises(TypeError):
        ParCorrHAC(data)(0.0, 1)
    bad = _confounded(100, 8)
    bad[5, 1] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        ParCorrHAC(bad)(0, 1)
    fixed = ParCorrHAC(_confounded(100, 8), bandwidth=3)(0, 1, [2])
    assert 0.0 <= fixed[0] <= 1.0


def test_registry():
    assert "parcorr-hac" in list_ci_tests()
    data = _confounded(100, 9)
    ci = create_ci_test("parcorr-hac", data, meat="unrestricted", device="cpu")
    assert isinstance(ci, ParCorrHAC) and ci.meat == "unrestricted"
    from causalts.ci_tests import ParCorrHAC as Exported

    assert Exported is ParCorrHAC


def _chain_frame(T=300, seed=0):
    """x(t-1) -> z(t) -> y(t+1), linear."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(T)
    z = np.zeros(T)
    y = np.zeros(T)
    for t in range(1, T):
        z[t] = 0.6 * x[t - 1] + 0.3 * rng.standard_normal()
        y[t] = 0.7 * z[t - 1] + 0.3 * rng.standard_normal()
    return pd.DataFrame({"x": x, "z": z, "y": y})


def test_runs_inside_cdnots():
    from causalts import run_cdnots

    ci = ParCorrHAC(np.zeros((2, 2)))
    g = run_cdnots(df=_chain_frame(), indep_test=ci, num_lags=2, alpha=0.05).cg_tig
    edges = {(int(i), int(j), int(lag)) for i, j, lag in zip(*np.nonzero(g))}
    assert {(0, 1, 1), (1, 2, 1)} <= edges
    assert ci.n_actual_tests > 0


def test_runs_inside_cedar():
    from causalts import run_cedar

    res = run_cedar(
        _chain_frame(),
        ParCorrHAC(np.zeros((2, 2))),
        max_lag=2,
        lag_method="pearson",
    )
    assert res.cg_tig.shape == (3, 3, 3)


@pytest.mark.parametrize("c_condition", ["selected", "always"])
def test_runs_inside_cdnots_plus(c_condition):
    from causalts import run_cdnots_plus

    ci = ParCorrHAC(np.zeros((2, 2)))
    g = run_cdnots_plus(
        df=_chain_frame(), indep_test=ci, num_lags=2, c_condition=c_condition
    ).cg_tig
    edges = {(int(i), int(j), int(lag)) for i, j, lag in zip(*np.nonzero(g))}
    assert {(0, 1, 1), (1, 2, 1)} <= edges


@pytest.mark.parametrize("meat", ["restricted", "unrestricted"])
def test_exact_linear_relation_and_degenerate_column(meat):
    rng = np.random.default_rng(4)
    x = rng.standard_normal(120)
    z = rng.standard_normal(120)
    data = np.column_stack([x, 2.0 * x + 0.5 * z, z, np.ones(120)])
    p, r = ParCorrHAC(data, meat=meat)(0, 1, [2])  # exact given z
    assert p == 0.0 and abs(abs(r) - 1.0) < 1e-9
    # a constant column carries no dependence: same answer as ParCorr
    p_c, _ = ParCorrHAC(data, meat=meat)(0, 3)
    assert p_c == pytest.approx(ParCorr(data, device="cpu")(0, 3)[0])


def test_column_explained_by_z_gives_p_one():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(150)
    z = rng.standard_normal((150, 2))
    y = 1.5 * z[:, 0] - 0.7 * z[:, 1] + 3.0  # exactly determined by Z
    data = np.column_stack([x, y, z])
    for meat in ("restricted", "unrestricted"):
        assert ParCorrHAC(data, meat=meat)(0, 1, [2, 3]) == (1.0, 0.0)


def test_inf_flags_cached_and_checked():
    data = _confounded(120, 4, beta=0.3)
    data[5, 3] = np.inf
    t = ParCorrHAC(data)
    assert t(0, 1, [2])[0] >= 0.0  # the infinite column is not tested
    with pytest.raises(ValueError, match="infinite"):
        t(0, 1, [3])


def test_variance_reports_fallback():
    import warnings

    # a column explained by Z at low df: p = 1 without the fallback or warning
    rng = np.random.default_rng(10)
    z = rng.standard_normal((25, 2))
    data = np.column_stack([rng.standard_normal(25), z @ [1.0, -0.5], z])
    ci = ParCorrHAC(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ci(0, 1, [2, 3]) == (1.0, 0.0)
    assert ci.variance == "hac" and not ci._warned_small
    # a real low-df fallback: warns and reports the i.i.d. variance
    with pytest.warns(UserWarning, match="residual degrees of freedom"):
        ci(0, 2, [3])
    assert ci.variance == "iid"


def test_variance_follows_cache_hits_and_resets_on_copy():
    import copy

    data = _confounded(25, 11, beta=1.0)
    ci = ParCorrHAC(data)
    with pytest.warns(UserWarning, match="residual degrees of freedom"):
        first = ci(0, 1, [2, 3])
    assert ci.variance == "iid"
    # a copy starts fresh; a cached fallback answer marks it again
    dup = copy.deepcopy(ci)
    assert dup.variance == "hac" and not dup._warned_small
    assert dup(0, 1, [2, 3]) == first and dup.n_actual_tests == ci.n_actual_tests
    assert dup.variance == "iid"
    # long series: cache hits stay on the HAC path
    big = ParCorrHAC(_confounded(200, 11))
    big(0, 1, [2])
    big2 = copy.deepcopy(big)
    big2(0, 1, [2])
    assert big2.variance == "hac"


def test_strict_mode_raises_for_too_few_rows():
    from causalts.ci_tests.cit_test import CIUntestableError

    data = _confounded(200, 12)
    data[10:, 0] = np.nan  # 10 complete rows for column 0
    ci = ParCorrHAC(data)
    assert ci(0, 1, [2]) == (1.0, 0.0)  # legacy mode unchanged
    ci.set_strict_untestable()
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        ci(0, 1, [2])
    short = ParCorrHAC(_confounded(10, 12))  # clean but short
    short.set_strict_untestable()
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        short(0, 1, [2])


def test_offsets_do_not_change_the_answer():
    data = _confounded(300, 13)
    p0, r0 = ParCorrHAC(data)(0, 1, [2, 3])
    shifted = data + [1e10, -1e8, 1e7, 1e9]
    p1, r1 = ParCorrHAC(shifted)(0, 1, [2, 3])
    assert r1 == pytest.approx(r0, abs=1e-4)
    assert p1 == pytest.approx(p0, abs=1e-3)
    dep = _confounded(300, 13, beta=0.4) + [1e10, 0.0, 1e7, 0.0]
    assert ParCorrHAC(dep)(0, 1, [2, 3])[0] < 1e-4  # not called degenerate


def test_min_samples_is_part_of_the_cache_identity(tmp_path):
    data = _confounded(200, 14, beta=1.0)
    data[20:, 0] = np.nan  # 20 complete rows
    loose = ParCorrHAC(data, min_samples=10, cache_dir=str(tmp_path))
    assert loose(0, 1, [])[0] < 0.05
    loose.flush_cache()
    default = ParCorrHAC(data, cache_dir=str(tmp_path))
    assert loose.param_hash != default.param_hash
    assert default(0, 1, []) == (1.0, 0.0)
