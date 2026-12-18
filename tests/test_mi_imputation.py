# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Multiple imputation with Rubin pooling (impute="mi")."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.phase3_utils import run_cdnots
from causalts.cedar.discovery import run_cedar
from causalts.ci_tests.cit_test import CIUntestableError
from causalts.ci_tests.gcm import GCM
from causalts.ci_tests.kci import KCI
from causalts.ci_tests.mi_pooled import (
    MICopyError,
    MIPooledCIT,
    mi_pooling_family,
    rubin_pool,
)
from causalts.ci_tests.parcorr import ParCorr
from causalts.ci_tests.wgcm import WGCM
from causalts.imputation import mi_impute, var_em_impute


def _parcorr():
    return ParCorr(np.zeros((4, 3)), device="cpu")


def _chain(seed, T=300, b=0.25, rate=0.0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 3))
    e = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 0] = 0.4 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = b * x[t - 1, 0] + 0.4 * x[t - 1, 1] + e[t, 1]
        x[t, 2] = b * x[t - 1, 1] + 0.4 * x[t - 1, 2] + e[t, 2]
    df = pd.DataFrame(x, columns=list("abc"))
    return df.mask(rng.random(df.shape) < rate) if rate else df


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------- imputer


def test_mi_impute_keeps_observed_and_is_deterministic():
    df = _chain(0, T=120, rate=0.3)
    a = mi_impute(df, m=3, seed=7, n_lags=1)
    b = mi_impute(df, m=3, seed=7, n_lags=1)
    obs = df.notna().to_numpy()
    for fa, fb in zip(a, b):
        assert not fa.isna().any().any()
        assert fa.index.equals(df.index) and list(fa.columns) == list(df.columns)
        np.testing.assert_array_equal(fa.to_numpy(), fb.to_numpy())
        np.testing.assert_array_equal(fa.to_numpy()[obs], df.to_numpy()[obs])
    # copies differ where data were missing (posterior draws, not one fill)
    assert not np.array_equal(a[0].to_numpy(), a[1].to_numpy())
    # copy k depends on (seed, k) only: m=2 is a prefix of m=3
    c = mi_impute(df, m=2, seed=7, n_lags=1)
    np.testing.assert_array_equal(c[1].to_numpy(), a[1].to_numpy())
    # another seed, other draws
    d = mi_impute(df, m=3, seed=8, n_lags=1)
    assert not np.array_equal(d[0].to_numpy(), a[0].to_numpy())


def test_mi_impute_rejects_bad_input():
    df = _chain(0, T=60, rate=0.2)
    with pytest.raises(ValueError, match="m must be"):
        mi_impute(df, m=1)
    bad = df.assign(k=pd.Categorical(["u", "v"] * 30))
    with pytest.raises(ValueError, match="not continuous"):
        mi_impute(bad)
    empty = df.assign(c=np.nan)
    with pytest.raises(ValueError, match="no observed value"):
        mi_impute(empty)


@pytest.mark.parametrize("model", ["var", "spline"])
def test_mi_impute_rejects_duplicate_column_names(model):
    df = _chain(0, T=60, rate=0.2)
    df.columns = ["a", "a", "c"]
    with pytest.raises(
        ValueError,
        match=r"^mi_impute: duplicate column name\(s\) \['a'\]; "
        r"rename them before imputing\.$",
    ):
        mi_impute(df, model=model)


# ----------------------------------------------------------------- pooling


def test_rubin_pool_reduces_to_complete_data_without_spread():
    q, p, fmi = rubin_pool([1.0, 1.0, 1.0], within=0.25)
    assert q == 1.0 and fmi == 0.0
    assert p == pytest.approx(2 * (1 - 0.9772498680518208), rel=1e-6)
    # spread between copies inflates the variance and the p-value
    _, p2, fmi2 = rubin_pool([0.6, 1.0, 1.4], within=0.25)
    assert p2 > p and 0 < fmi2 < 1


def test_identical_copies_reproduce_base_test_exactly():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((200, 4))
    X[:, 1] += 0.3 * X[:, 0]
    w = MIPooledCIT(_parcorr(), m=4)
    w.set_mi_data(X, [X.copy() for _ in range(4)])
    base = ParCorr(X, device="cpu")
    for q in [(0, 1, []), (0, 1, [2, 3]), (2, 3, [0])]:
        assert w(*q) == base(*q)
    # The wrapper's batch runs the base test's batch path (precision matrix),
    # so compare it with that path: the scalar path is a different float
    # computation and need not agree to the last bit across BLAS builds.
    batch_base = ParCorr(X, device="cpu")
    assert w.batch_test([(0, 1, [2])]) == batch_base.batch_test([(0, 1, [2])])


def test_wrapper_rejects_misaligned_copies_and_plain_assignment():
    X = np.random.default_rng(0).standard_normal((50, 3))
    obs = X.copy()
    obs[3, 1] = np.nan
    w = MIPooledCIT(_parcorr(), m=2)
    shifted = np.roll(X, 1, axis=0)
    with pytest.raises(ValueError, match="same embedding"):
        w.set_mi_data(obs, [X, shifted])
    with pytest.raises(AttributeError, match="set_mi_data"):
        w.data = X
    with pytest.raises(ValueError, match="Data not set"):
        MIPooledCIT(_parcorr(), m=2)(0, 1, [])


@pytest.mark.parametrize(
    "make",
    [
        lambda: KCI(np.zeros((10, 3)), device="cpu"),
        lambda: WGCM(np.zeros((10, 3))),
    ],
)
def test_rubin_unavailable_for_nonlinear_tests(make):
    # no Rubin analogue; impute="mi" pools their p-values instead (D2 by
    # default, tests/test_mi_nonlinear_pool.py), and asking for Rubin raises
    with pytest.raises(NotImplementedError, match="Rubin"):
        mi_pooling_family(make())
    df = _chain(0, T=80, rate=0.2)
    kw = {"pooling": "rubin"}
    with pytest.raises(ValueError, match="no Rubin pooling rule"):
        run_cdnots(
            df,
            make(),
            num_lags=1,
            include_C=False,
            impute="mi",
            impute_kwargs=kw,
        )
    with pytest.raises(ValueError, match="no Rubin pooling rule"):
        run_cedar(df, make(), max_lag=1, impute="mi", impute_kwargs=kw)


def test_supported_families():
    assert mi_pooling_family(_parcorr()) == "fisher_z"
    assert mi_pooling_family(GCM(np.zeros((10, 3)))) == "moment"


# --------------------------------------------- complete-data identity (API)


def test_cdnots_complete_data_identity():
    df = _chain(1, T=200)
    r0 = run_cdnots(df, _parcorr(), num_lags=1, include_C=True, return_pvals=True)
    with pytest.warns(UserWarning, match="no NaN"):
        r1 = run_cdnots(
            df, _parcorr(), num_lags=1, include_C=True, impute="mi", return_pvals=True
        )
    np.testing.assert_array_equal(r0.cg_tig, r1.cg_tig)
    np.testing.assert_array_equal(r0.pvalue_matrix, r1.pvalue_matrix)


def test_cedar_complete_data_identity():
    df = _chain(1, T=200)
    r0 = run_cedar(df, _parcorr(), max_lag=2)
    with pytest.warns(UserWarning, match="no NaN"):
        r1 = run_cedar(df, _parcorr(), max_lag=2, impute="mi")
    np.testing.assert_array_equal(r0.cg_tig, r1.cg_tig)
    np.testing.assert_array_equal(r0.pvalue_matrix, r1.pvalue_matrix)


def test_pcmciplus_complete_data_identity():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    df = _chain(1, T=200)
    g0, i0 = run_pcmciplus(df, tau_max=1)
    with pytest.warns(UserWarning, match="no NaN"):
        g1, i1 = run_pcmciplus(df, tau_max=1, impute="mi")
    np.testing.assert_array_equal(g0, g1)
    np.testing.assert_array_equal(i0["p_matrix"], i1["p_matrix"])


def test_pcmci_mi_runs_and_rejects_unsupported():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmci

    df = _chain(2, T=200, rate=0.3)
    kw = {"m": 3, "seed": 0}
    g1, _ = run_pcmci(df, tau_max=1, impute="mi", impute_kwargs=kw)
    g2, _ = run_pcmci(df, tau_max=1, impute="mi", impute_kwargs=kw)
    np.testing.assert_array_equal(g1, g2)
    assert g1[0, 1, 1] == 1 or g1[1, 2, 1] == 1
    with pytest.raises(NotImplementedError):
        run_pcmci(df, tau_max=1, ci_test="tigramite:cmiknn", impute="mi")
    with pytest.raises(ValueError, match="impute must be"):
        run_pcmci(df, tau_max=1, impute="causal_iterative")


# ------------------------------------------------------------- determinism


def test_cdnots_mi_deterministic_under_seed():
    df = _chain(4, T=200, rate=0.3)
    kw = {"m": 4, "seed": 11}
    rp = {"return_pvals": True}
    r1 = _quiet(
        run_cdnots, df, _parcorr(), num_lags=1, impute="mi", impute_kwargs=kw, **rp
    )
    r2 = _quiet(
        run_cdnots, df, _parcorr(), num_lags=1, impute="mi", impute_kwargs=kw, **rp
    )
    np.testing.assert_array_equal(r1.cg_tig, r2.cg_tig)
    np.testing.assert_array_equal(r1.pvalue_matrix, r2.pvalue_matrix)
    r3 = _quiet(
        run_cdnots,
        df,
        _parcorr(),
        num_lags=1,
        impute="mi",
        impute_kwargs={"m": 4, "seed": 12},
        **rp,
    )
    assert not np.array_equal(
        np.nan_to_num(r1.pvalue_matrix), np.nan_to_num(r3.pvalue_matrix)
    )


def test_cdnots_mi_rejects_bad_options():
    df = _chain(4, T=120, rate=0.2)
    with pytest.raises(ValueError, match="unknown"):
        run_cdnots(df, _parcorr(), num_lags=1, impute="mi", impute_kwargs={"p": 2})
    with pytest.raises(NotImplementedError, match="discrete"):
        run_cdnots(df, _parcorr(), num_lags=1, impute="mi", discrete_cols=["a"])
    block = np.repeat([0, 1], 60)
    with pytest.raises(ValueError, match="block_id"):
        run_cdnots(df, _parcorr(), num_lags=1, impute="mi", block_id=block)


def test_cedar_mi_deterministic_under_seed():
    df = _chain(5, T=200, rate=0.3)
    kw = {"m": 3, "seed": 1}
    r1 = _quiet(run_cedar, df, _parcorr(), max_lag=1, impute="mi", impute_kwargs=kw)
    r2 = _quiet(run_cedar, df, _parcorr(), max_lag=1, impute="mi", impute_kwargs=kw)
    np.testing.assert_array_equal(r1.cg_tig, r2.cg_tig)
    np.testing.assert_array_equal(r1.pvalue_matrix, r2.pvalue_matrix)


# ---------------------------------------------------- calibration and power


def _null_draw(seed, T=120, rate=0.4):
    """x _|_ y | z, with gaps in z only: the case where a single fill fails."""
    rng = np.random.default_rng(seed)
    z = np.zeros(T)
    for t in range(1, T):
        z[t] = 0.5 * z[t - 1] + rng.standard_normal()
    x = z + 0.5 * rng.standard_normal(T)
    y = z + 0.5 * rng.standard_normal(T)
    df = pd.DataFrame({"x": x, "y": y, "z": z})
    df.loc[rng.random(T) < rate, "z"] = np.nan
    return df


def test_null_calibration_gaps_in_conditioning_variable():
    reps, m = 200, 5
    rej_mi = rej_ve = 0
    for r in range(reps):
        df = _null_draw(r)
        frames = mi_impute(df, m=m, seed=r, n_lags=1, n_sweeps=20)
        w = MIPooledCIT(_parcorr(), m=m, seed=r)
        w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
        rej_mi += w(0, 1, [2])[0] < 0.05
        if r < 50:
            filled = _quiet(var_em_impute, df, p=1).to_numpy()
            rej_ve += ParCorr(filled, device="cpu")(0, 1, [2])[0] < 0.05
    # alpha = 0.05; binomial(200, .05) puts 99% of the mass below 0.095
    assert rej_mi / reps <= 0.095
    # the single fill it replaces is badly anti-conservative here
    assert rej_ve / 50 > 0.5


def test_power_beats_complete_case_on_chain_at_40pct_mcar():
    hits = {None: 0, "mi": 0}
    for s in range(8):
        df = _chain(100 + s, T=300, b=0.25, rate=0.4)
        for imp in hits:
            g = _quiet(
                run_cdnots,
                df,
                _parcorr(),
                num_lags=1,
                include_C=False,
                impute=imp,
                impute_kwargs={"m": 5, "seed": s} if imp else None,
            ).cg_tig
            hits[imp] += int(g[0, 1, 1]) + int(g[1, 2, 1])
    assert hits["mi"] > hits[None]


# --------------------------------------------------------------------- CLI


@pytest.mark.parametrize("algo", ["cdnots", "cedar"])
def test_cli_impute_mi(tmp_path, algo):
    import json

    from click.testing import CliRunner

    from causalts.cli import main

    csv = tmp_path / "gaps.csv"
    _chain(6, T=200, rate=0.2).to_csv(csv, index=False)
    args = ["-o", str(tmp_path), "-s", "0", "discover", str(csv), "-a", algo]
    args += ["--max-lag", "1", "--impute", "mi", "--impute-kwargs", '{"m": 3}']
    res = CliRunner().invoke(main, [*args, "--json"])
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output[res.output.index("{") :])
    assert summary["impute"] == "mi"


def test_cli_impute_mi_rejected_for_other_algorithms(tmp_path):
    from click.testing import CliRunner

    from causalts.cli import main

    csv = tmp_path / "gaps.csv"
    _chain(6, T=120, rate=0.2).to_csv(csv, index=False)
    args = ["-o", str(tmp_path), "discover", str(csv), "-a", "grace"]
    res = CliRunner().invoke(main, [*args, "--max-lag", "1", "--impute", "mi"])
    assert res.exit_code == 2
    assert "cdnots, cdnots+, cedar, pcmci and pcmciplus only" in res.output


# ------------------------------------------------------- option validation


@pytest.mark.parametrize(
    "kw", [{"m": 1}, {"m": 2.5}, {"n_lags": -1}, {"n_sweeps": 0}, {"seed": "a"}]
)
def test_mi_settings_reject_bad_values(kw):
    from causalts.cdnots.phase3_utils import _mi_settings

    with pytest.raises(ValueError, match="must be an integer"):
        _mi_settings(kw, max_lag=1)


def test_numpy_seed_draws_the_same_copies_as_int_seed():
    df = _chain(7, T=120, rate=0.2)
    a = mi_impute(df, m=2, seed=3, n_lags=1, n_sweeps=2)
    b = mi_impute(df, m=2, seed=np.int64(3), n_lags=1, n_sweeps=2)
    for fa, fb in zip(a, b):
        pd.testing.assert_frame_equal(fa, fb)


def test_wrapper_accepts_scalar_condition_set():
    df = _chain(8, T=150, rate=0.2)
    frames = mi_impute(df, m=3, seed=0, n_lags=1, n_sweeps=2)
    w = MIPooledCIT(_parcorr(), m=3, seed=0)
    w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    assert w(0, 1, 2) == w(0, 1, [2])


# --------------------------------------------------- review fixes (Codex)


def _ar1(seed, T, phi=0.9, rate=0.4):
    rng = np.random.default_rng(seed)
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    df = pd.DataFrame({"x": x})
    df.loc[rng.random(T) < rate, "x"] = np.nan
    return df


def test_temporal_imputation_keeps_markov_null_calibrated():
    # X_t _|_ X_{t-2} | X_{t-1} in an AR(1): the lag/lead MICE imputer, which
    # gave every shifted occurrence of a cell its own value, rejected ~20%.
    reps, m = 150, 5
    rej = 0
    for r in range(reps):
        df = _ar1(r, T=400)
        frames = mi_impute(df, m=m, seed=r, n_lags=2, n_sweeps=20)
        copies = []
        for f in frames:
            v = f["x"].to_numpy()
            copies.append(np.column_stack([v[2:], v[:-2], v[1:-1]]))
        v = df["x"].to_numpy()
        w = MIPooledCIT(_parcorr(), m=m, seed=r)
        w.set_mi_data(np.column_stack([v[2:], v[:-2], v[1:-1]]), copies)
        rej += w(0, 1, [2])[0] < 0.05
    # binomial(150, .05) puts 99% of the mass at or below 0.1
    assert rej / reps <= 0.1


def test_exog_enters_the_imputation_model():
    # x = C + e, y = C + e with gaps in x; testing x _|_ y | C needs C in the
    # imputation model (without it, the review measured 24% rejections).
    reps, m, T = 150, 5, 200
    C = 3.0 * np.arange(T) / T
    rej = 0
    for r in range(reps):
        rng = np.random.default_rng(r)
        df = pd.DataFrame(
            {"x": C + rng.standard_normal(T), "y": C + rng.standard_normal(T)}
        )
        df.loc[rng.random(T) < 0.4, "x"] = np.nan
        obs = np.column_stack([df.to_numpy(), C])
        frames = mi_impute(df, m=m, seed=r, n_lags=1, n_sweeps=20, exog=C)
        w = MIPooledCIT(_parcorr(), m=m, seed=r)
        w.set_mi_data(obs, [np.column_stack([f.to_numpy(), C]) for f in frames])
        rej += w(0, 1, [2])[0] < 0.05
    assert rej / reps <= 0.1


def test_mi_impute_rejects_bad_exog():
    df = _chain(0, T=60, rate=0.2)
    with pytest.raises(ValueError, match="rows"):
        mi_impute(df, exog=np.arange(59.0))
    with pytest.raises(ValueError, match="finite"):
        mi_impute(df, exog=np.r_[np.nan, np.arange(59.0)])


@pytest.mark.parametrize("algo", ["cdnots", "cedar"])
def test_c_basis_is_passed_to_the_imputer(monkeypatch, algo):
    import causalts.imputation as imputation

    seen = {}
    real = imputation.mi_impute

    def spy(df, **kw):
        seen["exog"] = kw.get("exog")
        seen["cols"] = list(df.columns)
        return real(df, **kw)

    monkeypatch.setattr(imputation, "mi_impute", spy)
    df = _chain(9, T=150, rate=0.2)
    kw = {"m": 2, "seed": 0, "n_sweeps": 2}
    if algo == "cdnots":
        _quiet(
            run_cdnots,
            df,
            _parcorr(),
            num_lags=1,
            include_C=True,
            c_preset="linear+sin",
            impute="mi",
            impute_kwargs=kw,
        )
    else:
        _quiet(
            run_cedar,
            df,
            _parcorr(),
            max_lag=1,
            include_C=True,
            c_preset="linear+sin",
            impute="mi",
            impute_kwargs=kw,
        )
    from causalts.cdnots.phase3_utils import make_c_array

    assert seen["cols"] == list(df.columns)
    np.testing.assert_allclose(seen["exog"], make_c_array(150, "linear+sin"))


def test_gcm_mi_moment_matches_call_and_is_rubin_pooled():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 3))
    X[:, 0] += X[:, 2]
    X[:, 1] += X[:, 2]
    g = GCM(X)
    p, stat, est, var = g.mi_moment(0, 1, [2])
    assert (p, stat) == pytest.approx(g(0, 1, [2]))
    assert est / np.sqrt(var) == pytest.approx(stat)

    obs = X.copy()
    obs[rng.random(200) < 0.3, 2] = np.nan
    copies = [X.copy() for _ in range(3)]
    for k, c in enumerate(copies):
        miss = np.isnan(obs[:, 2])
        c[miss, 2] = X[miss, 2] + 0.3 * np.random.default_rng(k).standard_normal(
            miss.sum()
        )
    w = MIPooledCIT(GCM(np.zeros((10, 3))), m=3)
    w.set_mi_data(obs, copies)
    moments = [GCM(c).mi_moment(0, 1, [2]) for c in copies]
    est = [mo[2] for mo in moments]
    var = [mo[3] for mo in moments]
    _, p_ref, _ = rubin_pool(est, var)
    assert w(0, 1, [2])[0] == pytest.approx(p_ref)


def test_rubin_pool_uses_per_copy_variances():
    # Same estimate .4 in both copies; with standard errors .01 and .1 the
    # pooled test must reject (the old z-pooling gave p = .61).
    _, p, fmi = rubin_pool([0.4, 0.4], [0.01**2, 0.1**2])
    assert p < 1e-4 and fmi == 0.0


def test_rubin_pool_df_methods_and_fmi():
    q = [0.1, 0.3, 0.2, 0.25]
    _, p_br, fmi_br = rubin_pool(q, 0.01, df_complete=20)
    _, p_r, fmi_r = rubin_pool(q, 0.01, df_method="rubin")
    # Barnard-Rubin df is never larger than Rubin's, so its p is larger.
    assert p_br > p_r
    B = np.var(q, ddof=1)
    r = 1.25 * B / 0.01
    lam = r / (1 + r)
    df_old = 3 / lam**2
    assert fmi_r == pytest.approx((r + 2 / (df_old + 3)) / (1 + r))
    with pytest.raises(ValueError, match="df_method"):
        rubin_pool(q, 0.01, df_method="x")


def test_fisher_pooling_uses_residual_df():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 3))
    obs = X.copy()
    obs[:20, 2] = np.nan
    copies = []
    for k in range(3):
        c = X.copy()
        c[:20, 2] = np.random.default_rng(k).standard_normal(20)
        copies.append(c)
    w = MIPooledCIT(_parcorr(), m=3)
    w.set_mi_data(obs, copies)
    p, _ = w(0, 1, [2])
    z = [np.arctanh(ParCorr(c, device="cpu")(0, 1, [2])[1]) for c in copies]
    _, p_ref, fmi = rubin_pool(z, 1 / (60 - 1 - 3), df_complete=60 - 1 - 2)
    assert p == pytest.approx(p_ref)
    assert w.last_fmi == pytest.approx(fmi)


def _mi_on(df, m=3, test=None, n_sweeps=5, seed=0):
    frames = mi_impute(df, m=m, seed=seed, n_lags=1, n_sweeps=n_sweeps)
    w = MIPooledCIT(_parcorr() if test is None else test, m=m)
    w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    return w


def _fake_bases(w, answers):
    """Make copy k of ``w`` answer ``answers[k]`` (a value or an exception)."""

    def run(base, x, y, z):
        r = answers[w._bases.index(base)]
        if isinstance(r, BaseException):
            raise r
        return r

    w._run_base = run


def test_valid_exact_null_copy_is_pooled_not_dropped():
    # B1: (p=1, stat=0) is a valid exact-null answer; it must be pooled.
    w = _mi_on(_chain(5, T=200, rate=0.3), m=4)
    _fake_bases(w, [(1.0, 0.0), (0.01, 0.30), (0.02, 0.25), (0.03, 0.20)])
    p, _ = w(0, 1, [2])
    assert w.n_untestable == 0 and np.isfinite(p)
    z = np.arctanh([0.0, 0.30, 0.25, 0.20])
    n = w.sample_size
    assert p == pytest.approx(rubin_pool(z, 1 / (n - 4), df_complete=n - 3)[1])


def test_one_untestable_copy_makes_the_query_untestable():
    w = _mi_on(_chain(5, T=200, rate=0.3), m=3)
    err = CIUntestableError("numerical_failure", "singular")
    _fake_bases(w, [(0.2, 0.1), err, (0.3, 0.12)])
    with pytest.raises(CIUntestableError, match="copy 1"):
        w(0, 1, [2])
    assert w.n_untestable == 1 and w.untestable_counts == {"numerical_failure": 1}
    assert w.last_fmi is None
    # Cached: raises again without recomputing or recounting.
    n_act = w.n_actual_tests
    with pytest.raises(CIUntestableError):
        w(0, 1, [2])
    assert w.n_actual_tests == n_act and w.n_untestable == 1


def test_min_valid_is_gone():
    with pytest.raises(TypeError):
        MIPooledCIT(_parcorr(), m=3, min_valid=2)


def test_too_few_embedded_rows_is_untestable():
    df = _chain(5, T=40, rate=0.3)
    w = _mi_on(df, m=2)  # 40 rows pass the default min_samples=30
    w(0, 1, [2])
    small = MIPooledCIT(ParCorr(np.zeros((4, 2)), device="cpu", min_samples=50), m=2)
    frames = mi_impute(df, m=2, seed=0, n_lags=1, n_sweeps=2)
    small.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        small(0, 1, [2])
    out = small.batch_test_status([(0, 1, [2]), (0, 2, [])])
    assert all(isinstance(r, CIUntestableError) for r in out)
    with pytest.raises(CIUntestableError):
        small.batch_test([(0, 1, [2])])


@pytest.mark.parametrize(
    "bad, match",
    [
        ((np.nan, 0.1), "p-value"),
        ((np.inf, 0.1), "p-value"),
        ((1.5, 0.1), "p-value"),
        ((-0.1, 0.1), "p-value"),
        ((0.2, np.nan), "statistic"),
        ((0.2, np.inf), "statistic"),
    ],
)
def test_invalid_copy_answer_raises_with_context(bad, match):
    # B2: never a NaN pooled p-value; the error names query, copy, test, shape.
    w = _mi_on(_chain(5, T=200, rate=0.3), m=3)
    _fake_bases(w, [(0.2, 0.1), bad, (0.3, 0.12)])
    with pytest.raises(MICopyError, match=match) as ei:
        w(0, 1, [2])
    msg = str(ei.value)
    assert "copy 1 of 3" in msg and "ParCorr" in msg and "shape" in msg


def test_pvalue_family_accepts_infinite_statistic_of_a_perfect_fit():
    # RAFTCI returns (0.0, inf) for a near-perfect fit; p-value pooling only
    # uses p, so the copy is valid and the run must not abort.
    from causalts.ci_tests.raft import RAFTCI

    df = _chain(5, T=200, rate=0.3)
    w = MIPooledCIT(RAFTCI(np.zeros((10, 3))), m=3, pooling="d2")
    frames = mi_impute(df, m=3, seed=0, n_lags=1, n_sweeps=5)
    w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    _fake_bases(w, [(0.0, np.inf), (0.01, 5.0), (0.02, 4.0)])
    p, stat = w(0, 1, [2])
    assert 0.0 <= p <= 1.0 and stat == np.inf
    for bad in [(0.01, -np.inf), (0.01, np.nan)]:
        w2 = MIPooledCIT(RAFTCI(np.zeros((10, 3))), m=3, pooling="d2")
        w2.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
        _fake_bases(w2, [(0.0, np.inf), bad, (0.02, 4.0)])
        with pytest.raises(MICopyError, match="statistic"):
            w2(0, 1, [2])


@pytest.mark.parametrize(
    "bad, exc",
    [
        ((0.2, 2.0, 0.1, 0.0), CIUntestableError),  # zero variance: untestable
        ((0.2, 2.0, 0.1, -1.0), MICopyError),
        ((0.2, 2.0, 0.1, np.inf), MICopyError),
        ((0.2, 2.0, np.inf, 0.01), MICopyError),
        ((0.2, 2.0, None, None), MICopyError),
    ],
)
def test_invalid_moment_answer(bad, exc):
    df = _chain(5, T=200, rate=0.3)
    w = _mi_on(df, m=2, test=GCM(np.zeros((10, 3))))
    _fake_bases(w, [(0.2, 2.0, 0.1, 0.005), bad])
    with pytest.raises(exc):
        w(0, 1, [2])


def test_base_test_raising_on_copy_k_is_reraised_with_context():
    w = _mi_on(_chain(5, T=200, rate=0.3), m=3)
    _fake_bases(w, [(0.2, 0.1), (0.3, 0.1), RuntimeError("boom")])
    with pytest.raises(MICopyError, match="copy 2 of 3") as ei:
        w(0, 1, [2])
    assert isinstance(ei.value.__cause__, RuntimeError)
    assert "X=0" in str(ei.value) and "Z=[2]" in str(ei.value)


def test_inf_in_a_completed_copy_is_rejected():
    df = _chain(5, T=200, rate=0.3)
    frames = mi_impute(df, m=2, seed=0, n_lags=1, n_sweeps=2)
    copies = [f.to_numpy().copy() for f in frames]
    miss = np.argwhere(df.isna().to_numpy())[0]
    copies[1][tuple(miss)] = np.inf
    w = MIPooledCIT(_parcorr(), m=2)
    with pytest.raises(ValueError, match="infinite"):
        w.set_mi_data(df.to_numpy(), copies)


@pytest.mark.parametrize(
    "est, within, kw, match",
    [
        ([1.0], [1.0], {}, "at least 2"),
        ([1.0, 2.0], [-1.0, -1.0], {}, "variances"),
        ([1.0, 2.0], [0.0, 1.0], {}, "variances"),
        ([1.0, 2.0], [np.inf, 1.0], {}, "variances"),
        ([1.0, np.inf], [1.0, 1.0], {}, "estimates"),
        ([1.0, np.nan], [1.0, 1.0], {}, "estimates"),
        ([1.0, 2.0], [1.0, 1.0], {"df_complete": 0}, "df_complete"),
        ([1.0, 2.0], [1.0, 1.0], {"df_complete": np.nan}, "df_complete"),
    ],
)
def test_rubin_pool_validates(est, within, kw, match):
    with pytest.raises(ValueError, match=match):
        rubin_pool(est, within, **kw)


def test_set_lag_structure_changes_the_cache_key():
    df = _chain(3, T=200, rate=0.3)
    frames = mi_impute(df, m=2, seed=0, n_lags=1, n_sweeps=2)
    w = MIPooledCIT(GCM(np.zeros((10, 3))), m=2)
    w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    w.set_lag_structure(n_vars=3, lags=[0, 1])
    h1 = w.param_hash
    w(0, 1, [2])
    w.set_lag_structure(n_vars=3, lags=[0, 1, 2, 3, 4, 5])
    assert w.param_hash != h1
    fresh = MIPooledCIT(GCM(np.zeros((10, 3))), m=2)
    fresh.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    fresh.set_lag_structure(n_vars=3, lags=[0, 1, 2, 3, 4, 5])
    assert w(0, 1, [2]) == fresh(0, 1, [2])


def test_pcmci_mi_rejects_unsupported_test_on_complete_data():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmci

    with pytest.raises(NotImplementedError):
        run_pcmci(_chain(2, T=120), tau_max=1, ci_test="tigramite:cmiknn", impute="mi")


def test_equal_statistics_with_different_moments_are_pooled():
    # Both copies have statistic .4/.1 = .04/.01 = 4, but different moments:
    # the identity shortcut must not fire (it gave p = 6.3e-5).
    w = MIPooledCIT(GCM(np.zeros((10, 3))), m=2)
    p_each = 2 * 3.167124183311992e-05
    out = w._pool([(p_each, 4.0, 0.4, 0.01), (p_each, 4.0, 0.04, 0.0001)], [2])
    assert out[0] == pytest.approx(0.607136, abs=1e-5)
    assert out[0] == pytest.approx(rubin_pool([0.4, 0.04], [0.01, 0.0001])[1])
    # Fully identical moments still return copy 0 unchanged.
    same = (p_each, 4.0, 0.4, 0.01)
    assert w._pool([same, same], [2]) == (p_each, 4.0)
    assert w.last_fmi == 0.0


@pytest.mark.parametrize("batch", [False, True])
def test_cached_query_restores_its_own_fmi(batch):
    df = _chain(5, T=200, rate=0.3)
    frames = mi_impute(df, m=3, seed=0, n_lags=1, n_sweeps=5)
    w = MIPooledCIT(_parcorr(), m=3)
    w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])

    def ask(x, y, z):
        if batch:
            return w.batch_test([(x, y, z)])[0]
        return w(x, y, z)

    ask(0, 1, [2])
    fmi_a = w.last_fmi
    ask(0, 2, [1])
    fmi_b = w.last_fmi
    assert fmi_a != fmi_b
    ask(0, 1, [2])
    assert w.last_fmi == fmi_a

    # An untestable query caches its status (fmi None) and re-raises.
    def untestable(base, x, y, z):
        raise CIUntestableError("numerical_failure")

    w._run_base = untestable
    with pytest.raises(CIUntestableError):
        w(1, 2, [0])
    assert w.last_fmi is None
    ask(0, 1, [2])
    assert w.last_fmi == fmi_a
    with pytest.raises(CIUntestableError):
        w(1, 2, [0])
    assert w.last_fmi is None


def test_pcmci_adapters_register_the_query_lag_depth():
    # GCM/PCM size their cross-fitting embargo from the lag layout; without
    # it the PCMCI adapters left every clone at the default gap of 1.
    from causalts.tigramite_discovery import (
        CITestAdapter,
        _ArrayFrame,
        _MICITestAdapter,
    )

    df = _chain(7, T=200, rate=0.2)
    frames = mi_impute(df, m=3, seed=0, n_lags=3, n_sweeps=5)
    X, Y, Z = [(0, -1)], [(1, 0)], [(0, -3), (1, -1)]
    a = _MICITestAdapter(
        GCM(np.zeros((10, 3))),
        df.to_numpy(),
        [f.to_numpy() for f in frames],
        m=3,
        seed=0,
    )
    a.set_dataframe(_ArrayFrame(frames[0].to_numpy()))
    _val, p = a.run_test(X, Y, Z, tau_max=2)
    assert [b._fitter.effective_gap for b in a._mi.bases] == [3, 3, 3]
    # Same answer as the pooled test given the layout by hand.
    obs, _ = a._array_on(a._observed, X, Y, Z, 2, "2xtau_max")
    copies = [a._array_on(f, X, Y, Z, 2, "2xtau_max")[0].T for f in a._frames]
    ref = MIPooledCIT(GCM(np.zeros((10, 3))), m=3)
    ref.set_mi_data(obs.T, copies)
    ref.set_lag_structure(n_vars=3, lags=[0, 1, 2, 3])
    assert p == ref(0, 1, [2, 3])[0]

    g = GCM(np.zeros((10, 3)))
    plain = CITestAdapter(g)
    plain.set_dataframe(_ArrayFrame(_chain(7, T=200).to_numpy()))
    plain.run_test(X, Y, Z, tau_max=2)
    assert g._fitter.effective_gap == 3
    # A lag-0 query keeps the default embargo of 1, never less.
    plain.run_test([(0, 0)], [(1, 0)], None, tau_max=2)
    assert g._fitter.effective_gap == 1


def _ar1_long_gap(phi=0.99, T=500):
    rng = np.random.default_rng(0)
    x = np.zeros(T)
    x[0] = rng.standard_normal() / np.sqrt(1 - phi**2)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    miss = np.zeros((T, 1), bool)
    miss[100:300] = True
    # Exact conditional SD of x_200 given x_99 and x_300 (stationary AR(1)).
    s2 = 1 / (1 - phi**2)
    a, b = 101, 100
    var = s2 * (1 - phi ** (2 * a)) * (1 - phi ** (2 * b)) / (1 - phi ** (2 * (a + b)))
    return x, miss, np.sqrt(var)


def test_joint_draw_matches_the_exact_conditional_on_a_long_gap():
    # Known parameters: the joint draw is the exact Gaussian conditional
    # (the single-site sampler gave SD 2.48 against 6.20 after 50 sweeps).
    from causalts.imputation import _draw_unknowns, _precision_bands

    x, miss, sd_exact = _ar1_long_gap()
    T = len(x)
    Qb, h = _precision_bands(
        np.array([[0.0], [0.99]]), np.eye(1), 1, 0, None, T + 1, 1e6
    )
    W0 = np.vstack([np.zeros((1, 1)), x.reshape(-1, 1)])
    unk = np.vstack([np.ones((1, 1), bool), miss])
    rng = np.random.default_rng(1)
    mids = []
    for _ in range(3000):
        W = W0.copy()
        _draw_unknowns(W, unk, Qb, h, rng)
        mids.append(W[201, 0])
        assert np.array_equal(W[1:][~miss], x[~miss[:, 0]])
    assert np.std(mids) == pytest.approx(sd_exact, rel=0.05)


def test_long_gap_is_not_under_dispersed_with_drawn_parameters():
    x, miss, sd_exact = _ar1_long_gap()
    df = pd.DataFrame({"x": x}).mask(miss)
    mids = [f["x"].iloc[200] for f in mi_impute(df, m=100, seed=0, n_lags=1)]
    # Parameter uncertainty adds spread; it must not fall well below exact.
    assert np.std(mids) > 0.85 * sd_exact


def test_first_row_uses_exog_through_a_fixed_presample_prior():
    # x = 10 C + N(0, 1) with only x_0 missing: x_0 | C_0 = 0 is about N(0, 1).
    # The old prior (the current series' mean and covariance) gave 4.69 / 3.02.
    T = 200
    rng = np.random.default_rng(0)
    C = np.linspace(0, 1, T)
    df = pd.DataFrame({"x": 10 * C + rng.standard_normal(T)})
    df.iloc[0, 0] = np.nan
    v = np.array([f["x"].iloc[0] for f in mi_impute(df, m=200, n_lags=1, exog=C)])
    assert abs(v.mean()) < 0.4
    assert 0.8 < v.std() < 1.25


def test_joint_draw_is_the_dense_gaussian_conditional():
    # VAR(2), two variables, one exog, latent pre-sample rows: build the joint
    # precision from the definition and compare the conditional mean and
    # covariance of the unknown cells with the banded solver's.
    from causalts.imputation import _draw_unknowns, _precision_bands

    rng = np.random.default_rng(3)
    d, p, q, T, kappa = 2, 2, 1, 12, 0.7
    B = rng.normal(scale=0.4, size=(1 + q + d * p, d))
    L = rng.normal(size=(d, d))
    Sigma = L @ L.T + 0.5 * np.eye(d)
    E = rng.normal(size=(T, q))
    mu0 = rng.normal(size=d)
    n = (T + p) * d
    # Residuals u = R x - m, plus the pre-sample prior rows.
    R = np.zeros((T * d, n))
    m = np.zeros(T * d)
    for s in range(T):
        r = slice(s * d, (s + 1) * d)
        R[r, (s + p) * d : (s + p + 1) * d] = np.eye(d)
        for k in range(1, p + 1):
            Ak = B[1 + q + (k - 1) * d : 1 + q + k * d].T
            R[r, (s + p - k) * d : (s + p - k + 1) * d] = -Ak
        m[r] = B[0] + E[s] @ B[1 : 1 + q]
    Pi = np.kron(np.eye(T), np.linalg.inv(Sigma))
    Q = R.T @ Pi @ R
    h = R.T @ Pi @ m
    Q[: p * d, : p * d] += np.eye(p * d) / kappa
    h[: p * d] += np.tile(mu0, p) / kappa

    W = rng.normal(size=(T + p, d))
    unk = np.vstack([np.ones((p, d), bool), rng.random((T, d)) < 0.4])
    u, o = unk.ravel(), ~unk.ravel()
    mean_ref = np.linalg.solve(Q[np.ix_(u, u)], h[u] - Q[np.ix_(u, o)] @ W.ravel()[o])
    cov_ref = np.linalg.inv(Q[np.ix_(u, u)])

    Qb, hb = _precision_bands(B, Sigma, p, q, E, T + p, kappa, mu0)

    class Fixed:
        def __init__(self, z):
            self.z = z

        def standard_normal(self, size):
            return self.z

    W_mean = W.copy()
    _draw_unknowns(W_mean, unk, Qb, hb, Fixed(np.zeros(u.sum())))
    assert np.allclose(W_mean.ravel()[u], mean_ref, atol=1e-10)
    assert np.array_equal(W_mean.ravel()[o], W.ravel()[o])
    cols = []
    for i in range(u.sum()):
        Wi = W.copy()
        _draw_unknowns(Wi, unk, Qb, hb, Fixed(np.eye(u.sum())[i]))
        cols.append(Wi.ravel()[u] - mean_ref)
    Uinv = np.array(cols).T
    assert np.allclose(Uinv @ Uinv.T, cov_ref, atol=1e-10)


def test_single_unknown_cell_draws_from_its_conditional():
    # One unknown cell: a 1x1 banded system, which SciPy 1.14 and older could
    # not solve (IndexError in solve_banded). Mean h'/q, variance 1/q.
    from causalts.imputation import _draw_unknowns, _precision_bands

    B, Sigma = np.array([[0.1], [0.5]]), np.array([[2.0]])
    T = 6
    W = np.arange(T + 1, dtype=float).reshape(-1, 1)
    unk = np.zeros_like(W, bool)
    unk[3] = True
    Qb, hb = _precision_bands(B, Sigma, 1, 0, None, T + 1, 1e6)
    # x_3 enters residuals 3 and 4: q = (1 + 0.5**2) / 2
    q = (1 + 0.5**2) / 2.0
    mean = ((0.1 + 0.5 * W[2, 0]) + 0.5 * (W[4, 0] - 0.1)) / 2.0 / q

    class Fixed:
        def __init__(self, z):
            self.z = np.array([z])

        def standard_normal(self, size):
            assert size == 1
            return self.z

    for z in (0.0, 1.0):
        Wi = W.copy()
        _draw_unknowns(Wi, unk, Qb, hb, Fixed(z))
        assert Wi[3, 0] == pytest.approx(mean + z / np.sqrt(q), rel=1e-12)
        assert np.array_equal(np.delete(Wi, 3), np.delete(W, 3))


def test_unidentified_correlation_stays_bounded():
    # x observed on even rows only, y on odd rows only: the data say nothing
    # about their correlation. Under the old improper covariance prior the
    # completed-data |corr| drifted to 1 (median 0.99999995 by 3,000 sweeps).
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(80), rng.standard_normal(80)
    x[1::2] = np.nan
    y[0::2] = np.nan
    df = pd.DataFrame({"x": x, "y": y})
    med = []
    for it in (50, 1000):
        fr = mi_impute(df, m=24, seed=0, n_lags=0, n_sweeps=it)
        r = np.array([np.corrcoef(f["x"], f["y"])[0, 1] for f in fr])
        assert np.abs(r).max() < 0.99
        # mean of 24 copies, SD about 0.75: a 2.5-SE bound against a sign bias
        assert abs(r.mean()) < 0.4
        med.append(np.median(np.abs(r)))
    # No drift: the posterior (median |rho| about 0.70 under the prior) is
    # reached by sweep 50 and stays there.
    assert med[1] < 0.9 and abs(med[1] - med[0]) < 0.15


def test_constant_observed_column_is_rejected():
    with pytest.raises(ValueError, match="constant observed values"):
        mi_impute(pd.DataFrame({"x": [np.nan] + [1.0] * 19}), m=2)
    df = _chain(0, T=60, rate=0.2).assign(k=[np.nan] * 59 + [3.0])
    with pytest.raises(ValueError, match=r"\['k'\]"):
        mi_impute(df, m=2)


def test_trailing_gap_is_simulated_forward_exactly():
    # Fixed explosive coefficient, 500 trailing missing rows: the joint
    # precision lost almost all of the variance (SD 1.8e7 against 1.2e11).
    # The suffix is now simulated forward from its exact conditional.
    from causalts.imputation import (
        _draw_unknowns,
        _precision_bands,
        _simulate_forward,
    )

    phi, n_obs, n_miss = 1.05, 200, 500
    rng = np.random.default_rng(0)
    x = np.zeros(n_obs + n_miss)
    for t in range(1, n_obs):
        x[t] = 0.5 * x[t - 1] + rng.standard_normal()
    B, Sigma = np.array([[0.0], [phi]]), np.eye(1)
    W0 = np.vstack([np.zeros((1, 1)), x.reshape(-1, 1)])
    unk = np.zeros_like(W0, bool)
    unk[0] = unk[1 + n_obs :] = True
    Qb, h = _precision_bands(B, Sigma, 1, 0, None, n_obs + 1, 1e6)
    r = np.random.default_rng(1)
    ends = []
    for _ in range(1000):
        W = W0.copy()
        _draw_unknowns(W[: n_obs + 1], unk[: n_obs + 1], Qb, h, r)
        _simulate_forward(W, B, Sigma, 1, 0, None, n_obs + 1, r)
        ends.append(W[-1, 0])
    exact = np.sqrt((phi ** (2 * n_miss) - 1) / (phi**2 - 1))
    assert np.isfinite(ends).all()
    assert np.std(ends) == pytest.approx(exact, rel=0.1)


def test_trailing_gap_near_unit_root_matches_the_posterior_predictive():
    # AR(1), phi = .99, last 300 of 500 rows missing. The suffix carries no
    # information about the parameters, so the reference is: parameters from
    # their (stationary-truncated) posterior on the observed head, then exact
    # forward simulation. Draws must be finite, with no warning.
    from causalts.imputation import _draw_var, _prior_covariance

    phi, T, n_miss = 0.99, 500, 300
    rng = np.random.default_rng(0)
    x = np.zeros(T)
    x[0] = rng.standard_normal() / np.sqrt(1 - phi**2)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    head = x[: T - n_miss]
    df = pd.DataFrame({"x": x})
    df.iloc[T - n_miss :, 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fr = mi_impute(df, m=200, seed=0, n_lags=1)
    ends = np.array([f["x"].iloc[-1] for f in fr])
    assert np.isfinite(ends).all()
    mu, sd = head.mean(), head.std()
    z = ((head - mu) / sd).reshape(-1, 1)
    r = np.random.default_rng(5)
    ref = []
    start = (np.zeros((2, 1)), np.eye(1))
    S0 = _prior_covariance(z, np.zeros_like(z, bool), 1, None, 1.0)
    for _ in range(2000):
        Bd, Sd, _, _ = _draw_var(z, 1, None, r, 1.0, prev=start, Sigma0=S0)
        v = z[-1, 0]
        for _ in range(n_miss):
            v = Bd[0, 0] + Bd[1, 0] * v + np.sqrt(Sd[0, 0]) * r.standard_normal()
        ref.append(v * sd + mu)
    ref = np.array(ref)
    assert abs(ends.mean() - ref.mean()) < 0.25 * ref.std()
    assert ends.std() == pytest.approx(ref.std(), rel=0.2)


def test_parameter_draws_are_stationary_and_rejections_are_exposed():
    from causalts.imputation import _draw_var, _spectral_radius

    # Random walk: much posterior mass at |phi| >= 1, every returned draw
    # must be stationary.
    rng = np.random.default_rng(0)
    rw = np.cumsum(rng.standard_normal((300, 2)), axis=0)
    z = (rw - rw.mean(0)) / rw.std(0)
    for _ in range(20):
        B, _S, _rej, kept = _draw_var(z, 2, None, rng, 1.0)
        assert _spectral_radius(B, 2, 0) < 1.0
    # Explosive data: no stationary draw is found, the previous one is kept,
    # it is counted per copy and a warning is raised.
    x = np.zeros(200)
    for t in range(1, 200):
        x[t] = 1.05 * x[t - 1] + rng.standard_normal()
    df = pd.DataFrame({"x": x}).mask(rng.random((200, 1)) < 0.2)
    with pytest.warns(UserWarning, match="nonstationary"):
        fr = mi_impute(df, m=2, seed=0, n_lags=1, n_sweeps=5)
    info = fr[0].attrs["mi_stationarity"]
    assert info["sweeps"] == 5 and info["kept_previous"] >= 1
    assert info["rejected_draws"] >= 50 * info["kept_previous"]
    assert np.isfinite(fr[0].to_numpy()).all()


def _odd_rows_ar1():
    x = np.full(80, np.nan)
    x[1::2] = np.random.default_rng(0).normal(size=40)
    return x


def test_intercept_prior_keeps_the_odd_rows_posterior_proper():
    # AR(1), n_lags=1, observed only on odd rows. With the pre-sample state
    # and the missing rows integrated out, the intercept's weight in every
    # observed row vanishes like 1 + phi; a flat intercept then left a
    # factor 1 / (1 + phi) in the marginal posterior of phi, nonintegrable
    # at phi = -1. Exact Gaussian marginal (sigma2 = 1): with the proper
    # intercept prior the log density levels off at the boundary, where a
    # flat one would rise by log(1000) between these two points.
    from scipy.linalg import cho_factor, cho_solve

    from causalts.imputation import _INTERCEPT_PRIOR_VAR

    x = _odd_rows_ar1()
    idx = np.flatnonzero(~np.isnan(x))
    z = (x[idx] - x[idx].mean()) / x[idx].std()
    t = np.arange(80)
    lagd = np.subtract.outer(t, t)

    def log_marginal(phi, V):
        a = phi ** (t + 1)  # weight of the pre-sample state, N(z[0], 1)
        b = np.cumsum(phi**t)  # weight of the intercept, N(0, V)
        L = np.where(lagd >= 0, phi ** lagd.clip(0), 0.0)
        cov = np.outer(a, a) + V * np.outer(b, b) + L @ L.T
        C = cov[np.ix_(idx, idx)]
        r = z - a[idx] * z[0]
        c = cho_factor(C)
        return -np.log(np.diag(c[0])).sum() - 0.5 * r @ cho_solve(c, r)

    V = _INTERCEPT_PRIOR_VAR
    near, nearer = log_marginal(-1 + 1e-4, V), log_marginal(-1 + 1e-7, V)
    assert abs(nearer - near) < 0.05
    # The same quantity with a very vague intercept (scaled to a flat prior)
    # does rise towards the boundary: the check can tell the two apart.
    Vb = 1e12
    rise = log_marginal(-1 + 1e-7, Vb) - log_marginal(-1 + 1e-4, Vb)
    assert rise > 1.0

    # The sampler: finite draws, and the phi draws do not pile up at -1.
    import causalts.imputation._bvar as imp

    phis = []
    orig = imp._draw_var

    def record(*args, **kwargs):
        out = orig(*args, **kwargs)
        phis.append(out[0][-1, 0])
        return out

    imp._draw_var = record
    try:
        fr = _quiet(mi_impute, pd.DataFrame({"x": x}), m=4, n_lags=1, n_sweeps=100)
    finally:
        imp._draw_var = orig
    assert all(np.isfinite(f.to_numpy()).all() for f in fr)
    assert np.mean(np.array(phis) < -0.99) < 0.01


def test_observations_only_in_the_presample_rows():
    # Every observed row lies in the first n_lags rows, so no residual row is
    # observed: the covariance prior centre falls back to the marginal
    # variance (it used to raise LinAlgError: Singular matrix).
    df = pd.DataFrame({"x": [0.0, 1.0] + [np.nan] * 28})
    fr = mi_impute(df, m=2)
    for f in fr:
        assert np.isfinite(f.to_numpy()).all()
        assert f["x"].iloc[:2].tolist() == [0.0, 1.0]


def test_constant_check_is_translation_invariant():
    y = 0.1 * np.random.default_rng(0).normal(size=100)
    y[5] = np.nan
    base = mi_impute(pd.DataFrame({"x": y}), m=2)[0]["x"].iloc[5]
    shifted = mi_impute(pd.DataFrame({"x": y + 1e12}), m=2)[0]["x"].iloc[5]
    assert np.isfinite(shifted)
    assert abs((shifted - 1e12) - base) < 1e-2
    with pytest.raises(ValueError, match="constant observed values"):
        mi_impute(pd.DataFrame({"x": [1e12] * 50 + [np.nan]}), m=2)


def test_covariance_draw_uses_proper_prior_degrees_of_freedom():
    # every coefficient has a proper prior, so integrating out B leaves
    # Sigma | X ~ IW(n + nu0, S): no degree of freedom is lost to the intercept
    from unittest.mock import patch

    from scipy import stats

    with patch.object(stats, "invwishart", wraps=stats.invwishart) as iw:
        mi_impute(
            pd.DataFrame({"x": [-1.0, 1.0] + [np.nan] * 28}),
            m=2,
            n_lags=0,
            n_sweeps=1,
        )
    # last draw: the 2 observed rows (n = 2) and nu0 = d + 2 = 3
    assert iw.call_args.kwargs["df"] == 2 + 3


def test_mi_impute_accepts_nullable_numeric_columns():
    rng = np.random.default_rng(13)
    vals = rng.standard_normal((120, 2))
    df = pd.DataFrame(vals, columns=["a", "b"]).astype("Float64")
    df.iloc[[5, 40, 77], 0] = pd.NA
    df["c"] = pd.array(rng.integers(0, 50, size=120), dtype="Int64")
    df.iloc[[10, 60], 2] = pd.NA
    copies = mi_impute(df, m=2, n_sweeps=2)
    assert len(copies) == 2
    assert all(not np.isnan(c.to_numpy(dtype=float)).any() for c in copies)


def test_batch_size_limit_reaches_each_copy(monkeypatch):
    rng = np.random.default_rng(17)
    X = rng.standard_normal((120, 4))
    w = MIPooledCIT(_parcorr(), m=2)
    w.set_mi_data(X, [X.copy() for _ in range(2)])
    seen = []
    orig = ParCorr.batch_test

    def spy(self, tests, max_batch_size=2048):
        seen.append(max_batch_size)
        return orig(self, tests, max_batch_size=max_batch_size)

    monkeypatch.setattr(ParCorr, "batch_test", spy)
    w.batch_test([(0, 1, [2]), (0, 2, [3]), (1, 3, [])], max_batch_size=1)
    assert seen and all(b == 1 for b in seen)


def test_an_unexpected_copy_failure_wins_over_an_untestable_one():
    from causalts.ci_tests.cit_test import CIUntestableError
    from causalts.ci_tests.mi_pooled import MICopyError

    X = np.random.default_rng(18).standard_normal((60, 3))
    w = MIPooledCIT(_parcorr(), m=2)
    w.set_mi_data(X, [X.copy() for _ in range(2)])
    answers = [CIUntestableError("insufficient_samples"), MemoryError("oom")]
    with pytest.raises(MICopyError, match="MemoryError"):
        w._collect(answers, 0, 1, [])


def test_an_invalid_copy_answer_wins_over_an_untestable_one():
    from causalts.ci_tests.cit_test import CIUntestableError
    from causalts.ci_tests.mi_pooled import MICopyError

    X = np.random.default_rng(19).standard_normal((60, 3))
    w = MIPooledCIT(_parcorr(), m=2)
    w.set_mi_data(X, [X.copy() for _ in range(2)])
    for answers in (
        [CIUntestableError("insufficient_samples"), (float("nan"), 0.0)],
        [(float("nan"), 0.0), CIUntestableError("insufficient_samples")],
    ):
        with pytest.raises(MICopyError):
            w._collect(answers, 0, 1, [])


def test_batch_status_hands_out_fresh_untestable_errors():
    from causalts.ci_tests.cit_test import CIUntestableError

    rng = np.random.default_rng(23)
    X = rng.standard_normal((20, 4))  # below the 30-row minimum: untestable
    obs = X.copy()
    obs[3, 2] = np.nan
    w = MIPooledCIT(_parcorr(), m=2)
    w.set_mi_data(obs, [X.copy() for _ in range(2)])
    q = [(0, 1, [2])]
    first = w.batch_test_status(q)[0]
    second = w.batch_test_status(q)[0]  # from the cache
    assert isinstance(first, CIUntestableError) and first is not second
    cached = [v for v in w.pvalue_cache.values() if isinstance(v, BaseException)]
    assert cached and all(c is not first and c is not second for c in cached)
    try:
        raise second
    except CIUntestableError:
        pass
    assert all(c.__traceback__ is None for c in cached)
