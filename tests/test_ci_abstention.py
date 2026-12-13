# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Explicit untestable status (CIUntestableError) and engine abstention."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.phase3_utils import _mi_settings, run_cdnots
from causalts.cedar.discovery import run_cedar
from causalts.ci_tests.abstain import UNTESTED_P, AbstainingCIT
from causalts.ci_tests.cit_test import CIUntestableError, sample_adequate
from causalts.ci_tests.parcorr import ParCorr
from causalts.imputation import mi_impute


def _pc(**kw):
    return ParCorr(np.zeros((4, 2)), device="cpu", **kw)


def _chain(seed, T=200, rate=0.0):
    rng = np.random.default_rng(seed)
    X = np.zeros((T, 3))
    for t in range(1, T):
        e = rng.standard_normal(3)
        X[t, 0] = 0.5 * X[t - 1, 0] + e[0]
        X[t, 1] = 0.6 * X[t - 1, 0] + e[1]
        X[t, 2] = 0.5 * X[t - 1, 1] + e[2]
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    if rate:
        df = df.mask(rng.random(df.shape) < rate)
    return df


def test_sample_adequate_rule():
    assert sample_adequate(30, 30, 0)
    assert not sample_adequate(29, 30, 0)
    assert not sample_adequate(30, 30, 27)  # needs k + 4 = 31
    assert sample_adequate(31, 30, 27)


def test_untestable_error_reason_is_checked():
    with pytest.raises(ValueError):
        CIUntestableError("bogus")


def test_strict_parcorr_raises_legacy_returns_sentinel():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((60, 3))
    data[:45, 0] = np.nan  # 15 complete rows
    legacy = ParCorr(data, device="cpu")
    assert legacy(0, 1, [2]) == (1.0, 0.0)
    strict = ParCorr(data, device="cpu")
    strict.set_strict_untestable(True)
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        strict(0, 1, [2])
    strict.set_strict_untestable(False)
    assert strict(0, 1, [2]) == (1.0, 0.0)


def test_strict_parcorr_holds_clean_data_to_the_row_minimum():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((20, 3))  # clean, but below the 30-row minimum
    strict = ParCorr(data, device="cpu")
    strict.set_strict_untestable(True)
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        strict(0, 1, [2])
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        strict.batch_test([(0, 1, [2]), (1, 2, [])])
    w = AbstainingCIT(ParCorr(data, device="cpu"))
    assert w(0, 1, [2]) == (UNTESTED_P, 0.0)
    legacy = ParCorr(data, device="cpu")  # legacy mode still answers
    assert 0 <= legacy(0, 1, [2])[0] <= 1


def test_abstaining_wrapper_accepts_numpy_conditioning_sets():
    rng = np.random.default_rng(2)
    data = rng.standard_normal((80, 4))
    w = AbstainingCIT(ParCorr(data, device="cpu"))
    plain = ParCorr(data, device="cpu")
    assert w(0, 1, np.array([2, 3])) == plain(0, 1, [2, 3])
    w(1, 2, np.array([0]))
    assert w.last_outcome.requested == (0,)


def test_abstaining_wrapper_keeps_adjacency_and_records():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((60, 3))
    data[:45, 0] = np.nan
    w = AbstainingCIT(ParCorr(data, device="cpu"))
    assert w.inner.strict_untestable
    assert w(0, 1, [2]) == (UNTESTED_P, 0.0)
    w(0, 1, [2])
    assert w.untested == [(0, 1, (2,), "insufficient_samples")]
    assert w.untested_counts == {"insufficient_samples": 1}
    p, _ = w(1, 2, [])  # 60 complete rows: an ordinary answer
    assert 0 <= p <= 1 and len(w.untested) == 1
    # batch_test is offered only when the inner test has one.
    assert not hasattr(AbstainingCIT(object()), "batch_test")


def test_cdnots_with_gaps_records_untested_queries():
    df = _chain(1, T=120, rate=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cdnots(df, _pc(), num_lags=2, show_progress=False)
    info = res.impute_info
    assert info["impute"] is None
    assert info["untested_queries"] == len(res.untested_queries) > 0
    assert set(info["untested_by_reason"]) == {"insufficient_samples"}


def test_cdnots_complete_data_has_no_impute_info():
    res = run_cdnots(_chain(1), _pc(), num_lags=1, show_progress=False)
    assert res.impute_info is None and res.untested_queries == []


def test_cdnots_mi_records_resolved_settings():
    df = _chain(2, T=150, rate=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cdnots(
            df,
            _pc(),
            num_lags=1,
            show_progress=False,
            impute="mi",
            impute_kwargs={"m": 3, "n_sweeps": 5, "seed": 7, "ridge": 2.0},
        )
    mi = res.impute_info["mi"]
    assert mi == {
        "m": 3,
        "seed": 7,
        "n_lags": 1,
        "n_sweeps": 5,
        "ridge": 2.0,
        "pooling": "rubin_fisher_z",
    }
    st = res.impute_info["stationarity"]
    assert st["sweeps"] == 15 and st["rejected_draws"] >= 0
    assert "untested_queries" in res.impute_info


def test_strict_mode_is_restored_after_runs():
    test = _pc()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_cdnots(_chain(1, T=120, rate=0.5), test, num_lags=1, show_progress=False)
        assert not test.strict_untestable
        run_cedar(_chain(1, T=120, rate=0.5), ci_test=test, max_lag=1)
        assert not test.strict_untestable
    # The caller's object still gives legacy answers to other engines.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((60, 3))
    data[:45, 0] = np.nan
    test.data = data
    assert test(0, 1, [2]) == (1.0, 0.0)


def test_cdnots_pvalue_matrix_has_no_abstention_zeros():
    df = _chain(1, T=120, rate=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cdnots(df, _pc(), num_lags=2, show_progress=False, return_pvals=True)
    pvals = res.pvals
    assert res.untested_queries
    assert not any(float(r[3]) == 0.0 for r in pvals)
    pm = res.pvalue_matrix
    assert not (pm[np.isfinite(pm)] == 0.0).any()


def test_parcorr_clone_batching_restored_on_complete_copies():
    from causalts.ci_tests.mi_pooled import MIPooledCIT

    df = _chain(2, T=150, rate=0.2)
    base = ParCorr(df.to_numpy(), device="cpu")
    assert not base.enable_batching
    frames = mi_impute(df, m=2, n_lags=1, n_sweeps=2)
    w = MIPooledCIT(base, m=2)
    w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    assert all(b.enable_batching for b in w.bases)


def test_cdnots_mi_on_complete_data_with_integer_column_matches_none():
    df = _chain(3, T=150)
    df["k"] = np.random.default_rng(0).integers(0, 3, len(df))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = run_cdnots(df, _pc(), num_lags=1, show_progress=False, impute="mi")
        b = run_cdnots(df, _pc(), num_lags=1, show_progress=False)
    np.testing.assert_array_equal(a.cg_tig, b.cg_tig)


def test_cedar_skips_untestable_decisions():
    df = _chain(3, T=150, rate=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # min_samples=60: Cedar itself skips below 10 rows; the test's
        # adequacy rule decides between.
        res = run_cedar(df, ci_test=_pc(min_samples=100), max_lag=2)
    info = res.impute_info
    assert info["untested_queries"] == len(res.untested_queries)
    assert info["untested_queries"] > 0


def test_pcmci_pairwise_complete_abstains_on_few_rows():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    df = _chain(4, T=100, rate=0.6)
    g, info = run_pcmciplus(
        df, tau_max=2, ci_test=_pc(), pc_alpha=0.05, impute="pairwise_complete"
    )
    ii = info["impute_info"]
    assert ii["impute"] == "pairwise_complete"
    assert ii["untested_queries"] == len(info["untested_queries"]) > 0
    # Links whose final query was untested are kept but carry no p-value.
    pm = info["p_matrix"]
    for i, j, tau in info["untested_links"]:
        assert np.isnan(pm[i, j, tau])
    assert not (pm[np.isfinite(pm)] == 0.0).any()


def test_pcmci_mi_records_resolved_settings():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    df = _chain(5, T=150, rate=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, info = run_pcmciplus(
            df,
            tau_max=1,
            ci_test=_pc(),
            impute="mi",
            impute_kwargs={"m": 2, "n_sweeps": 3},
        )
    mi = info["impute_info"]["mi"]
    assert mi["pooling"] == "rubin_fisher_z" and mi["n_lags"] == 1
    assert info["impute_info"]["stationarity"]["sweeps"] == 6


# ---------------------------------------------------------------- settings


def test_mi_settings_exact_lag_and_validation():
    assert _mi_settings({}, 0)["n_lags"] == 0
    assert _mi_settings({}, 3)["n_lags"] == 3
    kw = _mi_settings({"ridge": 3}, 2)
    assert kw["ridge"] == 3.0 and "allow_short_imputation_lag" not in kw
    with pytest.raises(ValueError, match="below the maximum tested lag"):
        _mi_settings({"n_lags": 1}, 3)
    with pytest.warns(UserWarning, match="below the maximum tested lag"):
        kw = _mi_settings({"n_lags": 1, "allow_short_imputation_lag": True}, 3)
    assert kw["n_lags"] == 1
    for bad in (
        {"ridge": np.inf},
        {"ridge": 0},
        {"ridge": True},
        {"seed": 1.5},
        {"seed": True},
        {"m": 2.0},
        {"n_sweeps": 0},
    ):
        with pytest.raises(ValueError):
            _mi_settings(bad, 1)
    with pytest.raises(ValueError, match="n_sweeps"):
        _mi_settings({"max_iter": 5}, 1)
    with pytest.raises(ValueError, match="BVAR model only"):
        _mi_settings({"model": "spline"}, 1)


def test_mi_impute_validation():
    df = _chain(6, rate=0.2)
    for bad in ({"seed": 1.9}, {"seed": True}, {"ridge": np.inf}, {"m": 2.0}):
        with pytest.raises(ValueError):
            mi_impute(df, **bad)
    with pytest.raises(TypeError):
        mi_impute(df.to_numpy())
    d2 = df.copy()
    d2.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        mi_impute(d2)
    with pytest.raises(ValueError, match="infinite"):
        mi_impute(_chain(6).replace(_chain(6).iloc[0, 0], np.inf))


def test_mi_impute_small_scale_exog_is_used():
    # A nonconstant exog in tiny units must not be dropped as constant.
    df = _chain(7, T=150, rate=0.3)
    T = len(df)
    trend = np.arange(T) / T
    a = mi_impute(df, m=2, n_lags=1, n_sweeps=3, exog=trend)
    b = mi_impute(df, m=2, n_lags=1, n_sweeps=3, exog=1e-15 * trend)
    c = mi_impute(df, m=2, n_lags=1, n_sweeps=3)
    np.testing.assert_allclose(a[0].to_numpy(), b[0].to_numpy())
    assert not np.allclose(a[0].to_numpy(), c[0].to_numpy())


def test_mi_impute_var0():
    out = mi_impute(_chain(8, rate=0.3), m=2, n_lags=0, n_sweeps=3)
    assert not out[0].isna().any().any()


# ---------------------------------------------------------------- CLI


def test_cli_global_seed_seeds_mi_and_records_impute_info(tmp_path):
    from click.testing import CliRunner

    from causalts.cli import main

    df = _chain(9, T=150, rate=0.2)
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    import json

    summaries = []
    for seed, extra in ((7, []), (7, ["--impute-kwargs", '{"seed": 3, "m": 2}'])):
        out = tmp_path / f"o{len(summaries)}"
        args = ["-s", str(seed), "-o", str(out), "discover", str(path)]
        args += ["--algorithm", "cdnots", "--ci-test", "parcorr-gpu", "--max-lag", "1"]
        args += ["--impute", "mi"]
        args += extra or ["--impute-kwargs", '{"m": 2, "n_sweeps": 3}']
        r = CliRunner().invoke(main, args, catch_exceptions=False)
        assert r.exit_code == 0, r.output
        (found,) = list(out.rglob("summary.json"))
        summaries.append(json.loads(found.read_text()))
    assert summaries[0]["impute_info"]["mi"]["seed"] == 7
    assert summaries[1]["impute_info"]["mi"]["seed"] == 3
    assert summaries[0]["impute_info"]["mi"]["pooling"] == "rubin_fisher_z"


def test_pcmci_masks_only_links_whose_last_query_abstained():
    from causalts.tigramite_discovery import CITestAdapter, _mask_untested_links

    cit = CITestAdapter(_pc())
    a, b = [(0, -1)], [(1, 0)]
    cit._abstained(a, b, [(2, -1)], "insufficient_samples")  # an early PC query
    cit._tested(a, b)  # the final (MCI) query was tested
    cit._abstained([(2, -1)], b, [], "insufficient_samples")
    pm = np.zeros((3, 3, 2))
    res = {"p_matrix": pm, "val_matrix": np.ones((3, 3, 2))}
    assert _mask_untested_links(res, cit) == [(2, 1, 1)]
    assert pm[0, 1, 1] == 0.0 and np.isnan(pm[2, 1, 1])


def test_pcmci_fdr_with_abstention_raises_and_caller_test_untouched():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    df = _chain(4, T=100, rate=0.5)
    test = _pc()
    with pytest.raises(ValueError, match="fdr_method"):
        run_pcmciplus(
            df, tau_max=1, ci_test=test, impute="pairwise_complete", fdr_method="fdr_bh"
        )
    run_pcmciplus(df, tau_max=1, ci_test=test, impute="pairwise_complete")
    assert not test.strict_untestable


def test_cedar_untested_queries_are_readable():
    df = _chain(3, T=150, rate=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cedar(df, ci_test=_pc(min_samples=100), max_lag=2)
    assert res.untested_queries
    for cause, effect, lag, stage, reason in res.untested_queries:
        assert cause in res.var_names and effect in res.var_names
        assert stage in ("cond1", "cond2", "mci") and lag >= 0
        assert reason == "insufficient_samples"


def test_pcmciplus_masks_only_links_without_a_tested_answer():
    from causalts.tigramite_discovery import CITestAdapter, _mask_untested_links

    cit = CITestAdapter(_pc())
    a, b, c = [(0, -1)], [(1, 0)], [(2, -1)]
    cit._tested(a, b, 0.3)
    cit._abstained(a, b, [(2, -1)], "insufficient_samples")  # last, but max p is .3
    cit._abstained(c, b, [], "insufficient_samples")  # never tested
    pm = np.zeros((3, 3, 2))
    pm[0, 1, 1] = 0.3
    res = {"p_matrix": pm, "val_matrix": np.ones((3, 3, 2))}
    assert _mask_untested_links(res, cit, "pcmciplus") == [(2, 1, 1)]
    assert pm[0, 1, 1] == 0.3 and np.isnan(pm[2, 1, 1])


def test_mi_batch_failure_is_wrapped_with_context():
    from causalts.ci_tests.mi_pooled import MICopyError, MIPooledCIT

    df = _chain(2, T=150, rate=0.2)
    frames = mi_impute(df, m=2, n_lags=1, n_sweeps=2)
    w = MIPooledCIT(_pc(), m=2)
    w.set_mi_data(df.to_numpy(), [f.to_numpy() for f in frames])
    b0 = w._bases[0]

    def boom(*a, **k):
        raise ValueError("batch broke")

    b0.batch_test = boom
    real = w._run_base

    def run(base, x, y, z):
        if base is b0:
            raise ValueError("query broke")
        return real(base, x, y, z)

    w._run_base = run
    with pytest.raises(MICopyError, match="copy 0 of 2"):
        w.batch_test([(0, 1, [2])])


@pytest.mark.torch
def test_rcot_strict_maps_only_linalg_errors(monkeypatch):
    import torch

    import causalts.ci_tests.rcot as R

    rng = np.random.default_rng(0)
    t = R.RCoT(rng.standard_normal((80, 3)), device="cpu")
    t.set_strict_untestable(True)

    def linalg(**kw):
        raise torch.linalg.LinAlgError("not positive definite")

    monkeypatch.setattr(R, "rcot", linalg)
    with pytest.raises(CIUntestableError, match="numerical_failure"):
        t(0, 1, [2])

    def oom(**kw):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(R, "rcot", oom)
    with pytest.raises(RuntimeError, match="out of memory"):
        t(0, 2, [1])


def test_pcmci_lag0_masked_only_if_both_directions_abstained():
    from causalts.tigramite_discovery import CITestAdapter, _mask_untested_links

    cit = CITestAdapter(_pc())
    i0, j0, k0 = [(0, 0)], [(1, 0)], [(2, 0)]
    cit._abstained(i0, j0, [], "insufficient_samples")
    cit._tested(j0, i0, 0.4)  # the reverse direction was tested
    cit._abstained(i0, k0, [], "insufficient_samples")
    cit._abstained(k0, i0, [], "insufficient_samples")
    pm = np.full((3, 3, 1), 0.4)
    res = {"p_matrix": pm, "val_matrix": np.ones((3, 3, 1))}
    assert _mask_untested_links(res, cit, "pcmci") == [(0, 2, 0), (2, 0, 0)]
    assert pm[0, 1, 0] == 0.4 and pm[1, 0, 0] == 0.4


class _OwnStrictSetter:
    """An inner test that is not a CIT_Base but has its own strict-mode setter."""

    strict_untestable = False

    def set_strict_untestable(self, strict):
        self.strict_untestable = bool(strict)


def test_strict_mode_reaches_a_non_cit_base_inner_test():
    from causalts.ci_tests.stratified_cit import StratifiedCIT

    rng = np.random.default_rng(3)
    data = rng.standard_normal((60, 3))
    data[:, 0] = rng.integers(0, 2, size=60)
    inner = _OwnStrictSetter()
    wrapped = StratifiedCIT(data=data, discrete_cols=[0], inner_cit=inner)
    wrapped.set_strict_untestable(True)
    assert inner.strict_untestable
    wrapped.set_strict_untestable(False)
    assert not inner.strict_untestable


def test_discovery_wrappers_pickle_under_their_public_names():
    import pickle

    from causalts.cdnots.phase3_utils import cdnots_discovery, run_cdnots_plus

    for fn in (run_cdnots_plus, cdnots_discovery):
        assert pickle.loads(pickle.dumps(fn)) is fn
        assert fn.__qualname__ == fn.__name__


def test_untestable_error_pickles_and_cached_ones_are_raised_fresh():
    import copy
    import pickle

    from causalts.ci_tests.cit_test import fresh_untestable

    err = CIUntestableError("insufficient_samples", "12 rows", 12)
    for back in (pickle.loads(pickle.dumps(err)), copy.deepcopy(err)):
        assert (back.reason, back.detail, back.n_rows) == (
            "insufficient_samples",
            "12 rows",
            12,
        )
        assert str(back) == str(err)
    new = fresh_untestable(err)
    assert new is not err and new.reason == err.reason and new.__traceback__ is None
    other = ValueError("x")
    assert fresh_untestable(other) is other


def test_strict_gcm_abstains_when_a_nuisance_fit_fails(monkeypatch):
    import causalts.ci_tests._residual_score as rs
    from causalts.ci_tests.gcm import GCM

    class _Broken:
        def fit(self, Z, y):
            raise np.linalg.LinAlgError("singular")

    rng = np.random.default_rng(4)
    data = rng.standard_normal((200, 3))
    monkeypatch.setattr(rs, "make_regressor", lambda name: _Broken())
    legacy = GCM(data)
    assert 0 <= legacy(0, 1, [2])[0] <= 1  # legacy: mean fallback, an answer
    strict = GCM(data)
    strict.set_strict_untestable(True)
    with pytest.raises(CIUntestableError, match="numerical_failure"):
        strict(0, 1, [2])


def test_strict_cross_fitter_abstains_when_the_embargo_eats_a_fold():
    from causalts.ci_tests._residual_score import BlockCrossFitter

    rng = np.random.default_rng(5)
    y = rng.standard_normal(60)
    Z = rng.standard_normal((60, 2))
    fitter = BlockCrossFitter(n_splits=3, gap=40)  # no fold keeps 3 training rows
    legacy = fitter.residuals(y, Z)  # legacy: mean fallback
    assert np.isfinite(legacy).all()
    with pytest.raises(CIUntestableError, match="insufficient_samples") as info:
        fitter.residuals(y, Z, strict=True)
    assert info.value.n_rows == 60  # the query's rows, not the fold's


def test_strict_mode_checks_rows_of_clean_data_in_every_test():
    from causalts.ci_tests.kci import KCI
    from causalts.ci_tests.stratified_cit import StratifiedCIT

    rng = np.random.default_rng(6)
    small = rng.standard_normal((20, 3))  # clean, below the 30-row minimum
    kci = KCI(small, device="cpu")
    kci.set_strict_untestable(True)
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        kci(0, 1, [2])
    # NaN-free strata below min_samples fall back to the full data, which here
    # is too short as well, so the query abstains instead of answering
    data = rng.standard_normal((80, 3))
    data[:, 2] = np.repeat([0, 1], 40)
    data[0, 0] = np.nan
    inner = KCI(data, device="cpu", min_samples=90)
    w = AbstainingCIT(StratifiedCIT(data=data, discrete_cols=[2], inner_cit=inner))
    assert w(0, 1, [2]) == (UNTESTED_P, 0.0)
    assert w.last_outcome.status == "untestable"


def test_strict_cpu_tests_check_rows_of_clean_data():
    from causalts.ci_tests.cmiknn import CMIknn
    from causalts.ci_tests.parcorr import ParCorr

    data = np.random.default_rng(7).standard_normal((20, 3))
    for cls in (ParCorr, CMIknn):
        t = cls(None, device="cpu")
        t.data = data
        t.set_strict_untestable(True)
        with pytest.raises(CIUntestableError, match="insufficient_samples"):
            t(0, 1, [2])


def test_strict_raft_checks_rows_when_nan_is_in_untested_columns():
    from causalts.ci_tests.raft import RAFTCI

    rng = np.random.default_rng(8)
    data = rng.standard_normal((20, 4))
    data[3, 3] = np.nan  # gap in a column the query does not use
    t = RAFTCI(data)
    t.set_strict_untestable(True)
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        t(0, 1, [2])
    t.data = rng.standard_normal((20, 3))  # a clean array assigned later
    assert not t._has_nan
    with pytest.raises(CIUntestableError, match="insufficient_samples"):
        t(0, 1, [2])


def test_reducing_memo_keeps_no_traceback():
    from causalts.ci_tests.abstain import ReducingCIT

    rng = np.random.default_rng(9)
    data = rng.standard_normal((40, 4))
    data[:30, 2] = np.nan
    data[:30, 3] = np.nan

    def plan(X, Y, Z, data, protect=None):
        yield [Z[0]], None  # still too few rows: untestable

    inner = ParCorr(data, device="cpu")
    inner.set_strict_untestable(True)
    r = ReducingCIT(inner, plan)
    with pytest.raises(CIUntestableError):
        r(0, 1, [2, 3])
    stored = [v for v in r._memo.values() if isinstance(v, BaseException)]
    assert stored and all(e.__traceback__ is None for e in stored)


def test_reducing_batch_accepts_numpy_conditioning_sets():
    from causalts.ci_tests.abstain import ReducingCIT

    rng = np.random.default_rng(10)
    data = rng.standard_normal((80, 4))

    def plan(X, Y, Z, data, protect=None):
        return iter(())

    inner = ParCorr(data, device="cpu")
    r = ReducingCIT(inner, plan)
    out = r._batch_status_tested([(0, 1, np.array([2, 3])), (1, 2, np.array([0]))])
    assert [t for _r, t, _i in out] == [(2, 3), (0,)]


def test_stratified_falls_back_when_a_clean_stratum_fails_the_inner_row_rule():
    from causalts.ci_tests.kci import KCI
    from causalts.ci_tests.stratified_cit import StratifiedCIT

    rng = np.random.default_rng(11)
    data = rng.standard_normal((120, 3))
    data[:, 2] = np.repeat([0, 1], 60)  # two clean 60-row strata
    inner = KCI(data, device="cpu", min_samples=80)
    s = StratifiedCIT(data=data, discrete_cols=[2], inner_cit=inner)
    s.set_strict_untestable(True)
    p, _ = s(0, 1, [2])  # strata fail the inner rule; the full 120 rows pass
    assert 0 <= p <= 1


def test_strict_clean_check_keeps_infinite_values_a_hard_error():
    from causalts.ci_tests.gcm import GCM

    data = np.random.default_rng(12).standard_normal((20, 3))
    data[4, 1] = np.inf
    t = GCM(data)
    t.set_strict_untestable(True)
    with pytest.raises(ValueError, match="infinite"):
        t(0, 1, [2])
