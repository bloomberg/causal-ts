# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""P-value pooling of nonlinear CI tests over imputed copies (impute="mi")."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.phase3_utils import run_cdnots
from causalts.cedar.discovery import run_cedar
from causalts.ci_tests.gcm import GCM
from causalts.ci_tests.gcmi_gpu import GCMIGPU
from causalts.ci_tests.mi_pooled import (
    P_POOLED_TESTS,
    POOLING_RULES,
    MIPooledCIT,
    pool_pvalues,
    resolve_mi_pool,
)
from causalts.ci_tests.parcorr_gpu import ParCorrGPU
from causalts.ci_tests.pyRcot_gpu import RCOTGPU
from causalts.ci_tests.raft import RAFTCI, RIFTCI
from causalts.ci_tests.wgcm import WGCM

P_RULES = ("licht_rubin", "d2")


def _rcot():
    return RCOTGPU(np.zeros((10, 3)), device="cpu")


def _gaps(seed, T=200, rate=0.3):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(T)
    x = np.tanh(2 * z) + 0.5 * rng.standard_normal(T)
    y = 0.5 * z**2 + 0.5 * rng.standard_normal(T) + 0.4 * np.sin(2 * x)
    X = np.column_stack([x, y, z])
    obs = X.copy()
    obs[rng.random(T) < rate, 2] = np.nan
    return X, obs


# ------------------------------------------------------------ pool_pvalues


@pytest.mark.parametrize("rule", P_RULES)
def test_pool_pvalues_identity_when_copies_agree(rule):
    for p in (0.0, 1e-9, 0.03, 0.5, 1.0):
        assert pool_pvalues([p] * 5, rule) == p


@pytest.mark.parametrize("rule", P_RULES)
def test_pool_pvalues_is_a_probability_and_monotone(rule):
    rng = np.random.default_rng(0)
    for _ in range(50):
        ps = rng.random(rng.integers(2, 12))
        out = pool_pvalues(ps, rule)
        assert isinstance(out, float) and 0.0 <= out <= 1.0
        # making every copy more significant cannot raise the pooled p-value
        assert pool_pvalues(ps / 10, rule) <= out + 1e-12


@pytest.mark.parametrize("rule", P_RULES)
@pytest.mark.parametrize(
    "ps",
    [
        [0.0] + [0.002] * 9,
        [0.0] * 5 + [0.004] * 5,
        [0.0, 0.001, 0.003, 0.002],
        [0.0] * 3 + [1e-40] * 3,
    ],
)
def test_pool_pvalues_exact_zeros_do_not_flip_a_rejection(rule, ps):
    """Exact-0 copies (finite permutation nulls) must not pool to a non-rejection
    when every copy rejects."""
    assert pool_pvalues(ps, rule) <= 0.01


@pytest.mark.parametrize("rule", P_RULES)
def test_pool_pvalues_all_zeros(rule):
    # Both rules penalise between-copy spread, so moving ONE copy closer to 0
    # can raise the pooled p (e.g. .002 -> .0005 among .01/.004/.003); only
    # scaling every copy is monotone. All-zero copies pool to 0 exactly.
    assert pool_pvalues([0.0] * 4, rule) == 0.0


def test_pool_pvalues_keeps_tiny_positive_pvalues():
    """No coarse floor: a 1e-15 clip shrank the spread and flipped this at .05."""
    assert pool_pvalues([1e-20] + [1e-4] * 9, "d2") > 0.05


@pytest.mark.parametrize("rule", P_RULES)
def test_pool_pvalues_is_order_invariant_below_1e_15(rule):
    assert pool_pvalues([1e-20, 2e-20], rule) == pool_pvalues([2e-20, 1e-20], rule)


@pytest.mark.parametrize("ps", [[0.5, 0.5], [0.5, 0.4]])
def test_pool_pvalues_rejects_unknown_rule_regardless_of_data(ps):
    with pytest.raises(ValueError, match="unknown p-value pooling rule"):
        pool_pvalues(ps, "bogus")


@pytest.mark.parametrize("rule", P_RULES)
@pytest.mark.parametrize(
    "ps", [[np.nan, 0.5], [np.nan, np.nan], [0.5, np.inf], [-0.1, 0.5], [0.5, 1.2]]
)
def test_pool_pvalues_rejects_invalid_pvalues(rule, ps):
    with pytest.raises(ValueError, match="finite and in"):
        pool_pvalues(ps, rule)


@pytest.mark.parametrize("rule", P_RULES)
def test_pool_pvalues_rejects_empty(rule):
    with pytest.raises(ValueError, match="at least 2"):
        pool_pvalues([], rule)


def test_pool_pvalues_known_values():
    ps = [0.01, 0.04, 0.2]
    # between-copy spread makes Licht-Rubin and D2 less significant than the
    # p-value of the mean z
    from scipy import stats

    zbar = stats.norm.isf(ps).mean()
    assert pool_pvalues(ps, "licht_rubin") > stats.norm.sf(zbar)
    assert pool_pvalues(ps, "d2") > stats.chi2.sf(stats.chi2.isf(ps, 1).mean(), 1)


def test_pool_pvalues_rejects_unknown_rule():
    for rule in ("rubin", "median_p", "cauchy"):
        with pytest.raises(ValueError, match="unknown"):
            pool_pvalues([0.1, 0.2], rule)
    with pytest.raises(ValueError, match="pooling must be"):
        resolve_mi_pool(_rcot(), "cauchy")


def test_licht_rubin_matches_hand_computation():
    from scipy import stats

    ps = np.array([0.01, 0.04, 0.2, 0.07])
    z = stats.norm.isf(ps)
    M = len(z)
    B = z.var(ddof=1)
    total = 1.0 + (1 + 1 / M) * B
    lam = (1 + 1 / M) * B / total
    df = (M - 1) / lam**2
    want = stats.t.sf(z.mean() / np.sqrt(total), df)
    assert pool_pvalues(ps, "licht_rubin") == pytest.approx(want, rel=1e-12)


def test_d2_matches_hand_computation():
    from scipy import stats

    ps = np.array([0.01, 0.04, 0.2, 0.07])
    d = stats.chi2.isf(ps, 1)
    M = len(d)
    r = (1 + 1 / M) * np.sqrt(d).var(ddof=1)
    D2 = (d.mean() - (M + 1) / (M - 1) * r) / (1 + r)
    nu = (M - 1) * (1 + 1 / r) ** 2
    assert pool_pvalues(ps, "d2") == pytest.approx(stats.f.sf(D2, 1, nu), rel=1e-12)
    # very spread copies: D2 <= 0 gives p = 1
    assert pool_pvalues([1e-12, 0.9, 0.95], "d2") == 1.0


# ---------------------------------------------------------- resolve_mi_pool


def test_auto_keeps_rubin_for_normal_statistics():
    pc = ParCorrGPU(np.zeros((4, 3)), device="cpu")
    assert resolve_mi_pool(pc) == "rubin"
    assert resolve_mi_pool(GCM(np.zeros((10, 3)))) == "rubin"
    # Rubin-capable tests stay on Rubin's rules
    for rule in P_RULES:
        with pytest.raises(ValueError, match="Rubin"):
            resolve_mi_pool(pc, rule)


@pytest.mark.parametrize(
    "make",
    [
        _rcot,
        lambda: RAFTCI(np.zeros((10, 3))),
        lambda: WGCM(np.zeros((10, 3))),
    ],
)
def test_nonlinear_tests_default_to_d2(make):
    test = make()
    assert type(test).__name__ in P_POOLED_TESTS
    for rule in P_RULES:
        assert resolve_mi_pool(test, rule) == rule
    assert resolve_mi_pool(test) == resolve_mi_pool(test, "auto") == "d2"
    with pytest.raises(ValueError, match="no Rubin pooling rule"):
        resolve_mi_pool(test, "rubin")
    with pytest.warns(UserWarning, match="experimental"):
        w = MIPooledCIT(test, m=2)
    assert w.pooling == "d2" and w.family == "p"


@pytest.mark.parametrize(
    "make",
    [
        lambda: GCMIGPU(np.zeros((10, 3)), device="cpu"),
        lambda: RIFTCI(np.zeros((10, 3))),  # not in the calibration study
    ],
)
def test_unsupported_tests_still_raise(make):
    test = make()
    for rule in POOLING_RULES:
        with pytest.raises(NotImplementedError, match="not supported"):
            resolve_mi_pool(test, rule)
    df = pd.DataFrame(_gaps(0, T=80)[1], columns=list("xyz"))
    with pytest.raises(NotImplementedError):
        run_cdnots(df, test, num_lags=1, include_C=False, impute="mi")
    with pytest.raises(NotImplementedError):
        run_cedar(df, test, max_lag=1, impute="mi")


def test_bad_pool_value_raises():
    with pytest.raises(ValueError, match="pooling must be"):
        resolve_mi_pool(_rcot(), "fisher")
    from causalts.cdnots.phase3_utils import _mi_settings

    with pytest.raises(ValueError, match="pooling"):
        _mi_settings({"pooling": "fisher"}, max_lag=1)
    with pytest.raises(ValueError, match="unknown"):
        _mi_settings({"pool": "licht_rubin"}, max_lag=1)


# ------------------------------------------------------------- the wrapper


@pytest.mark.parametrize("rule", P_RULES)
def test_identical_copies_reproduce_base_result(rule):
    X, _ = _gaps(1)
    w = MIPooledCIT(_rcot(), m=3, pooling=rule)
    w.set_mi_data(X, [X.copy() for _ in range(3)])
    base = RCOTGPU(X, device="cpu")
    assert w(0, 1, [2]) == base(0, 1, [2])
    assert w.batch_test([(0, 1, [2])]) == [base(0, 1, [2])]


@pytest.mark.parametrize("rule", P_RULES)
def test_pooled_output_format_and_determinism(rule):
    from causalts.imputation import mi_impute

    X, obs = _gaps(2)
    frames = mi_impute(pd.DataFrame(obs), m=4, seed=3, n_lags=1, n_sweeps=3)
    copies = [f.to_numpy() for f in frames]
    out = []
    for _ in range(2):
        w = MIPooledCIT(RAFTCI(np.zeros((10, 3))), m=4, seed=3, pooling=rule)
        w.set_mi_data(obs, copies)
        out.append(w(0, 1, [2]))
    assert out[0] == out[1]
    p, stat = out[0]
    assert isinstance(p, float) and 0.0 <= p <= 1.0 and np.isfinite(stat)
    per = [b(0, 1, [2]) for b in w.bases]
    assert stat == pytest.approx(np.mean([s for _, s in per]))
    assert p == pytest.approx(pool_pvalues([q for q, _ in per], rule))
    assert rule in w.param_hash


def test_exact_null_copy_is_pooled_untestable_copy_is_not():
    # (p=1, stat=0) is a valid exact-null answer and is pooled like any other.
    w = MIPooledCIT(_rcot(), m=3, pooling="licht_rubin")
    w.sample_size = 100
    out = w._pool([(0.01, 2.0), (0.02, 1.5), (1.0, 0.0)], [2])
    assert out == (pool_pvalues([0.01, 0.02, 1.0], "licht_rubin"), 3.5 / 3)
    assert w._pool([(1.0, 0.0)] * 3, [2]) == (1.0, 0.0)


def test_auto_pooling_warns_every_time_and_records_the_rule():
    from causalts.ci_tests.mi_pooled import ExperimentalMIPoolingWarning

    for _ in range(2):
        with pytest.warns(ExperimentalMIPoolingWarning, match="auto' chose 'd2'"):
            w = MIPooledCIT(_rcot(), m=2)
    assert w.pooling == "d2" and w.pooling_name == "d2"
    with pytest.warns(ExperimentalMIPoolingWarning, match="licht_rubin"):
        w = MIPooledCIT(_rcot(), m=2, pooling="licht_rubin")
    assert w.pooling_name == "licht_rubin"


def test_discovery_records_resolved_pooling():
    _, obs = _gaps(3, T=150, rate=0.2)
    df = pd.DataFrame(obs, columns=list("xyz"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_cdnots(
            df,
            _rcot(),
            num_lags=1,
            include_C=False,
            impute="mi",
            impute_kwargs={"m": 2, "n_sweeps": 2},
        )
    assert res.impute_info["mi"]["pooling"] == "d2"


@pytest.mark.parametrize("bad", [[0.1, np.nan], [0.1, np.inf], [0.1, 1.5], [0.2]])
def test_pool_pvalues_validates(bad):
    for rule in ("d2", "licht_rubin"):
        with pytest.raises(ValueError):
            pool_pvalues(bad, rule)


def test_cdnots_runs_with_a_nonlinear_test_and_is_deterministic():
    _, obs = _gaps(3, T=150, rate=0.2)
    df = pd.DataFrame(obs, columns=list("xyz"))
    kw = {"m": 3, "seed": 1, "n_sweeps": 3, "pooling": "licht_rubin"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = run_cdnots(
            df, _rcot(), num_lags=1, include_C=False, impute="mi", impute_kwargs=kw
        )
        b = run_cdnots(
            df, _rcot(), num_lags=1, include_C=False, impute="mi", impute_kwargs=kw
        )
    np.testing.assert_array_equal(a.cg_tig, b.cg_tig)


def test_complete_data_identity_with_a_nonlinear_test():
    X, _ = _gaps(4, T=150)
    df = pd.DataFrame(X, columns=list("xyz"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = run_cdnots(df, _rcot(), num_lags=1, include_C=False)
        b = run_cdnots(
            df,
            _rcot(),
            num_lags=1,
            include_C=False,
            impute="mi",
            impute_kwargs={"pooling": "licht_rubin"},
        )
    np.testing.assert_array_equal(a.cg_tig, b.cg_tig)
    # the default ("auto" = D2) gives the same identity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = run_cdnots(df, _rcot(), num_lags=1, include_C=False, impute="mi")
    np.testing.assert_array_equal(a.cg_tig, c.cg_tig)


def test_auto_pools_like_explicit_d2_in_discovery():
    _, obs = _gaps(6, T=150, rate=0.3)
    df = pd.DataFrame(obs, columns=list("xyz"))
    out = []
    for pooling in ("auto", "d2"):
        kw = {"m": 3, "seed": 2, "n_sweeps": 3, "pooling": pooling}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(
                run_cdnots(
                    df,
                    _rcot(),
                    num_lags=1,
                    include_C=False,
                    impute="mi",
                    impute_kwargs=kw,
                ).cg_tig
            )
    np.testing.assert_array_equal(out[0], out[1])


def _make(name, data):
    from causalts.ci_tests import create_ci_test

    kw = {"workers": 1} if name == "cmiknn" else {}
    return create_ci_test(name, data, device="cpu", **kw)


@pytest.mark.parametrize(
    "name", ["kci", "splitkci", "rcot", "cmiknn", "raft", "dfcit", "wgcm"]
)
def test_every_supported_test_reads_each_copy(name):
    # The wrapper assigns each copy with ``base.data = copy``; every test must
    # then answer on that copy, exactly as a fresh instance built on it does.
    X, obs = _gaps(5, T=120)
    rng = np.random.default_rng(0)
    gap = np.isnan(obs[:, 2])
    copies = []
    for _ in range(2):
        c = obs.copy()
        c[gap, 2] = rng.standard_normal(gap.sum())
        copies.append(c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = MIPooledCIT(_make(name, np.zeros((10, 3))), m=2, pooling="licht_rubin")
    w.set_mi_data(obs, copies)
    per = [_make(name, c)(0, 1, [2]) for c in copies]
    assert [b(0, 1, [2]) for b in w.bases] == per
    p, _ = w(0, 1, [2])
    assert p == pytest.approx(pool_pvalues([q for q, _ in per], "licht_rubin"))


@pytest.mark.parametrize("runner", ["run_pcmci", "run_pcmciplus"])
def test_pcmci_accepts_cmiknn_with_mi(runner):
    pytest.importorskip("tigramite")
    # CMIKNN is a CondIndTest, not a CIT_Base; the tigramite MI path must
    # still accept it, as CDNOTS and Cedar do
    import causalts.tigramite_discovery as td

    _, obs = _gaps(7, T=120, rate=0.2)
    df = pd.DataFrame(obs, columns=list("xyz"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = getattr(td, runner)(
            df,
            tau_max=1,
            ci_test=_make("cmiknn", np.zeros((10, 3))),
            impute="mi",
            impute_kwargs={"m": 2, "seed": 0, "n_sweeps": 3},
        )
    graph = out[0] if isinstance(out, tuple) else out["graph"]
    assert np.asarray(graph).shape[:2] == (3, 3)


def test_d2_is_stable_when_copies_nearly_agree():
    # scipy's F(1, nu) tail breaks down for huge nu; the pooled p-value must
    # tend to the common p-value, not jump to 1
    assert pool_pvalues([0.01, 0.010001], "d2") == pytest.approx(0.0100005, rel=1e-4)
    assert pool_pvalues([0.01, 0.01 + 1e-10], "d2") == pytest.approx(0.01, rel=1e-6)


def test_unstudied_subclass_of_a_supported_test_raises():
    from causalts.ci_tests.cmiknn_mixed_gpu import CMIknnMixedGPU

    test = CMIknnMixedGPU(np.zeros((30, 3)), device="cpu", discrete_cols=[])
    with pytest.raises(NotImplementedError, match="not supported"):
        resolve_mi_pool(test)


def test_pool_pvalues_exact_one_is_capped_like_exact_zero():
    """An exact-1 copy (shuffle null never below the statistic) must not act as
    a z ~ -8 outlier under licht_rubin."""
    ps = [0.001] * 9 + [1.0]
    capped = [0.001] * 9 + [0.999]
    assert pool_pvalues(ps, "licht_rubin") == pool_pvalues(capped, "licht_rubin")
    assert pool_pvalues([1.0] * 3, "licht_rubin") == 1.0


def test_experimental_warning_filters_yield_to_user_filters():
    import warnings

    from causalts.ci_tests.mi_pooled import ExperimentalMIPoolingWarning, _always_show
    from causalts.imputation import ExperimentalImputationWarning

    for cls in (ExperimentalMIPoolingWarning, ExperimentalImputationWarning):
        with warnings.catch_warnings(record=True) as rec:
            warnings.resetwarnings()  # drop pytest's filters
            _always_show(cls)  # what the library runs before warning
            for _ in range(2):
                warnings.warn("x", cls)
        assert len(rec) == 2  # shown every time by default
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("ignore")
            _always_show(cls)
            warnings.warn("x", cls)
        assert not rec  # a user's ignore filter wins


def test_pooling_warning_points_at_user_code():
    from causalts.ci_tests.mi_pooled import ExperimentalMIPoolingWarning

    _, obs = _gaps(3, T=150, rate=0.2)
    df = pd.DataFrame(obs, columns=list("xyz"))
    with pytest.warns(ExperimentalMIPoolingWarning) as rec:
        MIPooledCIT(_rcot(), m=2)
    assert all(r.filename == __file__ for r in rec)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        run_cdnots(
            df,
            _rcot(),
            num_lags=1,
            include_C=False,
            impute="mi",
            impute_kwargs={"m": 2, "n_sweeps": 2},
        )
    pool = [r for r in rec if issubclass(r.category, ExperimentalMIPoolingWarning)]
    assert pool and all(r.filename == __file__ for r in pool)
