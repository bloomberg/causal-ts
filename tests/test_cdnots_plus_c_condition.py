# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CDNOTS+ ``c_condition``: conditioning tests between observed variables on C."""

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.context_condition import ContextConditionedTest, trend_gate
from causalts.cdnots.phase3_utils import finish_cdnots_plus, run_cdnots_plus
from causalts.ci_tests.parcorr import ParCorr
from causalts.synthetic_data.synthetic_datasets import generate_scp

D = 5


def _stationary(seed=0):
    return generate_scp(D, 400, seed, max_lag=1, n_links=6)["df"]


def _shifted(seed=0):
    b = generate_scp(
        D,
        300,
        seed,
        max_lag=1,
        n_links=6,
        interventions=[
            {"type": "shift", "targets": [1, 3], "strength": 2.0},
            {"type": "shift", "targets": [1, 3], "strength": 4.0},
        ],
    )
    names = list(b["df"].columns)
    return pd.concat(
        [b["df"]] + [e["df"][names] for e in b["interventional"]], ignore_index=True
    )


class _Recorder:
    def __init__(self):
        self.calls = []
        self.batches = []

    def __call__(self, x, y, S=None):
        self.calls.append((x, y, list(S or [])))
        return 0.5, 0.0


class _BatchRecorder(_Recorder):
    def batch_test(self, tests):
        self.batches.append(list(tests))
        return [(0.5, 0.0)] * len(tests)


class _Spy(ParCorr):
    """ParCorr that records every (x, y, S) it is asked to test."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log = []

    def __call__(self, x, y, condition_set=None, *a, **k):
        self.log.append((x, y, list(condition_set or [])))
        return super().__call__(x, y, condition_set, *a, **k)

    def batch_test(self, tests, *a, **k):
        for x, y, S, *_ in tests:
            self.log.append((x, y, list(S or [])))
        return super().batch_test(tests, *a, **k)


# --------------------------------------------------------------- the proxy


def test_extend_adds_lag0_c_to_observed_tests_only():
    # 5 observed + 1 C column per lag block: C is column 5, 11, 17, ...
    t = ContextConditionedTest(_Recorder(), n_inst=6, num_c_cols=1)
    assert t.extend(0, 1, [2]) == [2, 5]
    assert t.extend(0, 7, None) == [5]  # lagged observed node
    assert t.extend(5, 1, [2]) == [2]  # C vs X: unchanged
    assert t.extend(0, 11, [2]) == [2]  # lagged C vs X: unchanged
    # a lagged C copy is not the lag-0 column (differs for step / block C)
    assert t.extend(0, 1, [11]) == [11, 5]
    assert t.extend(0, 1, [5]) == [5]  # no duplicate
    t.active = False
    assert t.extend(0, 1, [2]) == [2]


def test_extend_handles_several_c_columns_separately():
    # 5 observed + 2 C columns: C0 = 5, C1 = 6 at lag 0; 12, 13 at lag 1
    t = ContextConditionedTest(_Recorder(), n_inst=7, num_c_cols=2)
    assert t.extend(0, 1, []) == [5, 6]
    assert t.extend(0, 1, [12]) == [12, 5, 6]  # lagged C0 does not count
    assert t.extend(0, 1, [6]) == [6, 5]
    assert t.extend(6, 1, []) == []


def _two_block_recorder(c_lag0, c_lag1):
    base = _Recorder()
    data = np.random.default_rng(0).standard_normal((200, 12))
    data[:, 5], data[:, 11] = c_lag0, c_lag1
    base.data = data
    return base


def test_lagged_ramp_copy_counts_as_c_but_lagged_step_copy_does_not():
    t_idx = np.arange(200, dtype=float)
    ramp = ContextConditionedTest(
        _two_block_recorder(t_idx, t_idx - 1), n_inst=6, num_c_cols=1
    )
    assert ramp.extend(0, 1, [11]) == [11]  # same context: adding C is singular
    step = (t_idx >= 100).astype(float)
    stepped = ContextConditionedTest(
        _two_block_recorder(step, np.r_[0.0, step[:-1]]), n_inst=6, num_c_cols=1
    )
    assert stepped.extend(0, 1, [11]) == [11, 5]  # differs at the step


def test_c_component_spanned_by_another_held_component_is_not_added():
    # C1[t] = C0[t-1]: holding lagged C0 already holds C1, so only C0 is added
    base = _Recorder()
    rng = np.random.default_rng(1)
    data = rng.standard_normal((300, 14))
    c0 = np.cumsum(rng.standard_normal(301))
    data[:, 5], data[:, 12] = c0[1:], c0[:-1]  # C0 at lag 0 and lag 1
    data[:, 6] = c0[:-1]  # C1 at lag 0 equals C0 at lag 1
    base.data = data
    t = ContextConditionedTest(base, n_inst=7, num_c_cols=2)
    assert t.extend(0, 1, [12]) == [12, 5]
    assert t.extend(0, 1, []) == [5, 6]  # nothing held: both added


def test_spanned_c_is_still_added_when_it_is_missing_on_more_rows():
    # lag-0 ramp missing where its lagged copy is present: skipping lag-0 C
    # would let the test use rows whose context is missing
    t_idx = np.arange(200, dtype=float)
    c0, c1 = t_idx.copy(), t_idx - 1
    c0[::7] = np.nan
    t = ContextConditionedTest(_two_block_recorder(c0, c1), n_inst=6, num_c_cols=1)
    assert t.extend(0, 1, [11]) == [11, 5]
    c1[::7] = np.nan  # same rows missing in both: redundant again
    t = ContextConditionedTest(_two_block_recorder(c0, c1), n_inst=6, num_c_cols=1)
    assert t.extend(0, 1, [11]) == [11]


def test_call_and_batch_go_through_extend():
    base = _BatchRecorder()
    t = ContextConditionedTest(base, n_inst=6, num_c_cols=1)
    t(0, 1, [2])
    assert base.calls == [(0, 1, [2, 5])]
    t.batch_test([(0, 1, [2]), (5, 1, [])])
    assert base.batches == [[(0, 1, [2, 5]), (5, 1, [])]]


def test_rewrite_records_shows_the_tested_set():
    t = ContextConditionedTest(_Recorder(), n_inst=6, num_c_cols=1, active=False)
    recs = [(0, 1, [2], 0.3), (5, 1, (), 0.01), (0, 7, (2,), 0.2)]
    assert t.rewrite_records(recs, active=True) == [
        (0, 1, [2, 5], 0.3),
        (5, 1, (), 0.01),
        (0, 7, (2, 5), 0.2),
    ]
    assert t.rewrite_records(recs, active=False) == recs


def test_batch_test_exists_exactly_when_wrapped_test_has_it():
    assert not hasattr(ContextConditionedTest(_Recorder(), 6, 1), "batch_test")
    assert hasattr(ContextConditionedTest(_BatchRecorder(), 6, 1), "batch_test")


def test_attributes_pass_through_to_wrapped_test():
    base = _Recorder()
    t = ContextConditionedTest(base, 6, 1)
    t.data = np.zeros((3, 6))
    assert base.data.shape == (3, 6) and t.data is base.data
    t.active = False
    assert not hasattr(base, "active")


# ---------------------------------------------------------- run_cdnots_plus


def test_default_is_selected_and_unchanged():
    df = _stationary()
    a = run_cdnots_plus(df, ParCorr(df.values, device="cpu"), num_lags=1)
    b = run_cdnots_plus(
        df, ParCorr(df.values, device="cpu"), num_lags=1, c_condition="selected"
    )
    assert np.array_equal(a.to_marks(), b.to_marks())
    assert np.array_equal(a.cg_tig, b.cg_tig)
    assert a.c_condition_active is False


@pytest.mark.parametrize("data", [_stationary, _shifted])
def test_always_conditions_every_observed_test_on_c(data):
    df = data()
    n_inst = D + 1
    spy = _Spy(df.values, device="cpu")
    res = run_cdnots_plus(df, spy, num_lags=1, c_condition="always")
    assert res.c_condition_active is True
    is_c = [False] * D + [True]
    observed = [c for c in spy.log if not (is_c[c[0] % n_inst] or is_c[c[1] % n_inst])]
    involving_c = [c for c in spy.log if c not in observed]
    assert observed and involving_c
    for x, y, S in observed:
        held = {s % n_inst for s in S}
        assert D in held, (x, y, S)
    for x, y, S in involving_c:
        assert D not in S, (x, y, S)  # lag-0 C never added to a C test


@pytest.mark.parametrize("mode", ["always", "auto"])
def test_returned_records_include_c_when_tested(mode):
    df = _shifted()
    res = run_cdnots_plus(
        df,
        ParCorr(df.values, device="cpu"),
        num_lags=1,
        c_condition=mode,
        return_pvals=True,
    )
    assert res.c_condition_active
    n_inst = D + 1
    phase2 = [
        r
        for r in res.pvals
        if r[0] % n_inst < D and r[1] % n_inst < D and D in list(r[2])
    ]
    assert phase2  # records of tests between observed variables carry C
    for x, y, S, _ in res.pvals:
        if x % n_inst == D or y % n_inst == D:
            assert D not in list(S)


def test_lagged_step_context_still_gets_lag0_c():
    # a step C at lag 1 differs from C at lag 0, so lag-0 C is still added
    step = np.r_[np.zeros(450), np.ones(450)]
    df = _shifted()
    spy = _Spy(df.values, device="cpu")
    run_cdnots_plus(df, spy, num_lags=1, c_array=step, c_condition="always")
    n_inst = D + 1
    for x, y, S in spy.log:
        if x % n_inst != D and y % n_inst != D:
            assert D in S, (x, y, S)


def test_refinement_row_check_counts_the_added_c(monkeypatch):
    # The complete-row guard refinement uses must see the C columns the proxy
    # adds, or a NaN context could let an under-sampled test delete a link.
    from causalts.cdnots import lag_refine

    captured = []
    real = lag_refine.refine_lagged

    def capture(*a, **k):
        captured.append(k["enough_rows"])
        return real(*a, **k)

    monkeypatch.setattr(lag_refine, "refine_lagged", capture)
    df = _shifted()
    run_cdnots_plus(
        df,
        ParCorr(df.values, device="cpu"),
        num_lags=1,
        c_condition="always",
        addback_alpha=1e-4,
        veto_alpha=1e-3,
    )
    assert captured
    seen = []
    real_extend = ContextConditionedTest.extend

    def spy_extend(self, x, y, S, active=None):
        out = real_extend(self, x, y, S, active)
        seen.append(out)
        return out

    monkeypatch.setattr(ContextConditionedTest, "extend", spy_extend)
    captured[0]([0, 1])
    assert seen == [[D]]


@pytest.mark.parametrize("mode", ["always", "auto"])
def test_fisherz_refinement_on_trending_data_does_not_go_singular(mode):
    # Refinement holds a lagged ramp C here; adding lag-0 C on top made the
    # correlation matrix singular for Fisher-Z (which inverts it). This
    # configuration raised before lagged ramp copies counted as C, and the
    # default mode passes on it.
    from causalts.ci_tests.causallearn_tests import CausalLearnFisherZ

    b = generate_scp(5, 400, 1, max_lag=2, n_links=7)
    df = b["df"] + np.linspace(0, 3, 400)[:, None] * np.linspace(1, 2, 5)
    res = run_cdnots_plus(
        df,
        CausalLearnFisherZ(df.values),
        num_lags=2,
        c_condition=mode,
        addback_alpha=1e-4,
        veto_alpha=1e-3,
    )
    assert res.c_condition_active


def test_fisherz_refinement_with_lag_shifted_contexts_does_not_go_singular():
    # Two contexts with C1[t] = C0[t-1]; refinement holds lagged C0, so lag-0
    # C1 adds nothing and made Fisher-Z singular. The default mode passes here.
    from causalts.ci_tests.causallearn_tests import CausalLearnFisherZ

    b = generate_scp(5, 400, 1, max_lag=2, n_links=7)
    c0 = np.cumsum(np.random.default_rng(1).standard_normal(400))
    ctx = np.column_stack([c0, np.r_[c0[0], c0[:-1]]])
    df = b["df"] + 0.3 * c0[:, None] * np.linspace(1, 2, 5)
    res = run_cdnots_plus(
        df,
        CausalLearnFisherZ(df.values),
        num_lags=2,
        c_array=ctx,
        c_condition="always",
        addback_alpha=1e-4,
        veto_alpha=1e-3,
    )
    assert res.c_condition_active


def test_auto_equals_always_when_it_fires():
    df = _shifted()
    kw = dict(num_lags=1, return_pvals=True)
    a = run_cdnots_plus(df, ParCorr(df.values, device="cpu"), c_condition="auto", **kw)
    b = run_cdnots_plus(
        df, ParCorr(df.values, device="cpu"), c_condition="always", **kw
    )
    assert a.c_condition_active and b.c_condition_active
    assert np.array_equal(a.to_marks(), b.to_marks())
    assert [r[:3] for r in a.pvals] == [r[:3] for r in b.pvals]


def test_auto_stays_off_on_stationary_data():
    df = _stationary(seed=0)
    sel = run_cdnots_plus(df, ParCorr(df.values, device="cpu"), num_lags=1)
    auto = run_cdnots_plus(
        df, ParCorr(df.values, device="cpu"), num_lags=1, c_condition="auto"
    )
    assert auto.c_condition_active is False
    assert 0 < auto.c_gate_pvalue <= 1
    assert sel.c_gate_pvalue is None
    assert np.array_equal(sel.to_marks(), auto.to_marks())


def test_auto_fires_on_level_shifts():
    df = _shifted()
    res = run_cdnots_plus(
        df, ParCorr(df.values, device="cpu"), num_lags=1, c_condition="auto"
    )
    assert res.c_condition_active is True
    assert res.c_gate_pvalue < 1e-6 / D


def test_c_gate_alpha_sets_the_threshold():
    # A threshold near 1 fires on stationary data, and then auto is "always".
    df = _stationary(seed=0)
    kw = dict(num_lags=1)
    a = run_cdnots_plus(
        df,
        ParCorr(df.values, device="cpu"),
        c_condition="auto",
        c_gate_alpha=0.999999,
        **kw,
    )
    b = run_cdnots_plus(
        df, ParCorr(df.values, device="cpu"), c_condition="always", **kw
    )
    assert a.c_condition_active
    assert np.array_equal(a.to_marks(), b.to_marks())


def test_c_gate_alpha_accepts_numpy_scalars_and_rejects_bool():
    df = _stationary(seed=0)
    res = run_cdnots_plus(
        df,
        ParCorr(df.values, device="cpu"),
        num_lags=1,
        c_condition="auto",
        c_gate_alpha=np.float32(1e-6),
    )
    assert res.c_condition_active is False
    with pytest.raises(ValueError, match="c_gate_alpha"):
        run_cdnots_plus(
            df, ParCorr(df.values, device="cpu"), num_lags=1, c_gate_alpha=True
        )


def test_active_conditioning_warns_when_c_is_missing_on_some_rows():
    df = _stationary(seed=0)
    c = np.arange(len(df), dtype=float)
    c[:100] = np.nan  # e.g. a block without a context
    with pytest.warns(UserWarning, match="missing on 100 of"):
        run_cdnots_plus(
            df,
            ParCorr(df.values, device="cpu"),
            num_lags=1,
            c_array=c,
            c_condition="always",
        )


# ------------------------------------------------------------ trend gate


def _ar1(n, d, a, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, d))
    e = rng.standard_normal((n, d))
    for t in range(1, n):
        x[t] = a * x[t - 1] + e[t]
    return x


def test_trend_gate_ignores_strong_autocorrelation():
    # Stationary AR(0.95) wanders; HAC errors keep it from reading as a trend.
    ramp = np.arange(900.0)
    fired = [trend_gate(_ar1(900, 5, 0.95, s), ramp)[0] for s in range(20)]
    assert sum(fired) <= 2


def test_trend_gate_fires_on_a_shift_in_a_strongly_autoregressive_series():
    # The case the earlier phase-1 gate missed: own lags absorb the shift.
    n = 900
    x = _ar1(n, 5, 0.9, 0)
    shift = np.r_[
        np.zeros(n // 3), np.full(n // 3, 1.0), np.full(n - 2 * (n // 3), 2.0)
    ]
    y = np.zeros(n)
    e = np.random.default_rng(1).standard_normal(n)
    for t in range(1, n):  # soft intervention: AR(0.9) around a staircase mean
        y[t] = 0.9 * y[t - 1] + 0.1 * shift[t] * 4.0 + e[t]
    x[:, 2] = y
    fires, p = trend_gate(x, np.arange(n, dtype=float))
    assert fires and p < 1e-6 / 5


def test_trend_gate_skips_missing_rows_and_degenerate_context():
    rng = np.random.default_rng(0)
    n = 600
    ramp = np.arange(n, dtype=float)
    x = rng.standard_normal((n, 3))
    x[:, 1] += 0.01 * ramp
    x[::7, 1] = np.nan  # missing values are dropped per variable
    ctx = np.column_stack([ramp, 2 * ramp + 1, np.ones(n)])  # collinear + constant
    fires, p = trend_gate(x, ctx)
    assert fires and np.isfinite(p)
    # an all-missing variable is skipped, not an error
    x[:, 0] = np.nan
    assert trend_gate(x[:, [0]], ramp) == (False, pytest.approx(np.nan, nan_ok=True))


def test_prefix_carries_the_flag():
    df = _shifted()
    state = run_cdnots_plus(
        df,
        ParCorr(df.values, device="cpu"),
        num_lags=1,
        c_condition="always",
        return_prefix=True,
    )
    assert state.c_condition == "always" and state.c_condition_active
    assert finish_cdnots_plus(state).c_condition_active is True


def test_rejects_bad_values():
    df = _stationary()
    with pytest.raises(ValueError, match="c_condition must be one of"):
        run_cdnots_plus(df, ParCorr(df.values, device="cpu"), c_condition="yes")
    for bad in (0, 1, -1e-3, "1e-10"):
        with pytest.raises(ValueError, match="c_gate_alpha must be in"):
            run_cdnots_plus(
                df,
                ParCorr(df.values, device="cpu"),
                c_condition="auto",
                c_gate_alpha=bad,
            )
    with pytest.raises(ValueError, match="needs include_C=True"):
        run_cdnots_plus(
            df,
            ParCorr(df.values, device="cpu"),
            include_C=False,
            c_condition="always",
        )


def _ar1_stationary(n, d, a, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, d))
    x[0] = rng.standard_normal(d) / np.sqrt(1 - a * a)
    e = rng.standard_normal((n, d))
    for t in range(1, n):
        x[t] = a * x[t - 1] + e[t]
    return x


def test_trend_gate_bandwidth_adapts_to_near_unit_root_persistence():
    # A fixed Newey-West bandwidth fired on ~70% of stationary AR(0.98) runs.
    ramp = np.arange(900.0)
    fired = [trend_gate(_ar1_stationary(900, 8, 0.98, s), ramp)[0] for s in range(30)]
    assert sum(fired) <= 3


def test_trend_gate_is_offset_invariant_when_context_is_constant_on_kept_rows():
    # The context only varies across rows where X is missing, so it is
    # constant on X's rows and must not turn X's mean into "drift".
    n = 600
    c = np.r_[np.full(300, 0.1), np.full(300, 0.2)]
    x = np.random.default_rng(0).standard_normal(n)
    x[300:] = np.nan
    p0 = trend_gate(x[:, None], c)[1]
    p1 = trend_gate((x + 10)[:, None], c)[1]
    assert (np.isnan(p0) and np.isnan(p1)) or p0 == pytest.approx(p1)
    assert not trend_gate((x + 10)[:, None], c)[0]


def test_trend_gate_is_invariant_to_reordering_independent_blocks():
    # Autocovariances are summed within blocks only, so permuting whole
    # independent blocks does not change the statistic.
    rng = np.random.default_rng(3)
    nb, m = 10, 30
    ctx = np.repeat(np.arange(nb) % 2, m).astype(float)
    x = np.concatenate([_ar1_stationary(m, 1, 0.8, s)[:, 0] for s in range(nb)])
    x = x + 0.8 * ctx + 0.1 * rng.standard_normal(nb * m)
    block = np.repeat(np.arange(nb), m)
    order = np.r_[[b for b in range(nb) if b % 2 == 0], [b for b in range(nb) if b % 2]]
    rows = np.concatenate([np.flatnonzero(block == b) for b in order])
    p_a = trend_gate(x[:, None], ctx, block=block)[1]
    p_b = trend_gate(x[rows, None], ctx[rows], block=block[rows])[1]
    assert p_a == pytest.approx(p_b, rel=1e-9)


def test_trend_gate_sample_check_uses_the_informative_context_rank():
    # 40 block indicators, but X is observed in two blocks only, where a
    # single indicator varies; X shifts by 100 between them.
    nb, m = 41, 20
    block = np.repeat(np.arange(nb), m)
    ctx = np.zeros((nb * m, nb - 1))
    for b in range(1, nb):
        ctx[block == b, b - 1] = 1.0
    x = np.full(nb * m, np.nan)
    rng = np.random.default_rng(0)
    x[block == 0] = rng.standard_normal(m)
    x[block == 1] = 100 + rng.standard_normal(m)
    fires, p = trend_gate(x[:, None], ctx, block=block)
    assert fires and p < 1e-10


def test_trend_gate_rarely_fires_on_persistent_stationary_series_of_900_rows():
    # Known limit: at a few hundred rows near-unit-root series can still fire
    # (documented); from ~900 rows the persistence-aware bandwidth holds.
    longer = [
        trend_gate(_ar1_stationary(900, 8, 0.98, s), np.arange(900.0))[0]
        for s in range(30)
    ]
    assert sum(longer) <= 3


def test_trend_gate_survives_contexts_near_underflow():
    # 1e-200 * t passes the constant check; normalising must not square it to 0.
    n = 600
    ctx = np.r_[1e-200 * np.arange(300.0), np.arange(300.0)]
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, 2))
    x[300:, 0] = np.nan
    fires, p = trend_gate(x, ctx)
    assert np.isfinite(p) and not fires
    df = pd.DataFrame(x[:, [1]].repeat(2, axis=1) + rng.standard_normal((n, 2)))
    df.iloc[300:, 0] = np.nan
    res = run_cdnots_plus(
        df,
        ParCorr(df.values, device="cpu"),
        num_lags=1,
        c_array=ctx,
        c_condition="auto",
        impute="pairwise_complete",
    )
    assert res.c_gate_pvalue is not None


def test_trend_gate_fires_on_a_shift_across_many_short_blocks():
    # 100 independent 3-row blocks; a 100-sd level shift in the last 50.
    nb, m = 100, 3
    block = np.repeat(np.arange(nb), m)
    x = np.concatenate([_ar1_stationary(m, 1, 0.99, s)[:, 0] for s in range(nb)])
    ctx = (block >= 50).astype(float)
    x = x + 100.0 * ctx
    fires, p = trend_gate(x[:, None], ctx, block=block)
    assert fires and p < 1e-12


def test_trend_gate_depends_on_the_context_span_not_its_basis():
    rng = np.random.default_rng(23)
    z1, z2 = rng.normal(size=600), rng.normal(size=600)
    y = np.random.default_rng(0).normal(size=(600, 1))
    p_near = trend_gate(y, np.column_stack([z1, z1 + 1e-7 * z2]))[1]
    p_plain = trend_gate(y, np.column_stack([z1, z2]))[1]
    assert p_near == pytest.approx(p_plain, rel=1e-6)
    assert not trend_gate(y, np.column_stack([z1, z1 + 1e-7 * z2]))[0]


def test_trend_gate_is_invariant_to_rescaling_the_context():
    t = np.arange(600.0)
    y = (0.1 * t + np.random.default_rng(0).standard_normal(600))[:, None]
    a, b = trend_gate(y, t), trend_gate(y, 1e-12 * t)
    assert a[0] and b[0]
    assert a[1] == pytest.approx(b[1], abs=1e-300)
