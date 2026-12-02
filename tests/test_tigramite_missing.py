# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Missing values in run_pcmci / run_pcmciplus: ``impute=None`` raises,
``impute="pairwise_complete"`` (tigramite ``missing_flag``) and ``"var_em"``."""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tigramite")

from causalts.ci_tests import ParCorrGPU  # noqa: E402
from causalts.tigramite_discovery import (  # noqa: E402
    _missing_sentinel,
    _to_tigramite_df_missing,
    run_pcmci,
    run_pcmciplus,
    run_tigramite,
)

RUNNERS = [run_pcmci, run_pcmciplus]
TRUE_EDGES = {(0, 1, 1), (1, 2, 1)}


def _lagged_chain(T=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, 3))
    for t in range(1, T):
        x[t, 1] += 0.6 * x[t - 1, 0]
        x[t, 2] += 0.6 * x[t - 1, 1]
    return pd.DataFrame(x, columns=["A", "B", "C"])


def _mcar(df, frac=0.1, seed=1):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out[rng.random(df.shape) < frac] = np.nan
    return out


def _cross_edges(G):
    return {(int(i), int(j), int(k)) for i, j, k in zip(*np.nonzero(G)) if i != j}


@pytest.mark.parametrize("runner", RUNNERS)
def test_missing_raises_by_default_and_lists_options(runner):
    with pytest.raises(ValueError, match="impute='mi'") as exc:
        runner(_mcar(_lagged_chain(T=200)), tau_max=1)
    for opt in ("pairwise_complete", "var_em"):
        assert opt in str(exc.value)


@pytest.mark.parametrize("runner", RUNNERS)
def test_missing_recovers_lagged_chain(runner):
    df = _mcar(_lagged_chain())
    before = df.copy()
    G, _ = runner(df, tau_max=2, impute="pairwise_complete")
    assert _cross_edges(G) == TRUE_EDGES
    pd.testing.assert_frame_equal(df, before)  # caller's frame is not mutated


@pytest.mark.parametrize("runner", RUNNERS)
def test_missing_recovers_lagged_chain_with_causalts_ci_test(runner):
    """CITestAdapter builds its own arrays; it must drop flagged samples too."""
    G, _ = runner(
        _mcar(_lagged_chain()),
        tau_max=2,
        ci_test=ParCorrGPU(np.zeros((2, 2)), device="cpu"),
        impute="pairwise_complete",
    )
    assert _cross_edges(G) == TRUE_EDGES


@pytest.mark.parametrize("runner", RUNNERS)
def test_pairwise_complete_is_a_no_op_on_complete_data(runner):
    df = _lagged_chain(T=300)
    G0, info0 = runner(df, tau_max=2)
    G1, info1 = runner(df, tau_max=2, impute="pairwise_complete")
    np.testing.assert_array_equal(G0, G1)
    np.testing.assert_array_equal(info0["p_matrix"], info1["p_matrix"])
    np.testing.assert_array_equal(info0["val_matrix"], info1["val_matrix"])


@pytest.mark.parametrize("x_lag", [0, 2])
def test_adapter_drops_the_same_samples_as_tigramite(x_lag):
    """CITestAdapter's array equals tigramite's construct_array under the flag,
    including contemporaneous (lag-0) entries."""
    from causalts.tigramite_discovery import CITestAdapter

    df = _mcar(_lagged_chain(T=300), frac=0.15)
    tig = _to_tigramite_df_missing(df, "pairwise_complete", "test")
    adapter = CITestAdapter(ParCorrGPU(np.zeros((2, 2)), device="cpu"))
    adapter.set_dataframe(tig)
    tau_max = 2
    X, Y, Z = [(0, -x_lag)], [(2, 0)], [(1, 0), (1, -1)]
    ours = adapter._get_array(X, Y, Z, tau_max=tau_max)[0]
    ref = tig.construct_array(X, Y, Z, tau_max=tau_max, cut_off="2xtau_max")[0]
    assert not np.isnan(ours).any()
    assert ours.shape[1] < df.shape[0] - 2 * tau_max  # rows were dropped
    np.testing.assert_array_equal(ours, ref)


@pytest.mark.parametrize(
    "cut_off", ["2xtau_max", "tau_max", "max_lag", "max_lag_or_tau_max"]
)
@pytest.mark.parametrize("z_lag", [0, 1, 2])
def test_adapter_sample_selection_matches_tigramite(cut_off, z_lag):
    """Same reference times as tigramite, including PCMCI's shifted parents
    (a Z lag up to 2 * tau_max): T=100, tau_max=1 gives 98 samples for
    '2xtau_max', not 96."""
    from tigramite import data_processing as pp

    from causalts.tigramite_discovery import CITestAdapter, _MICITestAdapter

    df = _lagged_chain(T=100)
    tig = pp.DataFrame(df.to_numpy())
    X, Y, Z = [(0, -1)], [(1, 0)], [(2, -z_lag)]
    if cut_off == "tau_max" and z_lag > 1:
        pytest.skip("tigramite reads before the series start here")
    ref = tig.construct_array(X, Y, Z, tau_max=1, cut_off=cut_off)[0]
    adapter = CITestAdapter(ParCorrGPU(np.zeros((2, 2)), device="cpu"))
    adapter.set_dataframe(tig)
    ours = adapter._get_array(X, Y, Z, tau_max=1, cut_off=cut_off)[0]
    np.testing.assert_array_equal(ours, ref)
    if cut_off == "2xtau_max":
        assert ours.shape[1] == 98
    # The MI adapter builds its arrays with the same method.
    values = df.to_numpy()
    mi = _MICITestAdapter(
        ParCorrGPU(np.zeros((2, 2)), device="cpu"), values, [values] * 2, m=2, seed=0
    )
    obs, _ = mi._array_on(mi._observed, X, Y, Z, 1, cut_off)
    np.testing.assert_array_equal(obs, ref)


def test_sentinel_avoids_values_present_in_the_data():
    first = _missing_sentinel(np.array([0.0, 1.0]))
    assert np.isfinite(first)
    second = _missing_sentinel(np.array([first, 1.0]))
    assert second != first and np.isfinite(second)


def test_real_value_equal_to_default_sentinel_is_not_flagged():
    df = _lagged_chain(T=300)
    df.iloc[10, 0] = _missing_sentinel(np.array([0.0]))  # the default sentinel
    df.iloc[20, 1] = np.nan
    tig = _to_tigramite_df_missing(df, "pairwise_complete", "test")
    values = tig.values[0]
    # tigramite maps the flag back to NaN: only the real gap may become NaN.
    assert np.isnan(values).sum() == 1 and np.isnan(values[20, 1])
    assert values[10, 0] == df.iloc[10, 0]


def test_run_tigramite_forwards_impute():
    G, _ = run_tigramite(
        _mcar(_lagged_chain()), method="pcmci", tau_max=2, impute="pairwise_complete"
    )
    assert _cross_edges(G) == TRUE_EDGES
    with pytest.raises(ValueError, match="pcmciplus"):
        run_tigramite(_lagged_chain(T=200), method="fullci", impute="mi")


@pytest.mark.parametrize("runner", RUNNERS)
def test_var_em_prefill_runs(runner):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        G, _ = runner(_mcar(_lagged_chain()), tau_max=2, impute="var_em")
    assert TRUE_EDGES <= _cross_edges(G)


@pytest.mark.parametrize(
    "impute, kw",
    [(None, {"m": 3}), ("pairwise_complete", {"m": 3}), ("var_em", {"m": 3})],
)
def test_impute_kwargs_validated(impute, kw):
    with pytest.raises(ValueError, match="impute_kwargs"):
        run_pcmci(
            _mcar(_lagged_chain(T=200)), tau_max=1, impute=impute, impute_kwargs=kw
        )


def test_mi_rejects_unknown_impute_kwargs():
    with pytest.raises(ValueError, match="unknown"):
        run_pcmci(
            _mcar(_lagged_chain(T=200)), tau_max=1, impute="mi", impute_kwargs={"p": 2}
        )


@pytest.mark.parametrize("impute", ["mi", "pairwise_complete"])
def test_pcmci_accepts_nullable_numeric_columns(impute):
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmci

    rng = np.random.default_rng(15)
    df = pd.DataFrame(rng.standard_normal((150, 3)), columns=["a", "b", "c"])
    df = df.astype("Float64")
    df.iloc[[3, 30, 90], 1] = pd.NA
    kw = {"impute_kwargs": {"m": 2, "n_sweeps": 2}} if impute == "mi" else {}
    G, _ = run_pcmci(df, tau_max=1, impute=impute, **kw)
    assert G.shape[0] == 3


@pytest.mark.parametrize("pc_alpha", [None, [0.9, 0.0001]])
def test_mi_rejects_automatic_pc_alpha_selection(pc_alpha):
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    rng = np.random.default_rng(20)
    df = pd.DataFrame(rng.standard_normal((150, 3)), columns=["a", "b", "c"])
    df.iloc[[3, 30, 90], 1] = np.nan
    with pytest.raises(ValueError, match="pc_alpha"):
        run_pcmciplus(
            df,
            tau_max=1,
            pc_alpha=pc_alpha,
            impute="mi",
            impute_kwargs={"m": 2, "n_sweeps": 2},
        )


def test_mi_pc_alpha_check_runs_before_imputation(monkeypatch):
    pytest.importorskip("tigramite")
    import causalts.imputation as imp
    import causalts.tigramite_discovery as td

    calls = []
    orig = imp.mi_impute

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(imp, "mi_impute", spy)
    rng = np.random.default_rng(21)
    df = pd.DataFrame(rng.standard_normal((150, 3)), columns=["a", "b", "c"])
    df.iloc[[3, 30, 90], 1] = np.nan
    with pytest.raises(ValueError, match="pc_alpha"):
        td.run_pcmciplus(
            df,
            tau_max=1,
            pc_alpha=None,
            impute="mi",
            impute_kwargs={"m": 2, "n_sweeps": 2},
        )
    assert calls == []


def test_mi_accepts_a_one_element_pc_alpha_list():
    pytest.importorskip("tigramite")
    from causalts.tigramite_discovery import run_pcmciplus

    rng = np.random.default_rng(22)
    df = pd.DataFrame(rng.standard_normal((150, 3)), columns=["a", "b", "c"])
    df.iloc[[3, 30, 90], 1] = np.nan
    G, _ = run_pcmciplus(
        df,
        tau_max=1,
        pc_alpha=[0.05],
        impute="mi",
        impute_kwargs={"m": 2, "n_sweeps": 2},
    )
    assert G.shape[0] == 3
