# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CDNOTS+ with gaps: impute="mi" and abstention on untestable queries."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.lag_refine import refine_lagged
from causalts.cdnots.phase3_utils import run_cdnots_plus
from causalts.cdnots.skeleton_discovery import initialize_graph
from causalts.ci_tests.abstain import CIOutcome
from causalts.ci_tests.gcmi import GCMI
from causalts.ci_tests.kci import KCI
from causalts.ci_tests.mi_pooled import MIPooledCIT
from causalts.ci_tests.parcorr import ParCorr
from causalts.ci_tests.raft import RAFTCI

MI = {"m": 3, "seed": 1, "n_sweeps": 5}


def _parcorr():
    return ParCorr(np.zeros((4, 3)), device="cpu")


def _chain(seed, T=300, b=0.4, rate=0.0):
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


def _same(r0, r1):
    np.testing.assert_array_equal(r0.cg_tig, r1.cg_tig)
    np.testing.assert_array_equal(r0.pvalue_matrix, r1.pvalue_matrix)
    assert r0.pvals == r1.pvals


# ------------------------------------------------------ complete data


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"addback_alpha": 1e-4, "veto_alpha": 1e-3},
        {"c_condition": "always"},
        {"num_lags": 2, "lag_verify": True},
    ],
)
def test_complete_data_mi_is_impute_none(kw):
    df = _chain(1, T=200)
    kw = {"num_lags": 1, "return_pvals": True, **kw}
    r0 = run_cdnots_plus(df, _parcorr(), **kw)
    with pytest.warns(UserWarning, match="no NaN"):
        r1 = run_cdnots_plus(df, _parcorr(), impute="mi", **kw)
    _same(r0, r1)
    # No abstention machinery on complete data: nothing to record.
    assert r0.impute_info is None and r1.impute_info is None
    assert r0.untested_queries == []


def test_complete_data_leaves_the_test_out_of_strict_mode():
    test = _parcorr()
    test.set_strict_untestable(True)  # e.g. left over by another engine
    df = _chain(1, T=200)
    r0 = run_cdnots_plus(df, _parcorr(), num_lags=1, return_pvals=True)
    r1 = run_cdnots_plus(df, test, num_lags=1, return_pvals=True)
    _same(r0, r1)
    assert test.strict_untestable  # the caller's mode is given back


# ------------------------------------------------------------- MI runs


def test_mi_parcorr_runs_on_gaps_and_records_impute_info():
    df = _chain(4, T=250, rate=0.3)
    kw = dict(num_lags=1, impute="mi", impute_kwargs=MI, return_pvals=True)
    r1 = _quiet(run_cdnots_plus, df, _parcorr(), **kw)
    r2 = _quiet(run_cdnots_plus, df, _parcorr(), **kw)
    _same(r1, r2)
    info = r1.impute_info
    assert info["impute"] == "mi"
    assert info["mi"]["m"] == 3 and info["mi"]["n_lags"] == 1
    assert info["mi"]["pooling"] == "rubin_fisher_z"
    assert info["untested_queries"] == len(r1.untested_queries)
    # MI recovers the chain the 30% MCAR gaps leave intact.
    assert r1.cg_tig[0, 1, 1] and r1.cg_tig[1, 2, 1]


def test_mi_with_refinement_and_c_condition_runs():
    df = _chain(4, T=250, rate=0.3)
    res = _quiet(
        run_cdnots_plus,
        df,
        _parcorr(),
        num_lags=1,
        impute="mi",
        impute_kwargs=MI,
        addback_alpha=1e-4,
        veto_alpha=1e-3,
        c_condition="always",
    )
    assert res.impute_info["impute"] == "mi"
    assert res.c_condition_active


def test_mi_raft_runs_with_d2_pooling():
    df = _chain(5, T=200, rate=0.3)
    res = _quiet(
        run_cdnots_plus,
        df,
        RAFTCI(np.zeros((10, 3))),
        num_lags=1,
        include_C=False,
        impute="mi",
        impute_kwargs=MI,
    )
    assert res.impute_info["mi"]["pooling"] == "d2"


def test_mci_and_collider_phases_pool_on_the_deep_array(monkeypatch):
    seen = set()
    real = MIPooledCIT.__call__
    real_batch = MIPooledCIT.batch_test_status

    def spy(self, *a, **k):
        seen.add(self.data.shape[1])
        return real(self, *a, **k)

    def spy_batch(self, *a, **k):
        seen.add(self.data.shape[1])
        return real_batch(self, *a, **k)

    monkeypatch.setattr(MIPooledCIT, "__call__", spy)
    monkeypatch.setattr(MIPooledCIT, "batch_test_status", spy_batch)
    df = _chain(4, T=250, rate=0.3)
    _quiet(
        run_cdnots_plus,
        df,
        _parcorr(),
        num_lags=1,
        impute="mi",
        impute_kwargs=MI,
        veto_alpha=1e-3,
    )
    n_inst = 4  # a, b, c, C
    assert seen == {2 * n_inst, 3 * n_inst}  # window (lags 0-1), deep (0-2)


def test_mi_refinement_tests_rows_the_observed_array_lacks(monkeypatch):
    # 70% MCAR: hardly any row of the deep array is complete, so counting
    # observed rows would skip every add-back / veto test. Under MI the
    # copies are complete and the pooled test decides.
    import causalts.cdnots.lag_refine as lr

    tested = {}
    real = lr.refine_lagged

    def spy(*a, **k):
        out = real(*a, **k)
        tested.update(k["tested"])
        return out

    monkeypatch.setattr(lr, "refine_lagged", spy)
    df = _chain(3, T=300, rate=0.7)
    _quiet(
        run_cdnots_plus,
        df,
        _parcorr(),
        num_lags=1,
        include_C=False,
        impute="mi",
        impute_kwargs=MI,
        addback_alpha=1e-4,
        veto_alpha=1e-3,
    )
    assert tested


# ------------------------------------------------------------ abstention


def test_untestable_queries_keep_the_adjacency_without_imputation():
    # c is observed on 20 rows only: every query on c has too few rows.
    df = _chain(2, T=200)
    df.loc[20:, "c"] = np.nan
    test = _parcorr()
    res = run_cdnots_plus(
        df, test, num_lags=1, include_C=False, return_pvals=True, show_progress=False
    )
    assert res.untested_queries
    assert res.impute_info["impute"] is None
    assert res.impute_info["untested_queries"] == len(res.untested_queries)
    assert res.impute_info["untested_by_reason"] == {
        "insufficient_samples": len(res.untested_queries)
    }
    # Not read as independence: c stays adjacent to a and b at lag 1.
    assert res.cg_tig[0, 2, 1] and res.cg_tig[1, 2, 1]
    # No p = 0 placeholder in the records.
    assert not any(r[3] == 0.0 for r in res.pvals)
    assert not test.strict_untestable


def test_gaps_only_in_the_rows_the_deep_array_reads_switch_abstention_on():
    # With num_lags=1 the window array reads df from row 1, the deep (MCI)
    # array from row 0: a gap in row 0 reaches only the deep phases.
    df = _chain(2, T=200)
    df.iloc[0, 2] = np.nan
    res = run_cdnots_plus(df, _parcorr(), num_lags=1, include_C=False)
    assert res.impute_info is not None
    assert res.impute_info["untested_queries"] == len(res.untested_queries)


def test_untestable_queries_keep_the_adjacency_under_mi():
    # 29 embedded rows: every pooled query fails the sample rule.
    df = _chain(2, T=31, rate=0.1)
    res = _quiet(
        run_cdnots_plus,
        df,
        _parcorr(),
        num_lags=1,
        include_C=False,
        impute="mi",
        impute_kwargs=MI,
    )
    assert res.untested_queries
    assert res.cg_tig[0, 1, 1] and res.cg_tig[0, 2, 1] and res.cg_tig[1, 2, 1]


def _window(n_vars, num_lags, directed=()):
    cg = initialize_graph(np.zeros((20, n_vars * (num_lags + 1))), None)
    for e in list(cg.G.get_graph_edges()):
        cg.G.remove_edge(e)
    for a, b in directed:
        cg.G.add_directed_edge(cg.G.nodes[a], cg.G.nodes[b])
    return cg


def test_addback_does_not_add_a_link_on_an_untestable_query():
    cg = _window(2, 1)
    changes = refine_lagged(
        cg,
        lambda x, y, Z: (0.0, 0.0),  # AbstainingCIT's answer
        1,
        c_start=2,
        alpha_add=0.05,
        outcome=lambda: CIOutcome("untestable", None, None, (), None, "x"),
    )
    assert changes == []
    assert cg.G.get_edge(cg.G.nodes[2], cg.G.nodes[1]) is None


def test_addback_skips_untestable_queries_end_to_end(monkeypatch):
    # Phase 1 (window array) tests normally and drops links; every query on
    # the deep array (MCI, collider votes, add-back / veto) is untestable.
    # AbstainingCIT answers those p = 0, which the add-back would otherwise
    # read as a link to add.
    from causalts.ci_tests.cit_test import CIUntestableError

    real = ParCorr.__call__

    def deep_untestable(self, X, Y, condition_set=None):
        if self.data.shape[1] > 6:  # window: 3 variables x lags 0-1
            raise CIUntestableError("numerical_failure", "forced")
        return real(self, X, Y, condition_set)

    df = _chain(2, T=200, b=0.0)  # no links: phase 1 drops the cross pairs
    df.iloc[5, 0] = np.nan  # gaps switch abstention on
    test = _parcorr()
    test.enable_batching = False
    monkeypatch.setattr(ParCorr, "__call__", deep_untestable)
    res = run_cdnots_plus(
        df,
        test,
        num_lags=1,
        include_C=False,
        addback_alpha=1e-4,
        veto_alpha=1e-3,
        show_progress=False,
    )
    assert res.untested_queries
    assert not any(ch["action"] == "added" for ch in res.lag_refinements)
    assert not res.cg_tig[0, 1, 1] and not res.cg_tig[1, 2, 1]


# ------------------------------------------------------------- validation


def test_mi_rejects_what_cdnots_rejects():
    df = _chain(4, T=120, rate=0.2)
    with pytest.raises(ValueError, match="unknown"):
        run_cdnots_plus(df, _parcorr(), impute="mi", impute_kwargs={"p": 2})
    with pytest.raises(ValueError, match="below the maximum tested lag"):
        run_cdnots_plus(
            df, _parcorr(), num_lags=2, impute="mi", impute_kwargs={"n_lags": 1}
        )
    with pytest.raises(NotImplementedError, match="discrete"):
        run_cdnots_plus(df, _parcorr(), impute="mi", discrete_cols=["a"])
    with pytest.raises(ValueError, match="block_id"):
        run_cdnots_plus(df, _parcorr(), impute="mi", block_id=np.repeat([0, 1], 60))
    with pytest.raises(NotImplementedError, match="not supported"):
        run_cdnots_plus(df, GCMI(np.zeros((10, 3)), device="cpu"), impute="mi")
    with pytest.raises(ValueError, match="no Rubin pooling rule"):
        run_cdnots_plus(
            df,
            KCI(np.zeros((10, 3)), device="cpu"),
            impute="mi",
            impute_kwargs={"pooling": "rubin"},
        )


# --------------------------------------------------------------------- CLI


def test_cli_cdnots_plus_impute_mi(tmp_path):
    from click.testing import CliRunner

    from causalts.cli import main

    csv = tmp_path / "gaps.csv"
    _chain(6, T=200, rate=0.2).to_csv(csv, index=False)
    args = ["-o", str(tmp_path), "-s", "0", "discover", str(csv), "-a", "cdnots+"]
    args += ["--max-lag", "1", "--impute", "mi", "--impute-kwargs", '{"m": 3}']
    res = CliRunner().invoke(main, [*args, "--json"])
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output[res.output.index("{") :])
    assert summary["impute"] == "mi"
    assert summary["impute_info"]["mi"]["m"] == 3
    assert summary["impute_info"]["mi"]["seed"] == 0
