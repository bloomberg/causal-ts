# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CDNOTS inputs that already failed now fail with a message that names the cause.

- ``alpha`` outside (0, 1) or not a number (was a bare ``AssertionError`` or a
  ``TypeError`` from a comparison);
- ``max_combinations`` negative or not an integer (was ``islice``'s message);
- ``max_degree`` not an integer where the search compares or counts with it;
- a text column (was ``TypeError`` from ``np.allclose`` on strings);
- ``CdnotsResult.plot_pvalues`` without stored p-values, or with a
  ``graph_true`` that leaves out the C rows.

Valid inputs, and the invalid ones that run today, behave as before.
"""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from causalts.cdnots import run_cdnots, run_cdnots_plus  # noqa: E402
from causalts.cdnots.phase3_utils import _detect_discrete_cols  # noqa: E402
from causalts.ci_tests.parcorr import ParCorr  # noqa: E402


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    T = 150
    x = rng.normal(size=T)
    y = np.r_[0.0, 0.8 * x[:-1]] + 0.3 * rng.normal(size=T)
    return pd.DataFrame({"x": x, "y": y, "z": rng.normal(size=T)})


def _run(fn, df, **kw):
    return fn(df, ParCorr(df.values), num_lags=2, **kw)


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
@pytest.mark.parametrize("alpha", [0, 1, 1.5, -0.1, float("nan")])
def test_alpha_out_of_range(fn, df, alpha):
    with pytest.raises(ValueError, match="alpha must be a number strictly between"):
        _run(fn, df, alpha=alpha)


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_alpha_not_a_number(fn, df):
    with pytest.raises(TypeError, match="alpha must be a number strictly between"):
        _run(fn, df, alpha="0.05")


@pytest.mark.parametrize("value", [-1, 2.5])
def test_max_combinations_invalid(df, value):
    with pytest.raises(ValueError, match="max_combinations must be None or an integer"):
        _run(run_cdnots, df, max_combinations=value)


@pytest.mark.parametrize(
    "fn, value",
    [(run_cdnots, "2"), (run_cdnots_plus, "2"), (run_cdnots_plus, 2.5)],
)
def test_max_degree_invalid(fn, df, value):
    with pytest.raises(TypeError, match="max_degree must be None or an integer"):
        _run(fn, df, max_degree=value)


def test_valid_arguments_still_run(df):
    r = _run(run_cdnots, df, alpha=0.05, max_degree=2, max_combinations=0)
    assert r.cg_tig.shape[-1] == 3  # ran (lags 0-2)
    r = _run(run_cdnots_plus, df, alpha=0.01, max_degree=1)
    assert r.cg_tig.shape[-1] == 3  # ran (lags 0-2)


def test_text_column_names_the_column(df):
    bad = df.assign(s=["a"] * len(df))
    with pytest.raises(TypeError, match="column 's' has dtype"):
        run_cdnots(bad, ParCorr(np.zeros((len(df), 4))), num_lags=1)
    # numbers stored as objects failed the same way; the message says what to do
    obj = pd.DataFrame({"o": pd.Series([1, 2, 3] * 10, dtype=object)})
    with pytest.raises(TypeError, match=r"astype\(float\)"):
        _detect_discrete_cols(obj, len(obj))
    # numeric and boolean columns are unchanged
    ok = pd.DataFrame({"i": [1, 2, 1] * 10, "f": np.linspace(0, 1, 30)})
    assert _detect_discrete_cols(ok, len(ok)) == ["i"]


def test_plot_pvalues(df):
    gt = np.zeros((3, 3, 3), dtype=int)
    gt[0, 1, 1] = 1
    with pytest.raises(ValueError, match="return_pvals=True"):
        _run(run_cdnots, df).plot_pvalues(gt)
    r = _run(run_cdnots, df, return_pvals=True)
    assert r.pvalue_matrix.shape == (4, 4, 3)  # x, y, z and C
    with pytest.raises(ValueError, match=r"Pad graph_true with zeros"):
        r.plot_pvalues(gt)
    assert r.plot_pvalues(np.pad(gt, ((0, 1), (0, 1), (0, 0)))) is not None
    r = _run(run_cdnots, df, return_pvals=True, include_C=False)
    assert r.plot_pvalues(gt) is not None
