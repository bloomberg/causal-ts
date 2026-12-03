# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""A negative ``max_lag`` / ``num_lags`` is rejected up front (public #225)."""

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from causalts.baselines import ges_discovery
from causalts.cdnots.phase3_utils import run_cdnots, run_cdnots_plus
from causalts.ci_tests import ParCorrGPU
from causalts.cli import main
from causalts.inspection import inspect_df
from causalts.lges import lges_discovery, tges_discovery


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(200, 3)), columns=["x", "y", "z"])


@pytest.fixture(scope="module")
def csv_path(df, tmp_path_factory):
    path = tmp_path_factory.mktemp("neg_lag") / "data.csv"
    df.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("fn", [run_cdnots, run_cdnots_plus])
def test_cdnots_rejects_negative_num_lags(df, fn):
    with pytest.raises(ValueError, match="num_lags must be >= 0"):
        fn(df, ParCorrGPU(np.zeros((2, 2)), device="cpu"), num_lags=-1)


@pytest.mark.parametrize("fn", [lges_discovery, tges_discovery, ges_discovery])
def test_ges_family_rejects_negative_max_lag(df, fn):
    with pytest.raises(ValueError, match="max_lag must be >= 0, got -1"):
        fn(df, max_lag=-1)


def test_inspect_df_rejects_negative_max_lag(df):
    with pytest.raises(ValueError, match="max_lag must be >= 0, got -2"):
        inspect_df(df, max_lag=-2)


def test_inspect_df_still_infers_lag(df):
    assert inspect_df(df)["recommendation"]["max_lag"] >= 0


@pytest.mark.parametrize("fn", [lges_discovery, tges_discovery, ges_discovery])
def test_ges_family_accepts_zero_max_lag(df, fn):
    G, _ = fn(df, max_lag=0)
    assert G.shape == (3, 3, 1)


@pytest.mark.parametrize(
    "args",
    [
        ["inspect", "{csv}", "--max-lag", "-2"],
        ["discover", "{csv}", "--max-lag", "-1", "--no-plot"],
        ["generate", "--dataset", "ex1", "--max-lag", "-1"],
    ],
)
def test_cli_rejects_negative_max_lag(csv_path, tmp_path, args):
    args = [a.format(csv=csv_path) for a in args]
    res = CliRunner().invoke(main, ["-o", str(tmp_path), *args])
    assert res.exit_code == 2
    assert "--max-lag" in res.output
