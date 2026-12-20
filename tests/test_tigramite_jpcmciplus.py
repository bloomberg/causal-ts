# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for ``run_jpcmciplus``, ``node_classification_from_contexts`` and the
adapter's multiple-dataset guard in ``causalts.tigramite_discovery``.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tigramite")

from causalts import tigramite_discovery as td  # noqa: E402
from causalts.ci_tests import ParCorr  # noqa: E402


def _system_with_context(T=400, seed=0):
    """Two system variables; a context column shifts X0 and X0 -> X1 at lag 1."""
    rng = np.random.default_rng(seed)
    ctx = np.repeat([0.0, 1.0], T // 2)
    x = rng.standard_normal((T, 2))
    x[:, 0] += 2.0 * ctx
    for t in range(1, T):
        x[t, 1] += 0.8 * x[t - 1, 0]
    return pd.DataFrame({"X0": x[:, 0], "X1": x[:, 1], "ctx": ctx})


def test_node_classification_from_contexts():
    assert td.node_classification_from_contexts(2, 1) == {
        0: "system",
        1: "system",
        2: "space_context",
    }
    nc = td.node_classification_from_contexts(1, 2, role="space_dummy")
    assert nc == {0: "system", 1: "space_dummy", 2: "space_dummy"}


def test_run_jpcmciplus_finds_system_and_context_links():
    df = _system_with_context()
    nc = td.node_classification_from_contexts(2, 1)
    G, info = td.run_jpcmciplus(df, tau_max=1, node_classification=nc)
    assert G.shape == (3, 3, 2)
    assert G[0, 1, 1] == 1  # X0(t-1) -> X1(t)
    assert G[2, 0, 0] == 1  # context -> X0
    assert G[:, 2].sum() == 0  # nothing causes the context
    assert info["method"] == "jpcmciplus"
    assert info["node_classification"] == nc


def test_run_jpcmciplus_validates_the_classification():
    df = _system_with_context(T=50)
    with pytest.raises(ValueError, match="missing \\[2\\]"):
        td.run_jpcmciplus(df, tau_max=1, node_classification={0: "system", 1: "system"})
    with pytest.raises(ValueError, match="unknown node roles"):
        td.run_jpcmciplus(
            df, tau_max=1, node_classification={0: "system", 1: "system", 2: "ctx"}
        )


def test_run_jpcmciplus_block_id_checks():
    df = _system_with_context(T=50)
    nc = td.node_classification_from_contexts(2, 1)
    with pytest.raises(ValueError, match="cannot read"):
        td.run_jpcmciplus(
            df,
            tau_max=1,
            node_classification=nc,
            ci_test=ParCorr(np.zeros((2, 2))),
            block_id=np.zeros(50),
        )


@pytest.mark.parametrize(
    "ci_test, provider",
    [(None, "tigramite"), ("tigramite:parcorr", "tigramite"), ("parcorr", "causal-ts")],
)
def test_run_jpcmciplus_names_and_block_id(ci_test, provider):
    """The default is tigramite's ParCorr; plain "parcorr" is the causal-ts
    test, which block_id refuses, pointing to tigramite:parcorr."""
    df = _system_with_context(T=200)
    nc = td.node_classification_from_contexts(2, 1)
    _, info = td.run_jpcmciplus(df, tau_max=1, node_classification=nc, ci_test=ci_test)
    assert info["ci_test"]["provider"] == provider
    block = np.repeat([0, 1], 100)
    if provider == "tigramite":
        td.run_jpcmciplus(
            df, tau_max=1, node_classification=nc, ci_test=ci_test, block_id=block
        )
    else:
        with pytest.raises(ValueError, match="ci_test='tigramite:parcorr'"):
            td.run_jpcmciplus(
                df, tau_max=1, node_classification=nc, ci_test=ci_test, block_id=block
            )


def test_adapter_rejects_multiple_datasets():
    class _DF:
        values = {0: np.zeros((5, 2)), 1: np.zeros((5, 2))}

    a = td.CITestAdapter(ParCorr(np.zeros((2, 2))))
    with pytest.raises(ValueError, match="multiple-dataset input"):
        a.set_dataframe(_DF())
