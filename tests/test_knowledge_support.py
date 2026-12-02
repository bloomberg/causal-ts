# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Central knowledge-support check: constraint kinds, per-algorithm support,
the generated docs table, the single both-given rule and the add_*_edge
deprecation."""

import importlib.util
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from causalts.cdnots.ancestral import CausalKnowledge
from causalts.knowledge_support import (
    SUPPORTS,
    check_supported,
    support_table_markdown,
)

needs_tigramite = pytest.mark.skipif(
    importlib.util.find_spec("tigramite") is None, reason="needs tigramite"
)


def _legacy(required=False):
    return CausalKnowledge()._add_legacy_edge(required, "X0", "X1", 1, 0)


@pytest.mark.parametrize(
    "build, kinds",
    [
        (lambda: CausalKnowledge(), set()),
        (lambda: _legacy(), {"edge"}),
        (lambda: CausalKnowledge().forbid_edge("X0", "X1"), {"lag_edge"}),
        (lambda: CausalKnowledge().require_edge("X0", "X1", lags=2), {"lag_edge"}),
        (
            lambda: CausalKnowledge().require_edge(
                "X0", "X1", lags=(1, 2), quantifier="all"
            ),
            {"lag_edge"},
        ),
        (lambda: CausalKnowledge().require_edge("X0", "X1", lags=(1, 2)), {"any_lag"}),
        (lambda: CausalKnowledge().require_edge("X0", "X1"), {"any_lag"}),
        (lambda: CausalKnowledge().forbid_ancestor("X0", "X1"), {"ancestor"}),
    ],
)
def test_kinds(build, kinds):
    assert build().kinds() == kinds


def test_check_supported_names_constraints_and_alternatives():
    kn = CausalKnowledge().require_ancestor("X0", "X1")
    with pytest.raises(NotImplementedError) as e:
        check_supported(kn, "Cedar")
    msg = str(e.value)
    assert "require_ancestor / forbid_ancestor is not supported by Cedar" in msg
    assert "CDNOTS" in msg
    check_supported(kn, "CDNOTS")
    check_supported(None, "LPCMCI")
    check_supported(CausalKnowledge(), "LPCMCI")


def test_unrecognised_kind_is_unsupported(monkeypatch):
    kn = CausalKnowledge()
    monkeypatch.setattr(kn, "kinds", lambda: frozenset({"tier"}))
    with pytest.raises(NotImplementedError, match="tier is not supported by CDNOTS"):
        check_supported(kn, "CDNOTS")


def test_unsupported_by_default():
    # an algorithm that declares nothing rejects every kind
    for k in (_legacy(), CausalKnowledge().forbid_edge("X0", "X1")):
        with pytest.raises(NotImplementedError, match="not supported by LPCMCI"):
            check_supported(k, "LPCMCI")


def test_docs_table_is_generated_from_supports():
    doc = pathlib.Path(__file__).parents[1] / "docs" / "api" / "discovery.md"
    assert support_table_markdown() in doc.read_text()
    assert set(SUPPORTS["CDNOTS"]) >= set(SUPPORTS["Cedar"])


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 3))
    for t in range(1, 300):
        x[t, 1] += 0.6 * x[t - 1, 0]
    return pd.DataFrame(x, columns=["X0", "X1", "X2"])


@needs_tigramite
def test_lpcmci_raises_for_edges_and_accepts_empty_knowledge(df):
    from causalts.tigramite_discovery import run_lpcmci

    with pytest.raises(NotImplementedError, match="not supported by LPCMCI"):
        run_lpcmci(df, tau_max=1, knowledge=CausalKnowledge().forbid_edge("X0", "X1"))
    run_lpcmci(df, tau_max=1, knowledge=CausalKnowledge())


@pytest.mark.parametrize("method", ["add_forbidden_edge", "add_required_edge"])
def test_add_edge_is_deprecated(method):
    with pytest.warns(DeprecationWarning, match="removed in 0.31"):
        getattr(CausalKnowledge(), method)("X0", "X1", 1, 0)


def test_deprecation_names_the_exact_replacement():
    with pytest.warns(DeprecationWarning, match=r"forbid_edge\('X1', 'X0', lags=1\)"):
        CausalKnowledge().add_forbidden_edge("X0", "X1", 0, 1)  # backwards: swapped
    with pytest.warns(DeprecationWarning, match=r"require_edge\('X0', 'X1', lags=2\)"):
        CausalKnowledge().add_required_edge("X0", "X1", 3, 1)
    with pytest.warns(DeprecationWarning, match="no require_edge equivalent"):
        CausalKnowledge().add_required_edge("X0", "X1", 0, 1)


def test_cdnots_plus_is_checked_against_its_own_row(monkeypatch, df):
    from causalts import knowledge_support as ks
    from causalts import run_cdnots_plus
    from causalts.ci_tests import ParCorrGPU

    monkeypatch.setitem(ks.SUPPORTS, "CDNOTS+", ks.SUPPORTS["CDNOTS+"] - {"ancestor"})
    kn = CausalKnowledge().forbid_ancestor("X2", "X0")
    with pytest.raises(NotImplementedError, match="not supported by CDNOTS\\+"):
        run_cdnots_plus(df, ParCorrGPU(np.zeros((2, 2))), num_lags=1, knowledge=kn)


def test_docs_table_names_supporters_in_a_split_group(monkeypatch):
    from causalts import knowledge_support as ks

    monkeypatch.setitem(ks.SUPPORTS, "PCMCI+", ks.SUPPORTS["PCMCI+"] | {"ancestor"})
    row = [r for r in ks.support_table_markdown().splitlines() if "ancestor" in r][0]
    assert "| PCMCI+ |" in row


def test_make_knowledge_does_not_warn():
    from causalts.cedar.result import CedarResult

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        kn = CedarResult.make_knowledge(
            None, forbidden_edges=[("X0", "X1", 1)], required_edges=[("X2", "X1", 2, 1)]
        )
    assert kn.kinds() == {"edge"}
