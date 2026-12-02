# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lazy separating-set unions under ``skeleton_early_stop``.

With a deterministic CI test, every collider rule must read the same
separating-set union as the full search run with the same (frozen) ranking,
and so orient the same, however unfaithful the test is.
"""

import hashlib
import pickle

import numpy as np
import pytest

from causalts.cdnots.phase3_utils import cdnots_discovery
from causalts.cdnots.skeleton_discovery import (
    LazySepset,
    initialize_graph,
    skeleton_cnst,
    skeleton_discovery,
)
from causalts.cdnots.uc_sepset import uc_sepset
from causalts.synthetic_data.synthetic_datasets import load_dataset
from tests._dsep_oracle import DSepOracle


def _u(*parts):
    h = hashlib.blake2b(repr(parts).encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big") / 2.0**64


class _Table:
    """Deterministic, unfaithful CI table with graded statistics. With
    ``ordered`` the answer depends on the order of x and y too, as for an
    asymmetric test without a symmetric cache."""

    def __init__(self, seed, pi, ordered=False):
        self.seed, self.pi, self.ordered = seed, pi, ordered

    def __call__(self, x, y, S=None):
        x, y = int(x), int(y)
        xy = (x, y) if self.ordered else (min(x, y), max(x, y))
        k = xy + (tuple(sorted(int(s) for s in (S or ()))),)
        g = _u(self.seed, "stat", k)
        if _u(self.seed, "ind", k) < self.pi:
            return 1.0, 0.1 * g
        return 0.0, 0.2 + g


class _Noisy:
    """d-separation oracle whose answers flip with probability ``eps``,
    keyed on the query, with graded statistics."""

    def __init__(self, oracle, seed, eps):
        self.oracle, self.seed, self.eps = oracle, seed, eps

    def __call__(self, x, y, S=None):
        x, y = int(x), int(y)
        k = (min(x, y), max(x, y), tuple(sorted(int(s) for s in (S or ()))))
        ind = self.oracle(x, y, list(S or ()))[0] > 0.5
        if _u(self.seed, "flip", k) < self.eps:
            ind = not ind
        g = _u(self.seed, "stat", k)
        return (1.0, 0.1 * g) if ind else (0.0, 0.2 + g)


class _Batched:
    def __init__(self, inner):
        self.inner = inner

    def __call__(self, x, y, S=None):
        return self.inner(x, y, S)

    def batch_test(self, tests):
        return [self.inner(x, y, S) for x, y, S in tests]


def _skeleton(ci, n_inst, num_lags, mc, n_c=0, **kw):
    data = np.zeros((10, n_inst * (num_lags + 1)))
    cg = skeleton_cnst(
        initialize_graph(data), data, num_lags, include_C=n_c > 0, num_c_cols=n_c
    )
    return skeleton_discovery(
        cg,
        alpha=0.5,
        ci_test=ci,
        show_progress=False,
        num_lags=num_lags,
        max_combinations=mc,
        **kw,
    )


RULES = {
    "classic": {"contemp_collider_rule": None},
    "sepset": {"contemp_collider_rule": "majority", "majority_mode": "pc_sepset"},
    "default": {"contemp_collider_rule": "majority", "majority_mode": "pc"},
}


def _orient(cg, ci, num_lags, mc, rule):
    out = uc_sepset(
        cg,
        num_lags=num_lags,
        ci_test=ci,
        alpha=0.5,
        max_subsets_per_size=mc,
        **RULES[rule],
    )
    return out.G.graph.copy(), sorted(getattr(out, "ambiguous_triples", ()))


def _union(cg, x, y):
    entries = cg.sepset[x, y]
    return None if entries is None else {int(v) for e in entries for v in e}


def _assert_same(ref, es, ci, num_lags, mc):
    assert np.array_equal(ref.G.graph, es.G.graph)
    for rule in RULES:
        g_ref, a_ref = _orient(ref, ci, num_lags, mc, rule)
        g_es, a_es = _orient(es, ci, num_lags, mc, rule)
        assert np.array_equal(g_ref, g_es), rule
        assert a_ref == a_es, rule
    n = ref.G.num_vars
    for x in range(n):
        for y in range(n):
            assert _union(ref, x, y) == _union(es, x, y), (x, y)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("mc", [None, 2, 3])
def test_tables_all_rules_match_full_search(mc, batched):
    lazy_tests = 0
    for seed in range(25):
        for pi, ordered in ((0.1, False), (0.3, False), (0.2, True)):
            ci = _Table(seed, pi, ordered)
            ci = _Batched(ci) if batched else ci
            ref = _skeleton(ci, 4, 2, mc, _freeze_ranking=True)
            es = _skeleton(ci, 4, 2, mc, skeleton_early_stop=True)
            _assert_same(ref, es, ci, 2, mc)
            lazy_tests += es.sepset_completer.n_tests
    assert lazy_tests > 0


def _oracle_cases():
    out = []
    for name, md in (("ex1", None), ("ex2", None)):
        d = load_dataset(name, seed=0)
        out.append((name, d["ground_truth"], d["max_lag"], (), md))
    out.append(("ex1_c", load_dataset("ex1", seed=0)["ground_truth"], 3, (0, 2), None))
    return out


@pytest.mark.parametrize("case", _oracle_cases(), ids=lambda c: c[0])
@pytest.mark.parametrize("eps", [0.0, 0.1])
def test_oracle_and_noisy_oracle_all_rules_match(case, eps):
    _, links, num_lags, cc, md = case
    oracle = DSepOracle(links, num_lags, c_children=cc)
    for seed in range(3 if eps else 1):
        ci = _Noisy(oracle, seed, eps)
        for mc in (None, 3):
            kw = dict(n_c=oracle.n_c, max_degree=md)
            ref = _skeleton(ci, oracle.n_inst, num_lags, mc, _freeze_ranking=True, **kw)
            es = _skeleton(
                ci, oracle.n_inst, num_lags, mc, skeleton_early_stop=True, **kw
            )
            _assert_same(ref, es, ci, num_lags, mc)


def test_default_rule_completes_only_when_a_cap_binds():
    """Uncapped, the majority vote's subsets do not depend on the order, so
    the default rule runs no completion test; under a cap it may."""
    _, links, num_lags, cc, md = _oracle_cases()[1]
    oracle = DSepOracle(links, num_lags, c_children=cc)
    es = _skeleton(oracle, oracle.n_inst, num_lags, None, skeleton_early_stop=True)
    assert any(
        isinstance(e, LazySepset)
        for row in es.sepset
        for entries in row
        if entries is not None
        for e in entries
    )
    _orient(es, oracle, num_lags, None, "default")
    assert es.sepset_completer.n_tests == 0


def test_lazy_entry_contains_stops_early_and_resumes():
    """``v in entry`` stops at the first set holding v; iterating resumes."""
    calls = []

    def ci(x, y, S):
        calls.append(tuple(S))
        if {x, y} == {0, 1} and len(S) == 1:
            return 0.9, 0.0
        return 0.0, 1.0

    cg = skeleton_discovery(
        initialize_graph(np.zeros((10, 5))),
        alpha=0.05,
        ci_test=ci,
        show_progress=False,
        max_combinations=None,
        skeleton_early_stop=True,
    )
    (entry,) = [e for e in cg.sepset[0, 1] if isinstance(e, LazySepset)]
    assert entry.known() == {2}
    n0 = len(calls)
    assert 3 in entry
    assert entry.known() == {2, 3} and not entry.complete
    assert len(calls) == n0 + 1
    assert set(entry) == {2, 3, 4}
    assert entry.complete


def test_off_records_no_lazy_entries():
    ci = _Table(0, 0.3)
    cg = _skeleton(ci, 4, 2, 3)
    assert not hasattr(cg, "sepset_completer")
    for row in cg.sepset:
        for entries in row:
            for e in entries or ():
                assert isinstance(e, tuple)


def test_run_cdnots_releases_the_ci_test():
    name = "ex1"
    d = load_dataset(name, seed=0)
    oracle = DSepOracle(d["ground_truth"], d["max_lag"])
    res = cdnots_discovery(
        d["df"],
        oracle,
        num_lags=d["max_lag"],
        include_C=False,
        max_combinations=None,
        contemp_collider_rule=None,
        skeleton_early_stop=True,
        show_progress=False,
    )
    g = res[0].graph
    assert getattr(g, "sepset_completer", None) is None
    # released lazy entries become the plain tuples skeleton_early_stop=False stores
    for cell in g.sepset.flat:
        for e in cell or []:
            assert isinstance(e, tuple)
    pickle.dumps(g.sepset)
