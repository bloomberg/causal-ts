# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""ExactPairKnowledge: set lookups give the regex answers of the
``BackgroundKnowledge`` it extends (copied from causal-learn)."""

import copy
import time

import numpy as np
import pandas as pd
import pytest

from causalts._graph.BackgroundKnowledge import BackgroundKnowledge
from causalts._graph.GraphNode import GraphNode
from causalts.cdnots import exact_knowledge
from causalts.cdnots.ancestral import CausalKnowledge
from causalts.cdnots.exact_knowledge import ExactPairKnowledge
from causalts.cdnots.phase3_utils import run_cdnots
from causalts.ci_tests.parcorr_gpu import ParCorrGPU


def _random_knowledge(rng, names, num_lags):
    kn = CausalKnowledge()
    d = len(names)
    for _ in range(int(rng.integers(1, 6))):
        c, e = rng.choice(d, 2, replace=False)
        lags = sorted(
            {int(x) for x in rng.integers(0, num_lags + 1, rng.integers(1, 3))}
        )
        kn.forbid_edge(names[c], names[e], lags=lags)
    for _ in range(int(rng.integers(0, 3))):
        c, e = rng.choice(d, 2, replace=False)
        kn.require_edge(names[c], names[e], lags=int(rng.integers(1, num_lags + 1)))
    if rng.random() < 0.7:
        lags = sorted(
            {int(x) for x in rng.integers(1, num_lags + 1, rng.integers(1, 3))}
        )
        kn.allowed_lags(lags)
    if rng.random() < 0.5:
        kn.exogenous(names[int(rng.integers(d))])
    return kn


def _answers(bk, nodes):
    return [
        (bk.is_forbidden(a, b), bk.is_required(a, b))
        for a in nodes
        for b in nodes
        if a is not b
    ]


@pytest.mark.parametrize("seed", range(12))
def test_set_lookups_match_the_regex_rules(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    d, num_lags = int(rng.integers(2, 5)), int(rng.integers(1, 4))
    names = [f"V{i}" for i in range(d)]
    for _ in range(20):  # a spec that compiles (random ones can conflict)
        kn = _random_knowledge(rng, names, num_lags)
        try:
            new = kn.to_background_knowledge(names, num_lags, include_C=False)
            break
        except (ValueError, NotImplementedError):
            continue
    else:
        pytest.skip("no consistent random spec")
    with monkeypatch.context() as m:
        m.setattr(exact_knowledge, "ExactPairKnowledge", BackgroundKnowledge)
        old = kn.to_background_knowledge(names, num_lags, include_C=False)
    assert type(new) is ExactPairKnowledge and type(old) is BackgroundKnowledge
    # the same rules as causal-learn stores them, for code that reads them
    assert new.forbidden_pattern_rules_specs == old.forbidden_pattern_rules_specs
    assert new.required_pattern_rules_specs == old.required_pattern_rules_specs
    nodes = [GraphNode(f"X{i}") for i in range(d * (num_lags + 1))]
    # rules the parent keeps: a real regex, a node rule and tiers
    for bk in (new, old):
        bk.add_forbidden_by_pattern("^X1[0-9]*$", "^X0$")
        bk.add_required_by_node(nodes[-1], nodes[0])
        bk.add_node_to_tier(nodes[0], 1)
        bk.add_node_to_tier(nodes[1], 0)
    assert _answers(new, nodes) == _answers(old, nodes)
    # rules added later (CDNOTS's quantifier="any" pinning) and removed
    for bk in (new, old):
        bk.add_required_by_pattern("^X0$", "^X1$")
        bk.remove_forbidden_by_pattern("^X1[0-9]*$", "^X0$")
    assert _answers(new, nodes) == _answers(old, nodes)
    assert new.forbidden_pattern_rules_specs == old.forbidden_pattern_rules_specs
    assert new.required_pattern_rules_specs == old.required_pattern_rules_specs
    dup = copy.deepcopy(new)
    assert _answers(dup, nodes) == _answers(new, nodes)
    # a caller merging rules into the spec sets directly (in place or by
    # replacing the set) is seen by the lookups too
    for bk in (new, old):
        bk.forbidden_pattern_rules_specs |= {("^X0$", "^X1$")}
        bk.required_pattern_rules_specs = set(bk.required_pattern_rules_specs) | {
            ("^X1$", "^X0$")
        }
    assert _answers(new, nodes) == _answers(old, nodes)
    dup.remove_forbidden_by_pattern(*next(iter(dup.forbidden_pattern_rules_specs)))
    assert dup.forbidden_pattern_rules_specs != new.forbidden_pattern_rules_specs


def test_large_allowed_lags_knowledge_looks_up_fast():
    # d=50, max_lag=10, allowed_lags=[1, 5, 10]: ~34k exact rules, which
    # causal-learn scanned (two regexes each) on every lookup
    names = [f"V{i}" for i in range(50)]
    bk = CausalKnowledge().allowed_lags([1, 5, 10]).to_background_knowledge(names, 10)
    assert len(bk.forbidden_pattern_rules_specs) > 30000
    nodes = [GraphNode(f"X{i}") for i in range(50 * 11)]
    rng = np.random.default_rng(0)
    pairs = [(nodes[i], nodes[j]) for i, j in rng.integers(0, len(nodes), (20000, 2))]
    t0 = time.perf_counter()
    hits = sum(bk.is_forbidden(a, b) for a, b in pairs)
    elapsed = time.perf_counter() - t0
    assert hits > 0
    # set lookups take well under 0.1 s here; the regex scan took minutes
    assert elapsed < 5.0, elapsed


def test_non_node_arguments_still_raise():
    bk = ExactPairKnowledge(forbidden={("X0", "X1")})
    with pytest.raises(TypeError):
        bk.is_forbidden("X0", "X1")


def test_discovery_is_unchanged(monkeypatch):
    rng = np.random.default_rng(1)
    T, d = 600, 4
    x = rng.standard_normal((T, d))
    for t in range(3, T):
        x[t] += 0.4 * x[t - 1]
        x[t, 1] += 0.6 * x[t - 1, 0]
        x[t, 2] += 0.6 * x[t - 3, 1]
        x[t, 3] += 0.5 * x[t, 2]
    df = pd.DataFrame(x, columns=[f"V{i}" for i in range(d)])
    kn = CausalKnowledge().forbid_edge("V3", "V2", lags=0).exogenous("V0")

    def run():
        return run_cdnots(
            df,
            ParCorrGPU(np.zeros((2, 2)), device="cpu"),
            num_lags=3,
            allowed_lags=[1, 3],
            knowledge=kn,
            include_C=True,
            show_progress=False,
            return_pvals=True,
        )

    new = run()
    with monkeypatch.context() as m:
        m.setattr(exact_knowledge, "ExactPairKnowledge", BackgroundKnowledge)
        old = run()
    np.testing.assert_array_equal(new.cg_tig, old.cg_tig)
    np.testing.assert_array_equal(new.pvalue_matrix, old.pvalue_matrix)
    assert new.cg_tig[1, 2, 3] == 1 and new.cg_tig[0, 1, 1] == 1
