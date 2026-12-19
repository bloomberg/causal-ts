# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Early stopping in the CDNOTS skeleton.

Under a d-separation oracle with ``max_combinations=None`` it must leave the
skeleton and the collider decisions unchanged while running fewer CI tests.
"""

import hashlib

import numpy as np
import pytest

from causalts.cdnots.phase3_utils import run_cdnots
from causalts.cdnots.skeleton_discovery import (
    initialize_graph,
    skeleton_cnst,
    skeleton_discovery,
)
from causalts.cdnots.uc_sepset import uc_sepset
from causalts.synthetic_data.synthetic_datasets import load_dataset
from tests._dsep_oracle import DSepOracle, random_links

MODES = {
    "off": {},
    "es": {"skeleton_early_stop": True},
}


class _Batched:
    """Oracle with a ``batch_test`` method, to drive the batched path."""

    def __init__(self, oracle):
        self.oracle = oracle
        self.batches = []

    def __call__(self, x, y, S):
        return self.oracle(x, y, S)

    def batch_test(self, tests):
        self.batches.append(len(tests))
        return [self.oracle(x, y, S) for x, y, S in tests]


def _cases():
    """(id, links, num_lags, C children, max_degree). The oracle's window
    marginal is dense (latent history), so ex3 and the random graphs get a
    depth cap to keep the suite fast; a cap on depth applies to every mode
    alike."""
    out = []
    for name, md in (("ex1", None), ("ex2", None), ("ex3", 2)):
        d = load_dataset(name, seed=0)
        out.append((name, d["ground_truth"], d["max_lag"], (), md))
    out.append(("ex1_c", load_dataset("ex1", seed=0)["ground_truth"], 3, (0, 2), None))
    rng = np.random.default_rng(7)
    for i in range(4):
        links = random_links(5, 2, rng, p_lag=0.1)
        out.append((f"rand{i}", links, 2, (1,) if i % 2 else (), 3))
    return out


CASES = _cases()


def _skeleton(links, num_lags, c_children, md=None, batched=False, mc=None, **kw):
    oracle = DSepOracle(links, num_lags, c_children=c_children)
    n_inst = oracle.n_inst
    data = np.zeros((10, n_inst * (num_lags + 1)))
    cg = skeleton_cnst(
        initialize_graph(data),
        data,
        num_lags,
        include_C=bool(c_children),
        num_c_cols=oracle.n_c,
    )
    ci = _Batched(oracle) if batched else oracle
    cg = skeleton_discovery(
        cg,
        alpha=0.5,
        ci_test=ci,
        show_progress=False,
        num_lags=num_lags,
        max_combinations=mc,
        max_degree=md,
        **kw,
    )
    return cg, oracle, ci


def _adjacency(cg):
    return cg.G.graph != 0


def _colliders(cg, num_lags):
    out = uc_sepset(cg, num_lags=num_lags, contemp_collider_rule=None)
    return out.G.graph.copy()


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_oracle_skeleton_and_colliders_identical(case, batched):
    _, links, num_lags, cc, md = case
    runs = {
        m: _skeleton(links, num_lags, cc, md, batched=batched, **kw)
        for m, kw in MODES.items()
    }
    base_cg = runs["off"][0]
    n_off = base_cg.skeleton_stats["n_tests"]
    for m, (cg, oracle, _) in runs.items():
        assert np.array_equal(_adjacency(cg), _adjacency(base_cg)), m
        # The classic rule reads cg.sepset: identical under faithfulness, as a
        # middle node is in every separating set of the pair or in none.
        assert np.array_equal(
            _colliders(cg, num_lags), _colliders(base_cg, num_lags)
        ), m
        if m != "off":
            assert cg.skeleton_stats["n_tests"] < n_off, m


@pytest.mark.parametrize("case", CASES[:3], ids=[c[0] for c in CASES[:3]])
def test_oracle_run_cdnots_identical(case):
    """Full CDNOTS (majority collider vote, Meek, C-node step) on the oracle."""
    name, links, num_lags, cc, md = case
    df = load_dataset(name, seed=0)["df"]
    marks = {}
    for m, kw in MODES.items():
        res = run_cdnots(
            df,
            DSepOracle(links, num_lags, c_children=cc),
            num_lags=num_lags,
            include_C=bool(cc),
            max_combinations=None,
            max_degree=md,
            **kw,
        )
        marks[m] = np.asarray(res.to_marks())
    for m in MODES:
        assert np.array_equal(marks[m], marks["off"]), m


@pytest.mark.parametrize("chunk", [1, None])
def test_batched_matches_sequential(chunk, monkeypatch):
    import causalts.cdnots.skeleton_discovery as sd

    if chunk is not None:
        # one batch_test call per pair, as before level-wide chunks
        monkeypatch.setattr(sd, "_BATCH_CHUNK", chunk)
    _, links, num_lags, cc, md = CASES[1]
    for kw in MODES.values():
        seq = _skeleton(links, num_lags, cc, md, **kw)[0]
        bat, _, ci = _skeleton(links, num_lags, cc, md, batched=True, **kw)
        assert np.array_equal(seq.G.graph, bat.G.graph)
        if kw.get("skeleton_early_stop"):
            # The reverse visits of separated lag-0 pairs are skipped, so
            # never more tests than off, and with one batch per pair never
            # more batches. (Chunked, early stop sends a chunk early before
            # a reverse visit, so it can make more, smaller calls.)
            off_batches = _skeleton(links, num_lags, cc, md, batched=True)[2].batches
            assert sum(ci.batches) <= sum(off_batches)
            if chunk == 1:
                assert len(ci.batches) <= len(off_batches)


def test_recorded_sepset_separates():
    _, links, num_lags, cc, md = CASES[1]
    cg, oracle, _ = _skeleton(links, num_lags, cc, md, skeleton_early_stop=True)
    adj = _adjacency(cg)
    n = cg.G.num_vars
    checked = 0
    for x in range(oracle.n_inst):
        for y in range(n):
            if x == y or adj[x, y] or cg.sepset[x, y] is None:
                continue
            found = [S for S in cg.sepset[x, y] if isinstance(S, tuple) and S]
            for S in found:
                assert oracle(x, y, list(S))[0] == 1.0
                checked += 1
    assert checked


def test_cap_identical_under_oracle_with_batched_path():
    """In the batched path, neighbour ordering for a depth is fixed before its
    tests, so a cap does not break the identity either."""
    _, links, num_lags, cc, md = CASES[2]
    base = _skeleton(links, num_lags, cc, md, batched=True, mc=5)[0]
    for kw in list(MODES.values())[1:]:
        cg = _skeleton(links, num_lags, cc, md, batched=True, mc=5, **kw)[0]
        assert np.array_equal(_adjacency(cg), _adjacency(base))


def test_default_is_off():
    _, links, num_lags, cc, md = CASES[0]
    a = _skeleton(links, num_lags, cc, md)[0]
    b = _skeleton(links, num_lags, cc, md, skeleton_early_stop=False)[0]
    assert a.skeleton_stats == b.skeleton_stats


def test_lazy_union_keeps_the_classic_rule_with_unfaithful_tests():
    """With real (unfaithful) tests the first separating set is not the union.

    Lag-0 nodes 0..3, all adjacent but 0 - 2. The test says 0 and 2 are
    dependent marginally but independent given {1} and given {3}, which no
    faithful distribution does. Off records {1} u {3}, so neither triple is a
    collider. skeleton_early_stop stops at {1} (tested first); its lazy entry finishes
    the scan when the rule asks whether 3 separates, so the triples agree.
    Recording only the first set (``_lazy_sepsets=False``) makes 0 - 3 - 2 a
    collider.
    """

    def ci(x, y, S):
        if {x, y} == {0, 2} and len(S) == 1:
            return 0.9, 0.0
        return 0.0, 1.0

    cg0 = initialize_graph(np.zeros((10, 4)))
    out = {}
    for name, kw in (
        ("off", {}),
        ("lazy", {"skeleton_early_stop": True}),
        ("first", {"skeleton_early_stop": True, "_lazy_sepsets": False}),
    ):
        cg = skeleton_discovery(
            cg0,
            alpha=0.05,
            ci_test=ci,
            show_progress=False,
            max_combinations=None,
            **kw,
        )
        assert not cg.G.is_adjacent_to(cg.G.nodes[0], cg.G.nodes[2])
        out[name] = _colliders(cg, 0)
    off, lazy, first = out["off"], out["lazy"], out["first"]
    assert np.all(off[off != 0] == -1)
    assert np.array_equal(lazy, off)
    # First set only: 0 -> 3 <- 2 (graph[j, i] = 1 is i -> j).
    assert first[3, 0] == 1 and first[0, 3] == -1
    assert first[3, 2] == 1 and first[2, 3] == -1


class _Table:
    """Arbitrary deterministic CI table with graded statistics: each unordered
    query is independent with probability ``pi``, keyed on the query, so all
    runs see the same answers. No distribution behind it."""

    def __init__(self, seed, pi):
        self.seed, self.pi = seed, pi

    def _u(self, *parts):
        h = hashlib.blake2b(repr((self.seed,) + parts).encode(), digest_size=8)
        return int.from_bytes(h.digest(), "big") / 2.0**64

    def __call__(self, x, y, S=None):
        k = (min(x, y), max(x, y), tuple(sorted(int(s) for s in (S or ()))))
        g = self._u("stat", k)
        return (1.0, 0.1 * g) if self._u("ind", k) < self.pi else (0.0, 0.2 + g)


def _table_skeleton(seed, pi, mc, **kw):
    data = np.zeros((10, 4 * 3))
    cg = skeleton_cnst(initialize_graph(data), data, 2, include_C=False)
    return skeleton_discovery(
        cg,
        alpha=0.5,
        ci_test=_Table(seed, pi),
        show_progress=False,
        num_lags=2,
        max_combinations=mc,
        **kw,
    )


@pytest.mark.parametrize("mc", [None, 3, 5])
def test_frozen_ranking_makes_capped_skeleton_invariant(mc):
    """Sequential path with a cap and graded statistics: skeleton_early_stop freezes the
    neighbour ranking per depth, so its skeleton equals off run with a frozen
    ranking for any deterministic table, however unfaithful."""
    for seed in range(60):
        for pi in (0.05, 0.2):
            ref = _table_skeleton(seed, pi, mc, _freeze_ranking=True)
            es = _table_skeleton(seed, pi, mc, skeleton_early_stop=True)
            assert np.array_equal(_adjacency(es), _adjacency(ref)), (seed, pi)


def test_off_keeps_mid_depth_ranking_by_default():
    """skeleton_early_stop=False must not change: the ranking stays live within a
    depth unless _freeze_ranking is set (it differs on some table)."""
    differs = 0
    for seed in range(60):
        a = _table_skeleton(seed, 0.2, 3)
        b = _table_skeleton(seed, 0.2, 3, _freeze_ranking=False)
        c = _table_skeleton(seed, 0.2, 3, _freeze_ranking=True)
        assert np.array_equal(a.G.graph, b.G.graph)
        assert a.skeleton_stats == b.skeleton_stats
        differs += not np.array_equal(a.G.graph, c.G.graph)
    assert differs > 0


class _BatchedTable(_Table):
    """``_Table`` with ``batch_test``, to drive the batched path."""

    def batch_test(self, tests):
        return [self(x, y, S) for x, y, S in tests]


@pytest.mark.parametrize("mc", [3, 5])
def test_batched_first_set_mode_keeps_lazy_ranking(mc):
    """Batched path with a cap: recording only the first separating set
    (``_lazy_sepsets=False``) must still feed every computed result's strength
    into the next depth's ranking, so its skeleton equals the lazy mode's; only
    the recorded separating sets may differ."""
    for seed in range(60):
        for pi in (0.05, 0.2):
            data = np.zeros((10, 4 * 3))
            out = []
            for lazy in (True, False):
                cg = skeleton_cnst(initialize_graph(data), data, 2, include_C=False)
                cg = skeleton_discovery(
                    cg,
                    alpha=0.5,
                    ci_test=_BatchedTable(seed, pi),
                    show_progress=False,
                    num_lags=2,
                    max_combinations=mc,
                    skeleton_early_stop=True,
                    _lazy_sepsets=lazy,
                )
                out.append(_adjacency(cg))
            assert np.array_equal(out[0], out[1]), (seed, pi)


def test_n_tests_includes_lazy_tests_after_release():
    """run_cdnots(skeleton_early_stop=True) must report every CI test run, including
    those a lazy separating set ran when the collider step read it."""
    from causalts.ci_tests.gcm import GCM

    d = load_dataset("ex1", seed=0)
    df = d["df"]
    r = run_cdnots(
        df,
        GCM(np.asarray(df)),
        num_lags=d["max_lag"],
        skeleton_early_stop=True,
        collider_search="sepset",
        show_progress=False,
    )
    st = r.graph.skeleton_stats
    assert st["n_tests"] == st["n_tests_skeleton"] + st["n_tests_lazy"]
    assert st["n_tests_lazy"] > 0


class _GradedTable(_Table):
    """``_Table`` whose independent answers have graded p-values in (.5, 1),
    so a lag copy's max p depends on which of its sets were tested."""

    def __call__(self, x, y, S=None):
        k = (min(x, y), max(x, y), tuple(sorted(int(s) for s in (S or ()))))
        g = self._u("stat", k)
        if self._u("ind", k) < self.pi:
            return 0.5 + 0.49 * self._u("p", k), 0.1 * g
        return 0.0, 0.2 + g


@pytest.mark.parametrize("batched", [False, True])
def test_any_groups_veto_unchanged_by_early_stop(batched):
    """Uncapped, a "require any" veto keeps the copy with the smallest max p.
    skeleton_early_stop must search group copies fully, or a skipped test could lower a
    copy's max p and change which copy survives (and so the skeleton)."""
    from causalts.cdnots.lag_groups import AnyLagGroups

    class _B(_GradedTable):
        def batch_test(self, tests):
            return [self(x, y, S) for x, y, S in tests]

    names = ["X0", "X1", "X2", "X3"]
    groups = {(0, 1): [1, 2], (2, 3): [1, 2], (3, 0): [1, 2]}
    for seed in range(60):
        for pi in (0.2, 0.4):
            adj = []
            for es in (False, True):
                data = np.zeros((10, 4 * 3))
                cg = skeleton_cnst(initialize_graph(data), data, 2, include_C=False)
                cg = skeleton_discovery(
                    cg,
                    alpha=0.5,
                    ci_test=(_B if batched else _GradedTable)(seed, pi),
                    show_progress=False,
                    num_lags=2,
                    max_combinations=None,
                    skeleton_early_stop=es,
                    any_groups=AnyLagGroups(groups, 4, names, [0, 1, 2]),
                )
                adj.append(_adjacency(cg))
            assert np.array_equal(adj[0], adj[1]), (seed, pi)


@pytest.mark.parametrize("batched", [False, True])
def test_no_lazy_entries_for_depth0_removals(batched):
    """Pairs separated at depth 0 get no LazySepset: the deferred tests could
    only re-test the empty set, which adds no node to the union."""
    from causalts.cdnots.skeleton_discovery import LazySepset

    def ci(x, y, S):
        return (0.9, 0.0) if len(S) == 0 else (0.0, 1.0)

    class _B:
        def __call__(self, x, y, S):
            return ci(x, y, S)

        def batch_test(self, tests):
            return [ci(x, y, S) for x, y, S in tests]

    data = np.zeros((10, 4 * 3))
    cg = skeleton_cnst(initialize_graph(data), data, 2, include_C=False)
    cg = skeleton_discovery(
        cg,
        alpha=0.05,
        ci_test=_B() if batched else ci,
        show_progress=False,
        num_lags=2,
        max_combinations=None,
        skeleton_early_stop=True,
    )
    cells = [c for c in cg.sepset.ravel() if isinstance(c, list)]
    assert cells and not any(isinstance(e, LazySepset) for c in cells for e in c)
