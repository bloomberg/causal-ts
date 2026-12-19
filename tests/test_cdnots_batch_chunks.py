# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Level-wide batch chunks in the CDNOTS skeleton, the cheaper graph copy and
ParCorr's inline cache keys must not change any result."""

import copy
import hashlib
from collections.abc import Iterable

import numpy as np
import pytest

import causalts.cdnots.skeleton_discovery as sd
from causalts.cdnots._graph_copy import copy_graph
from causalts.cdnots.skeleton_discovery import (
    LazySepset,
    initialize_graph,
    release_sepsets,
    skeleton_cnst,
    skeleton_discovery,
)
from causalts.ci_tests.parcorr import ParCorr


def _u(*parts):
    h = hashlib.blake2b(repr(parts).encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big") / 2.0**64


class _Table:
    """Deterministic, unfaithful batched CI test with graded statistics;
    counts its batch_test calls. Each answer is a pure function of its query,
    so it may certify batch-composition invariance."""

    batch_composition_invariant = True

    def __init__(self, seed, pi):
        self.seed, self.pi, self.calls = seed, pi, 0

    def __call__(self, x, y, S=None):
        k = (min(int(x), int(y)), max(int(x), int(y)))
        k += (tuple(sorted(int(s) for s in (S or ()))),)
        g = _u(self.seed, "stat", k)
        if _u(self.seed, "ind", k) < self.pi:
            return 1.0, 0.1 * g
        return 0.0, 0.2 + g

    def batch_test(self, tests):
        self.calls += 1
        return [self(x, y, S) for x, y, S in tests]


def _canon_sepset(cg):
    out = []
    for cell in cg.sepset.ravel():
        if cell is None:
            out.append(None)
            continue
        out.append(
            [
                ("lazy", sorted(e.known())) if isinstance(e, LazySepset) else tuple(e)
                for e in cell
            ]
        )
    return out


def _run(seed, pi, mc, chunk, monkeypatch, **kw):
    monkeypatch.setattr(sd, "_BATCH_CHUNK", chunk)
    n_inst, num_lags = 7, 1
    data = np.zeros((10, n_inst * (num_lags + 1)))
    cg = skeleton_cnst(initialize_graph(data), data, num_lags, include_C=False)
    ci = _Table(seed, pi)
    cg, pvals = skeleton_discovery(
        cg,
        alpha=0.5,
        ci_test=ci,
        show_progress=False,
        num_lags=num_lags,
        max_combinations=mc,
        return_pvals=True,
        **kw,
    )
    stats = dict(cg.skeleton_stats)
    sep_lazy = _canon_sepset(cg)
    release_sepsets(cg)
    return dict(
        graph=cg.G.graph.copy(),
        sepset=sep_lazy,
        sepset_released=_canon_sepset(cg),
        pvals=pvals,
        stats=stats,
        calls=ci.calls,
    )


MODES = {
    "full": {},
    "early_stop_lazy": {"skeleton_early_stop": True},
    "early_stop_eager": {"skeleton_early_stop": True, "_lazy_sepsets": False},
    "early_stop_eager_live_rank": {
        "skeleton_early_stop": True,
        "_lazy_sepsets": False,
        "_freeze_ranking": False,
    },
    "early_stop_lazy_live_rank": {
        "skeleton_early_stop": True,
        "_freeze_ranking": False,
    },
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("mc", [None, 2, 20])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chunked_batches_match_one_call_per_pair(mode, mc, seed, monkeypatch):
    # chunk 1 flushes after every pair: one batch_test call per pair, as before
    ref = _run(seed, 0.3, mc, 1, monkeypatch, **MODES[mode])
    for chunk in (5, 64, 10**9):
        out = _run(seed, 0.3, mc, chunk, monkeypatch, **MODES[mode])
        assert np.array_equal(out["graph"], ref["graph"])
        assert out["sepset"] == ref["sepset"]
        assert out["sepset_released"] == ref["sepset_released"]
        assert out["pvals"] == ref["pvals"]
        assert out["stats"] == ref["stats"]
        if mode == "full":
            assert out["calls"] < ref["calls"]


def _graph_with_sepsets():
    data = np.zeros((10, 6))
    cg = initialize_graph(data)
    a = [(np.int64(1), np.int64(2)), ()]
    cg.sepset[0, 3] = a
    cg.sepset[3, 0] = a  # one list shared by two cells
    cg.sepset[1, 4] = [(2,), [5, 6]]  # a mutable entry is deep-copied
    lazy = LazySepset(None, [], 1, None, found=(3,))
    cg.sepset[2, 5] = [lazy]
    cg.extra = {"k": [1, 2]}
    return cg, lazy


def test_copy_graph_matches_deepcopy():
    cg, lazy = _graph_with_sepsets()
    c = copy_graph(cg)
    d = copy.deepcopy(cg)
    assert np.array_equal(c.G.graph, d.G.graph)
    assert _canon_sepset(c) == _canon_sepset(d)
    assert c.extra == d.extra and c.extra is not cg.extra
    # lists are new, and sharing between cells is kept, as deepcopy does
    assert c.sepset[0, 3] is not cg.sepset[0, 3]
    assert c.sepset[0, 3] is c.sepset[3, 0]
    c.sepset[0, 3].append((4,))
    assert cg.sepset[0, 3] == [(np.int64(1), np.int64(2)), ()]
    # mutable entries are deep copies; LazySepset is shared (its __deepcopy__)
    assert c.sepset[1, 4][1] == [5, 6] and c.sepset[1, 4][1] is not cg.sepset[1, 4][1]
    assert c.sepset[2, 5][0] is lazy
    # the node objects stay consistent with the copied node_map
    assert all(c.G.node_map[n] == i for i, n in enumerate(c.G.nodes))


def _orig_key(X, Y, Z):
    if Z is None:
        Z = []
    x = int(X) if not isinstance(X, Iterable) else tuple(sorted(int(i) for i in X))
    y = int(Y) if not isinstance(Y, Iterable) else tuple(sorted(int(i) for i in Y))
    z = tuple(sorted(int(i) for i in Z))
    lo, hi = (min(x, y), max(x, y)) if isinstance(x, int) else tuple(sorted([x, y]))
    return f"{lo}_{hi}_{z}"


def test_parcorr_cache_key_unchanged():
    rng = np.random.default_rng(0)
    types = [int, np.int64, np.int32, np.intp, np.uint32]
    for _ in range(2000):
        tx, ty, tz = (types[i] for i in rng.integers(0, len(types), 3))
        X, Y = tx(rng.integers(0, 300)), ty(rng.integers(0, 300))
        zs = [tz(v) for v in rng.integers(0, 300, int(rng.integers(0, 6)))]
        for Z in (zs, tuple(zs), np.array(zs, dtype=np.int64), None):
            assert ParCorr._get_array_hash(None, X, Y, Z) == _orig_key(X, Y, Z)
    for X, Y, Z in [((1, 3), (2,), [4]), (True, 2, [0])]:
        assert ParCorr._get_array_hash(None, X, Y, Z) == _orig_key(X, Y, Z)


_SENTINEL = (0.777, 0.123)


def _override_cases():
    base = ParCorr._get_array_hash

    def prefixed(self, X, Y, Z):
        return "k" + base(self, X, Y, Z)

    class Sub(ParCorr):
        _get_array_hash = prefixed

    class Inherit(ParCorr):
        pass

    class Wrapped(ParCorr):
        def __getattribute__(self, name):
            if name == "_get_array_hash":
                return lambda X, Y, Z: "k" + base(self, X, Y, Z)
            return object.__getattribute__(self, name)

    def make(cls):
        rng = np.random.default_rng(1)
        return cls(data=rng.standard_normal((200, 4)), backend="numpy", device="cpu")

    def instance_override():
        ci = make(ParCorr)
        ci._get_array_hash = lambda X, Y, Z: "k" + base(ci, X, Y, Z)
        return ci

    return {
        "subclass": (lambda: make(Sub), True, None),
        "inherited": (lambda: make(Inherit), False, None),
        "instance": (instance_override, True, None),
        "base_patch": (lambda: make(ParCorr), True, prefixed),
        "getattribute": (lambda: make(Wrapped), True, None),
    }


@pytest.mark.parametrize("case", list(_override_cases()))
def test_parcorr_batch_keys_follow_every_override(case, monkeypatch):
    make, overridden, patch = _override_cases()[case]
    if patch is not None:
        monkeypatch.setattr(ParCorr, "_get_array_hash", patch)
    ci = make()
    # A stale entry under the base key: visible only if the override is bypassed.
    ci.pvalue_cache[(f"{ci.method}-0_1_(2,)", ci.param_hash)] = _SENTINEL
    got = ci.batch_test([(0, 1, [2]), (1, 0, [2]), (2, 3, [])])
    if overridden:
        assert got[0] != _SENTINEL and got[1] == got[0]
        assert got[0] == ci(0, 1, [2])  # the scalar path agrees
        keys = {k[0] for k in ci.pvalue_cache if k[0] != f"{ci.method}-0_1_(2,)"}
        assert keys == {f"{ci.method}-k0_1_(2,)", f"{ci.method}-k2_3_()"}
    else:
        assert got[0] == got[1] == _SENTINEL  # same key as the base, so a hit


# ----------------------------------------------------------------------------
# Copy semantics on real graphs: a skeleton with lazy and plain separating sets
# and the graphs the later phases copy.


def _real_graph(lazy=True):
    """A skeleton graph whose sepsets hold tuples and (with ``lazy``)
    LazySepset entries, plus a few extra attributes later phases add."""
    n_inst, num_lags = 6, 1
    data = np.zeros((10, n_inst * (num_lags + 1)))
    cg = skeleton_cnst(initialize_graph(data), data, num_lags, include_C=False)
    cg = skeleton_discovery(
        cg,
        alpha=0.5,
        ci_test=_Table(3, 0.35),
        show_progress=False,
        num_lags=num_lags,
        max_combinations=2,
        skeleton_early_stop=lazy,
    )
    cg.G.ambiguous_triples.append((cg.G.nodes[0], cg.G.nodes[1], cg.G.nodes[2]))
    cg.conflict_edges = {(0, 1)}
    cg.definite_UC.append((0, 1, 2))
    return cg


_SHARED_BY_DESIGN = ("LazySepset", "_SepsetCompleter", "_Table")


def _mutables(obj, seen=None, out=None):
    """id -> object for every mutable object reachable from ``obj`` (lists,
    dicts, sets, arrays, instances), skipping what deepcopy shares by design."""
    seen = set() if seen is None else seen
    out = {} if out is None else out
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    name = type(obj).__name__
    if name in _SHARED_BY_DESIGN or isinstance(obj, (str, bytes, int, float, type)):
        return out
    if isinstance(obj, np.generic) or callable(obj) and not hasattr(obj, "__dict__"):
        return out
    if isinstance(obj, (list, dict, set, np.ndarray)) or hasattr(obj, "__dict__"):
        out[id(obj)] = obj
    if isinstance(obj, dict):
        children = list(obj.keys()) + list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        children = list(obj)
    elif isinstance(obj, np.ndarray):
        children = list(obj.ravel()) if obj.dtype == object else []
    elif hasattr(obj, "__dict__"):
        children = list(vars(obj).values())
    else:
        children = []
    for c in children:
        _mutables(c, seen, out)
    return out


def _snapshot(cg):
    return (
        cg.G.graph.copy(),
        _canon_sepset(cg),
        [tuple(map(str, t)) for t in cg.G.ambiguous_triples],
        set(cg.conflict_edges),
        list(cg.definite_UC),
        [str(n) for n in cg.G.nodes],
        {str(k): v for k, v in cg.G.node_map.items()},
    )


def _same(a, b):
    return np.array_equal(a[0], b[0]) and a[1:] == b[1:]


def _mutate(cg):
    """Change every kind of mutable state a later phase touches."""
    cg.G.graph[0, 1] = 7
    for cell in cg.sepset.ravel():
        if isinstance(cell, list):
            cell.append((99,))
    cg.sepset[0, 0] = [("new",)]
    cg.G.ambiguous_triples.clear()
    cg.conflict_edges.add((5, 6))
    cg.definite_UC.append((9, 9, 9))
    cg.G.nodes[0].set_name("renamed")


@pytest.mark.parametrize("lazy", [True, False])
def test_copy_graph_shares_no_mutable_state(lazy):
    for make_copy in (copy_graph, lambda g: copy_graph(copy_graph(g))):
        cg = _real_graph(lazy)
        orig = _mutables(cg)
        shared = set(orig) & set(_mutables(make_copy(cg)))
        # deepcopy shares only what it treats as atomic (e.g. enum members)
        assert shared <= set(orig) & set(_mutables(copy.deepcopy(cg)))
        assert not any(
            isinstance(orig[i], (list, dict, set, np.ndarray)) for i in shared
        )
        c = make_copy(cg)
        # mutate the copy: the original is unchanged, and vice versa
        before = _snapshot(cg)
        _mutate(c)
        assert _same(_snapshot(cg), before)
        cg2 = _real_graph(lazy)
        c2 = make_copy(cg2)
        before = _snapshot(c2)
        _mutate(cg2)
        assert _same(_snapshot(c2), before)


@pytest.mark.parametrize("lazy", [True, False])
def test_copy_graph_equals_deepcopy_and_pickles(lazy):
    import pickle

    cg = _real_graph(lazy)
    c, d = copy_graph(cg), copy.deepcopy(cg)
    assert _same(_snapshot(c), _snapshot(d))
    assert _same(_snapshot(copy_graph(c)), _snapshot(d))
    # lazy entries stay shared with the original, as deepcopy shares them
    lazies = [e for cell in c.sepset.ravel() if cell for e in cell]
    lazies = [e for e in lazies if isinstance(e, LazySepset)]
    assert lazy == bool(lazies)
    release_sepsets(cg, c)  # drops the CI test: plain tuples remain
    assert _same(_snapshot(pickle.loads(pickle.dumps(c))), _snapshot(c))


@pytest.mark.parametrize("method", ["precision", "ols"])
def test_parcorr_counts_each_unique_computation_once(method):
    rng = np.random.default_rng(2)
    ci = ParCorr(
        data=rng.standard_normal((200, 4)), backend="numpy", device="cpu", method=method
    )
    dup = [(0, 1, [2]), (1, 0, [2]), (0, 1, [2]), (2, 3, [])]
    ci.batch_test(dup)
    assert (ci.n_tests, ci.n_actual_tests) == (4, 2)
    ci.batch_test(dup)  # all cached now
    assert (ci.n_tests, ci.n_actual_tests) == (8, 2)


# ----------------------------------------------------------------------------
# Cross-pair chunking is opt-in: only tests that certify batch-composition
# invariance are regrouped; every other test gets one call per pair, as before.


class _CallCount:
    """Stateful: every query in the first batch_test call is independent,
    every later one dependent (per-call state, as a shared null sample)."""

    def __init__(self, certified=False):
        self.calls, self.seen = 0, []
        if certified:  # a false claim, to show the check matters
            self.batch_composition_invariant = True

    def __call__(self, x, y, S=None):
        return 0.0, 1.0

    def batch_test(self, tests):
        self.calls += 1
        self.seen.append(
            {(min(int(x), int(y)), max(int(x), int(y))) for x, y, _ in tests}
        )
        p = 1.0 if self.calls == 1 else 0.0
        return [(p, 0.1) for _ in tests]


class _RngPerCall(_CallCount):
    """Draws one random value per batch_test call, shared by its queries."""

    def __init__(self, certified=False):
        super().__init__(certified)
        self.rng = np.random.default_rng(0)

    def batch_test(self, tests):
        self.calls += 1
        self.seen.append(
            {(min(int(x), int(y)), max(int(x), int(y))) for x, y, _ in tests}
        )
        p = float(self.rng.random())
        return [(p, p) for _ in tests]


def _skel(ci, chunk, monkeypatch, n_inst=5):
    monkeypatch.setattr(sd, "_BATCH_CHUNK", chunk)
    data = np.zeros((10, n_inst * 2))
    cg = skeleton_cnst(initialize_graph(data), data, 1, include_C=False)
    cg, pvals = skeleton_discovery(
        cg, alpha=0.5, ci_test=ci, show_progress=False, num_lags=1, return_pvals=True
    )
    return cg.G.graph.copy(), _canon_sepset(cg), pvals


@pytest.mark.parametrize("cls", [_CallCount, _RngPerCall])
def test_uncertified_stateful_test_gets_one_call_per_pair(cls, monkeypatch):
    ref_ci = cls()
    ref = _skel(ref_ci, 1, monkeypatch)
    ci = cls()
    out = _skel(ci, 10**9, monkeypatch)
    assert np.array_equal(out[0], ref[0]) and out[1:] == ref[1:]
    assert all(len(s) == 1 for s in ci.seen)  # never two pairs in one call
    assert ci.calls == ref_ci.calls
    # The same test falsely claiming invariance is regrouped, and its graph
    # changes: the opt-in is what keeps uncertified tests on main's graph.
    lying = _skel(cls(certified=True), 10**9, monkeypatch)
    assert not (np.array_equal(lying[0], ref[0]) and lying[1:] == ref[1:])


@pytest.mark.torch
def test_composition_invariance_is_read_statically():
    from causalts.cdnots.context_condition import ContextConditionedTest
    from causalts.cdnots.skeleton_discovery import _composition_invariant
    from causalts.ci_tests.abstain import AbstainingCIT

    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 4))

    def pc(**kw):
        return ParCorr(data=data, device="cpu", **kw)

    assert _composition_invariant(pc(backend="numpy"))
    assert not _composition_invariant(pc(backend="numpy", method="ols"))
    assert not _composition_invariant(pc(backend="torch"))

    class Sub(ParCorr):
        pass

    assert not _composition_invariant(Sub(data=data, backend="numpy", device="cpu"))
    # wrappers forward attributes via __getattr__ but do not inherit the claim
    assert not _composition_invariant(AbstainingCIT(pc(backend="numpy")))
    assert not _composition_invariant(ContextConditionedTest(pc(backend="numpy"), 2, 1))
    assert _composition_invariant(_Table(0, 0.3))
    assert _composition_invariant(_CallCount(certified=True))


def test_pending_device_probe_is_not_certified():
    ci = ParCorr(
        data=np.random.default_rng(0).standard_normal((300, 4)),
        backend="numpy",
        device="cpu",
    )
    ci._device_pending = True
    from causalts.cdnots.skeleton_discovery import _composition_invariant

    assert not _composition_invariant(ci)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("kind", ["exact", "near"])
def test_parcorr_numpy_precision_chunked_equals_per_pair(seed, kind, monkeypatch):
    """Certified path, on lag-embedded near-collinear data where the
    conditioning guard declines tests: identical skeleton, sepsets, p-values,
    cache size and computation count with chunks or one call per pair."""
    rng = np.random.default_rng(seed)
    T, d = 400, 6
    X = rng.standard_normal((T, d))
    noise = 0.0 if kind == "exact" else 1e-7 * rng.standard_normal(T)
    X[:, 4] = X[:, 0] + noise
    X[:, 5] = X[:, 1] + X[:, 2] + noise
    data = np.column_stack([X[1:], X[:-1]])

    def run(chunk):
        monkeypatch.setattr(sd, "_BATCH_CHUNK", chunk)
        ci = ParCorr(data=data, backend="numpy", device="cpu")
        declined = []
        orig = ci._compute_parcorr_canonical
        ci._compute_parcorr_canonical = lambda X, Y, Z: declined.append(1) or orig(
            X, Y, Z
        )
        cg = skeleton_cnst(initialize_graph(data), data, 1, include_C=False)
        cg, pvals = skeleton_discovery(
            cg,
            alpha=0.05,
            ci_test=ci,
            show_progress=False,
            num_lags=1,
            return_pvals=True,
        )
        return (
            cg.G.graph.copy(),
            _canon_sepset(cg),
            pvals,
            ci.n_actual_tests,
            len(ci.pvalue_cache),
            len(declined),
        )

    ref, out = run(1), run(10**9)
    assert ref[5] > 0  # the guard did decline tests
    assert np.array_equal(out[0], ref[0]) and out[1:] == ref[1:]


class _ProbingCI:
    """A device='auto'-style test: its first batch_test call picks a "device"
    from the batch length, and the device decides every later answer. It is
    certified only once the probe has run, as ParCorr."""

    def __init__(self):
        self.device = None
        self.first_len = None

    @property
    def batch_composition_invariant(self):
        return self.device is not None

    def __call__(self, x, y, S=None):
        return 0.0, 1.0

    def batch_test(self, tests):
        if self.device is None:
            self.first_len = len(tests)
            self.device = "cuda" if len(tests) > 12 else "cpu"
        p = 0.6 if self.device == "cpu" else 0.4  # opposite sides of alpha=0.5
        return [(p, 0.1) for _ in tests]


def test_device_probe_sees_the_same_first_batch_for_any_chunk(monkeypatch):
    runs = {}
    for chunk in (1, 64, 10**9):
        ci = _ProbingCI()
        runs[chunk] = (_skel(ci, chunk, monkeypatch, n_inst=6), ci.first_len, ci.device)
    (g1, s1, p1), n1, d1 = runs[1]
    for chunk in (64, 10**9):
        (g, s, p), n, dev = runs[chunk]
        assert (n, dev) == (n1, d1)
        assert np.array_equal(g, g1) and s == s1 and p == p1


class _Shaped(_Table):
    """_Table whose batch_test returns its answers in a given container, or
    with a wrong count."""

    def __init__(self, shape, certified=True):
        super().__init__(5, 0.3)
        self.shape = shape
        if not certified:
            self.batch_composition_invariant = False

    def batch_test(self, tests):
        res = [self(x, y, S) for x, y, S in tests]
        if self.shape == "tuple":
            return tuple(res)
        if self.shape == "generator":
            return (r for r in res)
        if self.shape == "zero":
            return []
        if self.shape == "short":
            return res[:-1]
        if self.shape == "long":
            return res + [(0.0, 9.0)]
        return res


@pytest.mark.parametrize("shape", ["tuple", "generator"])
@pytest.mark.parametrize("certified", [True, False])
def test_batch_results_may_be_any_iterable(shape, certified, monkeypatch):
    ref = _skel(_Shaped("list", certified), 10**9, monkeypatch)
    out = _skel(_Shaped(shape, certified), 10**9, monkeypatch)
    assert np.array_equal(out[0], ref[0]) and out[1:] == ref[1:]


@pytest.mark.parametrize("shape", ["zero", "short", "long"])
def test_certified_batch_with_wrong_result_count_fails(shape, monkeypatch):
    ci = _Shaped(shape)
    monkeypatch.setattr(sd, "_BATCH_CHUNK", 10**9)
    data = np.zeros((10, 10))
    cg = skeleton_cnst(initialize_graph(data), data, 1, include_C=False)
    with pytest.raises(ValueError, match="results for"):
        skeleton_discovery(
            cg,
            alpha=0.5,
            ci_test=ci,
            show_progress=False,
            num_lags=1,
        )


def test_uncertified_batch_with_wrong_count_reads_like_main(monkeypatch):
    # One call per pair, results zipped against the pair's tests as on main:
    # a short answer list leaves the last test unread, no error.
    out = _skel(_Shaped("short", certified=False), 10**9, monkeypatch)
    assert out[2]  # p-values were recorded


def _lagged_skeleton(seed=0, T=400, d=5, nl=2):
    from causalts.synthetic_data.synthetic_datasets import generate_scp

    X = generate_scp(n_vars=d, T=T, seed=seed, max_lag=nl)["df"].to_numpy()
    data = np.column_stack([X[nl - k : T - k] for k in range(nl + 1)])
    ci = ParCorr(data=data, backend="numpy", device="cpu")
    cg = skeleton_cnst(initialize_graph(data), data, nl, include_C=False)
    cg = skeleton_discovery(
        cg,
        alpha=0.05,
        ci_test=ci,
        show_progress=False,
        num_lags=nl,
        skeleton_early_stop=True,
    )
    return cg, ci, nl


def _deep_mutate(cg):
    cg.G.graph[:] = 0
    for cell in cg.sepset.ravel():
        if isinstance(cell, list):
            cell.append(("mutated",))
            cell.append([1, 2])
    cg.sepset[0, 0] = [[["nested"]]]
    if isinstance(getattr(cg, "skeleton_stats", None), dict):
        cg.skeleton_stats["n_tests"] = -1


def test_lag_verify_and_orientation_do_not_touch_their_input():
    import pickle

    from causalts.cdnots.meek import meek
    from causalts.cdnots.skeleton_discovery import lag_verification_pass
    from causalts.cdnots.uc_sepset import uc_sepset

    cg, ci, nl = _lagged_skeleton()
    snap = pickle.dumps(_snapshot_full(cg))
    out, _stats = lag_verification_pass(
        cg, ci, alpha=0.05, num_lags=nl, include_C=False
    )
    _deep_mutate(out)
    oriented = uc_sepset(cg, num_lags=nl, ci_test=ci, alpha=0.05)
    _deep_mutate(oriented)
    final = meek(cg, num_lags=nl)
    _deep_mutate(final)
    assert pickle.dumps(_snapshot_full(cg)) == snap


def _snapshot_full(cg):
    sep = []
    for cell in cg.sepset.ravel():
        if cell is None:
            sep.append(None)
        else:
            sep.append(
                [
                    (
                        ("lazy", sorted(e.known()))
                        if isinstance(e, LazySepset)
                        else repr(e)
                    )
                    for e in cell
                ]
            )
    return (
        cg.G.graph.tolist(),
        sep,
        dict(getattr(cg, "skeleton_stats", {})),
        [str(t) for t in cg.G.ambiguous_triples],
    )


# ----------------------------------------------------------------------------
# ParCorr certification is strict: any patched batched method, a non-canonical
# backend object or a custom hash makes the instance uncertified (per pair).


def _lag_data(seed=0, T=300, d=5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, d))
    X[1:, 1] += 0.6 * X[:-1, 0]
    return np.column_stack([X[1:], X[:-1]])


def _skeleton_on(ci, data, chunk, monkeypatch):
    monkeypatch.setattr(sd, "_BATCH_CHUNK", chunk)
    cg = skeleton_cnst(initialize_graph(data), data, 1, include_C=False)
    cg, pvals = skeleton_discovery(
        cg, alpha=0.05, ci_test=ci, show_progress=False, num_lags=1, return_pvals=True
    )
    return cg.G.graph.copy(), _canon_sepset(cg), pvals


def _patched(kind, data, calls):
    from causalts.ci_tests import _backend

    ci = ParCorr(data=data, backend="numpy", device="cpu")
    if kind == "batch_test":
        orig = ci.batch_test

        def batch_test(tests, *a, **k):
            calls.append(
                {(min(int(x), int(y)), max(int(x), int(y))) for x, y, _ in tests}
            )
            return orig(tests, *a, **k)

        ci.batch_test = batch_test
    elif kind == "batch_precision":
        orig = ci._batch_test_precision

        def prec(tests, groups, *a, **k):
            calls.append(
                {(min(int(t[0]), int(t[1])), max(int(t[0]), int(t[1]))) for t in tests}
            )
            return orig(tests, groups, *a, **k)

        ci._batch_test_precision = prec
    elif kind == "backend_copy":
        ci._be = type(_backend._NUMPY)()  # also named "numpy", not canonical
        assert ci._be.name == "numpy" and ci._be is not _backend._NUMPY
    elif kind == "instance_hash":
        base = ParCorr._get_array_hash
        ci._get_array_hash = lambda X, Y, Z: base(ci, X, Y, Z)
    return ci


@pytest.mark.parametrize(
    "kind", ["batch_test", "batch_precision", "backend_copy", "instance_hash"]
)
def test_modified_parcorr_is_uncertified_and_batches_per_pair(kind, monkeypatch):
    from causalts.cdnots.skeleton_discovery import _composition_invariant

    data = _lag_data()
    calls = []
    ci = _patched(kind, data, calls)
    assert not _composition_invariant(ci)
    out = _skeleton_on(ci, data, 10**9, monkeypatch)
    ref = _skeleton_on(
        ParCorr(data=data, backend="numpy", device="cpu"), data, 1, monkeypatch
    )
    assert np.array_equal(out[0], ref[0]) and out[1:] == ref[1:]
    if calls:  # the patch saw every call: one pair each, as on main
        assert all(len(c) == 1 for c in calls)


def test_unmodified_parcorr_numpy_precision_is_certified():
    from causalts.cdnots.skeleton_discovery import _composition_invariant

    ci = ParCorr(data=_lag_data(), backend="numpy", device="cpu")
    assert _composition_invariant(ci)
    # wrapping a per-query scalar fallback (e.g. to log declines) keeps it
    orig = ci._compute_parcorr_canonical
    ci._compute_parcorr_canonical = lambda X, Y, Z: orig(X, Y, Z)
    assert _composition_invariant(ci)


def test_batch_keys_look_up_a_dynamic_hash_per_query():
    """A __getattribute__ handing out a different key function on each access
    is consulted once per query, as the scalar path and main do."""
    base = ParCorr._get_array_hash

    class Rotating(ParCorr):
        def __getattribute__(self, name):
            if name == "_get_array_hash":
                n = object.__getattribute__(self, "_n_lookups")
                object.__setattr__(self, "_n_lookups", n + 1)
                return lambda X, Y, Z: f"v{n}:" + base(self, X, Y, Z)
            return object.__getattribute__(self, name)

    rng = np.random.default_rng(3)
    ci = Rotating(data=rng.standard_normal((200, 4)), backend="numpy", device="cpu")
    object.__setattr__(ci, "_n_lookups", 0)
    tests = [(0, 1, [2]), (1, 0, [2]), (2, 3, [])]
    ci.batch_test(tests)
    keys = sorted(k[0] for k in ci.pvalue_cache)
    # one lookup per query, so three distinct key versions
    assert keys == sorted(
        [
            f"{ci.method}-v0:0_1_(2,)",
            f"{ci.method}-v1:0_1_(2,)",
            f"{ci.method}-v2:2_3_()",
        ]
    )


def test_certification_read_is_side_effect_free_and_stable():
    """The contract: reading the capability changes nothing and gives the same
    answer every time, and a discovery leaves it as it found it."""
    import pickle

    from causalts.cdnots.skeleton_discovery import _composition_invariant

    data = _lag_data()
    for ci in (
        ParCorr(data=data, backend="numpy", device="cpu"),
        ParCorr(data=data, backend="numpy", device="cpu", method="ols"),
    ):
        before = pickle.dumps(
            {k: v for k, v in vars(ci).items() if k not in ("_be", "data_torch")}
        )
        answers = {_composition_invariant(ci) for _ in range(5)}
        after = pickle.dumps(
            {k: v for k, v in vars(ci).items() if k not in ("_be", "data_torch")}
        )
        assert len(answers) == 1 and before == after
        (first,) = answers
        cg = skeleton_cnst(initialize_graph(data), data, 1, include_C=False)
        skeleton_discovery(cg, alpha=0.05, ci_test=ci, show_progress=False, num_lags=1)
        assert _composition_invariant(ci) == first
