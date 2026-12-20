# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The canonical ``parcorr`` / ``cmiknn`` classes reproduce the classes those
names used to build (``PartialCorr``, ``CMIKNN``), per query and per graph.

Those classes (copies of tigramite code) were removed; their answers here are
frozen in ``golden/legacy_ci_parity.json``, recorded with them just before the
removal, when these tests compared against them live."""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy

from causalts.ci_tests import create_ci_test
from causalts.ci_tests.cmiknn import CMIknn
from causalts.ci_tests.parcorr import ParCorr

#: PartialCorr / CMIKNN answers to the queries below (see the module docstring).
LEGACY = json.loads(
    (Path(__file__).parent / "golden" / "legacy_ci_parity.json").read_text()
)

_REC = LEGACY["_meta"]


def _minor(version):
    return version.split(".")[:2]


#: CMIKNN's shuffle-test answers depend on NumPy's Generator stream and SciPy's
#: digamma, which may change between releases: the tests compare with them only
#: under the versions they were recorded with (their other checks always run).
SAME_STREAM = _minor(np.__version__) == _minor(_REC["numpy"]) and _minor(
    scipy.__version__
) == _minor(_REC["scipy"])


def test_frozen_cmiknn_answers_are_compared():
    """A skip here shows that the CMIKNN comparisons in this file and in
    test_cmiknn_gpu.py are off (other NumPy/SciPy than the recording)."""
    if not SAME_STREAM:
        pytest.skip(
            f"frozen CMIKNN answers were recorded with numpy {_REC['numpy']} and "
            f"scipy {_REC['scipy']}; their comparisons are off (see "
            "tests/golden/legacy_ci_parity.json)"
        )


# the torch cases need PyTorch (skipped without it)
_BACKENDS = ["numpy", pytest.param("torch", marks=pytest.mark.torch)]


def _cmi_data(kind, T, d, seed):
    rng = np.random.default_rng(1000 + seed)
    z = rng.standard_normal((T, max(d - 2, 1)))
    x = 0.6 * z[:, 0] + rng.standard_normal(T)
    y = 0.6 * z[:, 0] + 0.3 * x + rng.standard_normal(T)
    a = np.column_stack([x, y, z])[:, :d]
    if kind == "ties":
        a = np.round(a * 1.5)
    elif kind == "const_z" and d > 2:
        a[:, 2] = 1.0
    return a


def _cmiknn_pvalues(data, Z, k, seed, **kw):
    """p-value of CMIknn on NumPy and on torch CPU, each with the fused counts
    and with the matrix path, for one query."""
    out = {}
    for label, backend, fused in (
        ("numpy-fused", "numpy", True),
        ("numpy-matrix", "numpy", False),
        ("torch-fused", "torch", True),
        ("torch-matrix", "torch", False),
    ):
        ci = CMIknn(data, device="cpu", backend=backend, k=k, seed=seed, **kw)
        ci._use_fused_counts = fused
        out[label] = ci(0, 1, Z)[0]
    return out


# T below, around and above CMIknn's CUDA threshold (750); |Z| 0, 1, 3;
# fractional and integer k; tied and constant columns. A wider matrix (with
# more seeds, T = 1500 and other shuffle settings) is run outside the suite.
_CMI_MATRIX = [
    (T, dz, k, kind, seed)
    for T, dz, k, kind, seed in itertools.product(
        [80, 760], [0, 1, 3], [0.2, 5], ["gauss", "ties"], [0, 1]
    )
]


@pytest.mark.parametrize("T, dz, k, kind, seed", _CMI_MATRIX)
@pytest.mark.torch
def test_cmiknn_pvalues_match_cmiknn_per_seed(T, dz, k, kind, seed):
    data = _cmi_data(kind, T, 2 + dz, seed)
    ps = _cmiknn_pvalues(data, list(range(2, 2 + dz)), k, seed, sig_samples=100)
    assert len(set(ps.values())) == 1, ps  # the CMIknn paths agree
    if SAME_STREAM:  # and give CMIKNN's answer
        old = LEGACY["cmiknn_matrix"][f"{T}-{dz}-{k}-{kind}-{seed}"]
        assert set(ps.values()) == {old}, (ps, old)


_OTHER_SHUFFLE_SETTINGS = [
    {"shuffle_neighbors": 10, "sig_samples": 60},
    {"shuffle_neighbors": 3, "sig_samples": 150, "early_stop": False},
    {"shuffle_neighbors": 5, "sig_samples": 500},
]


@pytest.mark.parametrize("i", range(len(_OTHER_SHUFFLE_SETTINGS)))
@pytest.mark.parametrize("kind", ["gauss", "const_z"])
@pytest.mark.torch
def test_cmiknn_parity_other_shuffle_settings(i, kind):
    data = _cmi_data(kind, 300, 5, 3)
    ps = _cmiknn_pvalues(data, [2, 3, 4], 0.07, 7, **_OTHER_SHUFFLE_SETTINGS[i])
    assert len(set(ps.values())) == 1, ps  # the CMIknn paths agree
    if SAME_STREAM:  # and give CMIKNN's answer
        old = LEGACY["cmiknn_other_settings"][f"{i}-{kind}"]
        assert set(ps.values()) == {old}, (ps, old)


def test_cmiknn_p_value_does_not_depend_on_workers():
    data = _cmi_data("gauss", 400, 5, 0)
    ps = set()
    for workers in (1, 2, 4, -1, None):
        ci = CMIknn(
            data, device="cpu", backend="numpy", sig_samples=60, workers=workers
        )
        ps.add(ci(0, 1, [2, 3])[0])
    assert len(ps) == 1


@pytest.mark.torch
def test_cmiknn_torch_cpu_uses_the_fused_counts(monkeypatch):
    """The default backend on a CPU machine with torch is torch; it must reach
    the numba kernel too, not only backend="numpy"."""
    import causalts.ci_tests.cmiknn as mod

    calls = []
    real = mod._fused_counts
    monkeypatch.setattr(
        mod, "_fused_counts", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    data = _cmi_data("gauss", 200, 4, 0)
    ci = CMIknn(data, device="cpu", backend="torch", sig_samples=30)
    ci(0, 1, [2])
    assert calls


def test_cmiknn_workers_stay_out_of_the_cache_key(tmp_path):
    data = _cmi_data("gauss", 120, 4, 0)
    a = CMIknn(data, device="cpu", backend="numpy", sig_samples=30, workers=1)
    b = CMIknn(data, device="cpu", backend="numpy", sig_samples=30, workers=4)
    a(0, 1, [2])
    b(0, 1, [2])
    assert set(a.pvalue_cache) == set(b.pvalue_cache)


def test_cmiknn_knn_is_an_alias_of_k():
    data = _cmi_data("gauss", 120, 4, 0)
    by_k = CMIknn(data, device="cpu", backend="numpy", sig_samples=30, k=5)
    by_knn = CMIknn(data, device="cpu", backend="numpy", sig_samples=30, knn=5)
    both = CMIknn(data, device="cpu", backend="numpy", sig_samples=30, k=5, knn=5)
    assert by_k.k == by_knn.k == both.k == 5
    by_k(0, 1, [2])
    by_knn(0, 1, [2])
    assert set(by_k.pvalue_cache) == set(by_knn.pvalue_cache)
    assert CMIknn(data, device="cpu").k == 0.2
    with pytest.raises(ValueError, match="alias"):
        CMIknn(data, device="cpu", k=5, knn=7)


def test_cmiknn_old_constructor_arguments_through_the_registry():
    """create_ci_test("cmiknn", knn=..., workers=...) as written for CMIKNN."""
    data = _cmi_data("gauss", 200, 4, 0)
    new = create_ci_test("cmiknn", data, knn=0.1, workers=1, sig_samples=80)
    p = new(0, 1, [2, 3])[0]
    assert 0.0 <= p <= 1.0
    if SAME_STREAM:
        # CMIKNN(data, k=0.1, workers=1, sig_samples=80)(0, 1, [2, 3])[0]
        assert p == LEGACY["cmiknn_old_ctor"]


@pytest.mark.parametrize("workers", [0, -2, 1.5, "4", True])
def test_cmiknn_rejects_bad_workers(workers):
    with pytest.raises(ValueError):
        CMIknn(_cmi_data("gauss", 60, 3, 0), device="cpu", workers=workers)


def test_cmiknn_fused_kernel_matches_matrix_counts():
    from causalts.ci_tests.cmiknn import _fused_counts

    rng = np.random.default_rng(0)
    for T, D in ((50, 2), (400, 4)):
        a = rng.standard_normal((T, D)).argsort(0).argsort(0).astype(float)
        ci = CMIknn(a, device="cpu", backend="numpy")
        x, y, z = np.array([0]), np.array([1]), np.arange(2, D)
        for knn in (1, 7, T // 5):
            for threads in (1, 3, None):
                fused = _fused_counts(a, x, y, z, knn, threads)
                ci._use_fused_counts = False
                ref = ci._fp_counts(a, x, y, z, knn)
                for f, r in zip(fused, ref):
                    np.testing.assert_array_equal(
                        np.asarray(f, float), np.asarray(r, float)
                    )


def test_cmiknn_fused_kernel_failure_warns_once_and_falls_back(monkeypatch):
    from causalts.ci_tests import _knn_counts, _numba

    data = _cmi_data("gauss", 150, 4, 0)

    def run():
        ci = CMIknn(data, device="cpu", backend="numpy", sig_samples=40)
        return ci(0, 1, [2, 3])

    want = run()

    def broken(*args):
        raise RuntimeError("cannot compile")

    monkeypatch.setattr(_numba, "_warned", set())
    monkeypatch.setattr(_knn_counts, "_knn_counts_serial", broken)
    monkeypatch.setattr(_knn_counts, "_knn_counts_parallel", broken)
    with pytest.warns(RuntimeWarning, match="neighbour-count kernel failed") as rec:
        got = run()
    assert got == want
    assert sum("neighbour-count kernel" in str(w.message) for w in rec) == 1


# ── ParCorr ───────────────────────────────────────────────────────────────────
def _pc_data(T=150, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((T, 6))
    a[:, 1] += 0.4 * a[:, 0] + 0.3 * a[:, 2]
    a[:, 3] = 2.0  # constant
    a[:, 5] = a[:, 2] - a[:, 4]  # with 2 and 4: rank-deficient Z
    return a


_PC_QUERIES = [
    (0, 1, []),
    (0, 1, [2]),
    (0, 1, [2, 4]),
    (0, 2, [1, 4]),
    (0, 1, [3]),  # constant Z column
    (3, 1, [2]),  # constant X
    (0, 1, [2, 4, 5]),  # rank-deficient Z
]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_parcorr_matches_partialcorr(backend, seed):
    data = _pc_data(seed=seed)
    old = LEGACY["parcorr_queries"][str(seed)]
    new = ParCorr(data, device="cpu", backend=backend)
    for (X, Y, Z), (p_old, s_old) in zip(_PC_QUERIES, old, strict=True):
        p_new, s_new = new(X, Y, Z)
        np.testing.assert_allclose(p_new, p_old, rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(s_new, s_old, rtol=1e-5, atol=1e-12)


def test_parcorr_batch_matches_scalar_and_partialcorr():
    data = _pc_data(seed=4)
    old = LEGACY["parcorr_batch_seed4"]
    batch = ParCorr(data, device="cpu").batch_test(_PC_QUERIES)
    scalar = ParCorr(data, device="cpu")
    for (X, Y, Z), (p_b, s_b), p_old in zip(_PC_QUERIES, batch, old, strict=True):
        p_s, s_s = scalar(X, Y, Z)
        np.testing.assert_allclose(p_b, p_s, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(p_b, p_old, rtol=1e-6, atol=1e-12)


def test_parcorr_low_residual_degrees_of_freedom():
    data = _pc_data(T=40, seed=5)
    new = ParCorr(data, device="cpu")
    for Z, p_old in zip(([2], [2, 4]), LEGACY["parcorr_low_dof"], strict=True):
        np.testing.assert_allclose(new(0, 1, Z)[0], p_old, rtol=1e-6)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("offset", [0.0, 1e6, 1e9])
def test_parcorr_survives_a_large_offset_with_and_without_nan(backend, offset):
    """Complete-case (NaN) tests run in float64 on centred data, and clean
    data uses the float64 covariance, so a large column offset changes
    nothing on the default (precision) path."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(100)
    y = 0.8 * x + 0.6 * rng.standard_normal(100)
    z = rng.standard_normal(100)
    clean = np.column_stack([x, y, z, 2 * z]) + offset
    gappy = clean.copy()
    gappy[5, 2] = np.nan
    olds = LEGACY["parcorr_offsets"][repr(offset)]
    for data, old in zip((clean, gappy), olds, strict=True):
        assert old < 1e-20
        new = ParCorr(data, device="cpu", backend=backend)(0, 1, [2])[0]
        np.testing.assert_allclose(new, old, rtol=1e-5)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", ["parcorr", "cmiknn", "cmiknn-mixed"])
def test_build_without_data_then_assign(name, backend):
    """As with the former PartialCorr / CMIKNN, a test can be built with
    data=None and given .data later; the answer matches one built with the
    data, and the assignment runs the constructor's data check."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 3))
    x[:, 1] += x[:, 0]
    kw = {"sig_samples": 50} if name != "parcorr" else {}
    late = create_ci_test(name, None, backend=backend, device="cpu", **kw)
    late.data = x
    fresh = create_ci_test(name, x, backend=backend, device="cpu", **kw)
    assert late(0, 1, [2]) == fresh(0, 1, [2])
    if name == "parcorr":
        bad = create_ci_test(name, None, backend=backend, device="cpu")
        with pytest.raises(AssertionError, match="Inf"):
            bad.data = np.column_stack([x[:, :2], np.full(200, np.inf)])


def _near_singular(eps=1e-5, n=300, seed=0):
    """Z = [z, z + eps * w]: near-collinear, and w drives both X and Y."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    z = rng.standard_normal(n)
    x = w + 0.3 * rng.standard_normal(n)
    y = w + 0.3 * rng.standard_normal(n)
    return np.column_stack([x, y, z, z + eps * w])


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("method", ["precision", "ols"])
def test_parcorr_near_singular_z_matches_partialcorr(backend, method):
    """The precision guard declines this test; the OLS fallback (and
    method="ols") run in float64, so they agree with PartialCorr instead of
    returning float32 rounding (p ~ 1e-130 against PartialCorr's ~0.69)."""
    data = _near_singular()
    old = LEGACY["parcorr_near_singular"]
    assert 0.5 < old < 0.9
    ci = ParCorr(data, device="cpu", backend=backend, method=method)
    np.testing.assert_allclose(ci(0, 1, [2, 3])[0], old, rtol=1e-6)
    fresh = ParCorr(data, device="cpu", backend=backend, method=method)
    np.testing.assert_allclose(fresh.batch_test([(0, 1, [2, 3])])[0][0], old, rtol=1e-6)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("method", ["precision", "ols"])
def test_parcorr_ols_paths_survive_a_large_offset(backend, method):
    """method="ols" and the fallback for declined tests (Z = [z, 2z] is
    rank-deficient) centre in float64, so a 1e9 offset on clean data no longer
    leaves only rounding (it returned p = 1)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(100)
    y = 0.8 * x + 0.6 * rng.standard_normal(100)
    z = rng.standard_normal(100)
    data = np.column_stack([x, y, z, 2 * z]) + 1e9
    ci = ParCorr(data, device="cpu", backend=backend, method=method)
    old = LEGACY["parcorr_offsets"]["1000000000.0"][0]  # the clean-data answer
    assert old < 1e-15
    np.testing.assert_allclose(ci(0, 1, [2])[0], old, rtol=1e-5)
    # rank-deficient Z: the answer stays tiny (X and Y stay dependent), as
    # PartialCorr's did
    assert ci(0, 1, [2, 3])[0] < 1e-15


@pytest.mark.parametrize(
    "name",
    ["parcorr", "kci", "rcot", "gcmi", "cmiknn", "splitkci", "dfcit", "linsig"],
)
@pytest.mark.torch
def test_torch_tests_accept_negative_stride_data(name):
    view = np.random.default_rng(0).standard_normal((120, 4))[::-1]
    assert any(st < 0 for st in view.strides)
    kw = {"sig_samples": 30} if name == "cmiknn" else {}
    p_view = create_ci_test(name, view, backend="torch", device="cpu", **kw)(0, 1, [2])
    p_copy = create_ci_test(name, view.copy(), backend="torch", device="cpu", **kw)
    assert p_view == p_copy(0, 1, [2])


# ── graph level ───────────────────────────────────────────────────────────────
def _graph_df(T=300, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 4))
    e = rng.standard_normal((T, 4))
    for t in range(1, T):
        x[t, 0] = 0.5 * x[t - 1, 0] + e[t, 0]
        x[t, 1] = 0.6 * x[t - 1, 0] + 0.3 * x[t - 1, 1] + e[t, 1]
        x[t, 2] = 0.5 * x[t - 1, 1] + e[t, 2]
        x[t, 3] = 0.4 * x[t, 2] + e[t, 3]
    return pd.DataFrame(x, columns=list("abcd"))


@pytest.mark.parametrize("algorithm", ["cdnots", "cdnots+"])
def test_cdnots_graph_parity(algorithm):
    from causalts.cdnots.phase3_utils import run_cdnots, run_cdnots_plus

    fn = run_cdnots if algorithm == "cdnots" else run_cdnots_plus
    df = _graph_df()
    graphs = [
        np.asarray(fn(df=df, indep_test=ci, num_lags=2, include_C=True).cg_tig)
        for ci in (
            create_ci_test("parcorr", df.values, device="cpu"),
            create_ci_test("parcorr-gpu", df.values, device="cpu"),
        )
    ]
    np.testing.assert_array_equal(graphs[0], graphs[1])
    np.testing.assert_array_equal(graphs[0], LEGACY["graphs"][algorithm])


def test_cedar_graph_parity():
    from causalts.cedar.discovery import run_cedar

    df = _graph_df(seed=1)
    graphs = [
        np.asarray(run_cedar(df=df, ci_test=ci, max_lag=2, include_C=True).cg_tig)
        for ci in (
            create_ci_test("parcorr", df.values, device="cpu"),
            create_ci_test("parcorr-gpu", df.values, device="cpu"),
        )
    ]
    np.testing.assert_array_equal(graphs[0], graphs[1])
    np.testing.assert_array_equal(graphs[0], LEGACY["graphs"]["cedar"])


def test_grace_candidate_graph_parity():
    from causalts.grace.runners import run_reap

    df = _graph_df(seed=2)
    default = run_reap(df, max_lag=2)
    alias = run_reap(
        df,
        max_lag=2,
        ci_test_class=lambda data, **kw: create_ci_test("parcorr-gpu", data, **kw),
    )
    np.testing.assert_array_equal(default.candidate_graph, alias.candidate_graph)
    np.testing.assert_array_equal(np.asarray(default.cg_tig), np.asarray(alias.cg_tig))
    # ci_test_class=PartialCorr
    np.testing.assert_array_equal(
        default.candidate_graph, LEGACY["graphs"]["reap_candidate"]
    )
    np.testing.assert_array_equal(
        np.asarray(default.cg_tig), LEGACY["graphs"]["reap_cg_tig"]
    )
