# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CI-test input handling: +/-inf is rejected, NaN stays pairwise."""

import numpy as np
import pytest

from causalts.ci_tests import create_ci_test

# Tests that returned p = 1 / NaN (or failed inside linear algebra) on an inf.
# fisherz, parcorr-gpu and kci asserted on an inf at construction, but not when
# the data had NaN (parcorr-gpu, kci) or was assigned later, as the CLI does.
INF_TESTS = [
    "gcm",
    "wgcm",
    "pcm",
    "linsig",
    "splitkci",
    "parcorr",
    "rcot",
    "fisherz",
    "parcorr-gpu",
    "kci",
    "raft",
    "rift",
]


def _make(name, data):
    """Build the test on finite data, then assign ``data`` (the CLI's order)."""
    try:
        ci = create_ci_test(name, np.zeros_like(data), device="cpu")
    except TypeError:  # CPU-only tests take no device
        ci = create_ci_test(name, np.zeros_like(data))
    ci.data = data
    return ci


def _dependent(T=300, seed=0):
    rng = np.random.default_rng(seed)
    x, z = rng.standard_normal((2, T))
    y = x + 0.3 * rng.standard_normal(T)
    return np.column_stack([x, y, z])


@pytest.mark.parametrize("name", INF_TESTS)
@pytest.mark.parametrize("Z", [[], [2]])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinite_value_in_a_tested_column_raises(name, Z, value):
    data = _dependent()
    data[50, 1] = value
    with pytest.raises(ValueError, match="infinite"):
        _make(name, data)(0, 1, Z)


# causal-learn's FisherZ rejects NaN or inf anywhere in the data by itself.
PAIRWISE_TESTS = [n for n in INF_TESTS if n != "fisherz"]


@pytest.mark.parametrize("name", PAIRWISE_TESTS)
def test_infinite_value_in_an_untested_column_is_ignored(name):
    data = np.column_stack([_dependent(), np.full(300, np.inf)])
    p, _ = _make(name, data)(0, 1, [2])
    assert 0 <= p <= 1


@pytest.mark.parametrize("name", PAIRWISE_TESTS)
def test_missing_values_still_use_complete_rows(name):
    data = _dependent()
    data[:20, 1] = np.nan
    p, _ = _make(name, data)(0, 1, [2])
    assert np.isfinite(p) and 0 <= p <= 1


@pytest.mark.parametrize(
    "Z", [np.array([2, 3]), np.array([], dtype=int), np.array([])], ids=str
)
def test_fisherz_accepts_numpy_conditioning_sets(Z):
    """``if condition_set:`` failed on a numpy array."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 4))
    data[:, 1] += data[:, 0]
    ci = _make("fisherz", data)
    assert ci(0, 1, Z) == _make("fisherz", data)(0, 1, [int(v) for v in Z])


class _AlwaysHit(dict):
    """A p-value cache that holds an entry for every key."""

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        return [0.5, 0.1]

    def get(self, key, default=None):
        return [0.5, 0.1]


# parcorr (CPU) has no p-value cache.
@pytest.mark.parametrize("name", [n for n in INF_TESTS if n != "parcorr"])
def test_cached_result_does_not_answer_for_an_infinite_input(name):
    """A cache entry (e.g. one persisted by an older build) must not bypass it."""
    data = _dependent()
    data[50, 1] = np.inf
    ci = _make(name, data)
    ci.pvalue_cache = _AlwaysHit()
    with pytest.raises(ValueError, match="infinite"):
        ci(0, 1, [2])


def test_stratified_wrapper_rejects_inf_in_a_discrete_conditioning_column():
    from causalts.ci_tests.stratified_cit import StratifiedCIT

    data = _dependent()
    data[:, 2] = np.arange(300) % 2
    data[7, 2] = np.inf
    ci = StratifiedCIT(data, [2], _make("gcm", data))
    with pytest.raises(ValueError, match="infinite"):
        ci(0, 1, [2])


def test_stratified_wrapper_rejects_inf_in_a_row_without_a_stratum():
    """A row dropped for a missing stratum value must not hide an inf in Y."""
    from causalts.ci_tests.stratified_cit import StratifiedCIT

    data = _dependent()
    data[:, 2] = np.arange(300) % 2
    data[7, 2] = np.nan
    data[7, 1] = np.inf
    ci = StratifiedCIT(data, [2], _make("gcm", data))
    with pytest.raises(ValueError, match="infinite"):
        ci(0, 1, [2])


@pytest.mark.parametrize("enable_caching", [True, False])
def test_parcorr_gpu_batch_test_rejects_inf(enable_caching):
    """batch_test (CDNOTS's default path) bypasses __call__."""
    from causalts.ci_tests import ParCorr

    data = _dependent()
    data[:10, 2] = np.nan  # skips the constructor's check
    data[50, 1] = np.inf
    ci = ParCorr(data, device="cpu", enable_caching=enable_caching)
    with pytest.raises(ValueError, match="infinite"):
        ci.batch_test([(0, 2, []), (0, 1, [2])])


# Rank- and CDF-based tests that accept an infinite value.
INF_TOLERANT_TESTS = ["gcmi", "cmiknn", "dfcit"]


def test_rejects_inf_flag_matches_behaviour():
    for name in INF_TESTS:
        assert _make(name, _dependent()).rejects_inf, name
    for name in INF_TOLERANT_TESTS:
        assert not getattr(_make(name, _dependent()), "rejects_inf", False), name


@pytest.mark.parametrize("name", INF_TOLERANT_TESTS)
@pytest.mark.parametrize("Z", [[2], [3]], ids=["discrete-Z", "continuous-Z"])
def test_stratified_wrapper_leaves_inf_to_a_tolerant_inner_test(name, Z):
    """Wrapping (auto-detected discrete columns) must not change inf handling."""
    from causalts.ci_tests.stratified_cit import StratifiedCIT

    rng = np.random.default_rng(3)
    data = np.column_stack(
        [_dependent(), (np.arange(300) % 2).astype(float), rng.standard_normal(300)]
    )[:, [0, 1, 3, 4]]
    data[7, 2] = np.nan  # a row the strata drop
    data[7, 1] = np.inf
    data[50, 1] = np.inf
    inner = _make(name, data)
    ci = StratifiedCIT(data, [2], inner)
    p, _ = ci(0, 1, Z)
    assert 0 <= p <= 1


def test_stratified_wrapper_uses_the_inner_tests_inf_check(monkeypatch):
    """Wrapped parcorr-gpu keeps its O(k) check from cached flags."""
    from causalts.ci_tests import ParCorr
    from causalts.ci_tests.stratified_cit import StratifiedCIT

    data = _dependent()
    data[:, 2] = np.arange(300) % 2
    inner = ParCorr(data, device="cpu")
    ci = StratifiedCIT(data, [2], inner)
    calls = []
    real = inner._reject_inf
    monkeypatch.setattr(inner, "_reject_inf", lambda *a: calls.append(a) or real(*a))
    ci(0, 1, [2])
    assert calls and calls[0] == (0, 1, [2])
    bad = data.copy()
    bad[7, 2] = np.inf  # in the stratified column the inner test never sees
    ci.data = bad
    with pytest.raises(ValueError, match="infinite"):
        ci(0, 1, [2])


def test_unset_data_keeps_the_data_not_set_error():
    """The inf check must not replace the clear error for missing data."""
    from causalts.ci_tests.causallearn_tests import CausalLearnFisherZ

    with pytest.raises(ValueError, match="Data not set"):
        CausalLearnFisherZ()(0, 1, [])


@pytest.mark.parametrize("caching", [True, False])
def test_parcorr_gpu_with_data_unset_raises_instead_of_reusing_old_data(caching):
    """Setting .data to None left the old covariance cached, so tests kept answering."""
    from causalts.ci_tests import ParCorr

    ci = ParCorr(np.ones((50, 3)).cumsum(0), device="cpu", enable_caching=caching)
    ci.data = None
    with pytest.raises(ValueError, match="Data not set"):
        ci(0, 1, [2])
    with pytest.raises(ValueError, match="Data not set"):
        ci.batch_test([(0, 1, [2])])


@pytest.mark.parametrize("name", ["parcorr-gpu", "fisherz", "gcm"])
def test_numpy_unsigned_indices_still_work(name):
    """np.uint64 mixed with int must not become a float index in the inf check."""
    ci = _make(name, _dependent())
    p, _ = ci(np.uint64(0), 1, [])
    assert 0 <= p <= 1
    p, _ = ci(0, 1, np.array([2], dtype=np.uint64))
    assert 0 <= p <= 1


@pytest.mark.parametrize(
    "Z, expected",
    [(2, [0, 1, 2]), (np.int64(2), [0, 1, 2]), (None, [0, 1]), ([], [0, 1])],
)
def test_test_columns_accepts_a_scalar_conditioning_set(Z, expected):
    from causalts.ci_tests.cit_test import _test_columns

    assert _test_columns(0, 1, Z) == expected


def test_scalar_conditioning_column_is_checked_for_inf():
    """An int conditioning set's column still gets the inf check."""
    data = _dependent()
    data[50, 2] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        _make("kci", data)(0, 1, 2)


# SplitKCI option validation (#275). backend="numpy", so these run
# without torch (tests/test_splitkci.py skips entirely when torch is missing).
@pytest.mark.parametrize(
    ("kwargs", "option_name"),
    [
        ({"pval_method": "gama"}, "pval_method"),
        ({"pval_method": True}, "pval_method"),
        ({"pval_method": None}, "pval_method"),
        ({"bandwidth": "silverman"}, "bandwidth"),
        ({"bandwidth": "1.0"}, "bandwidth"),
        ({"bandwidth": 0}, "bandwidth"),
        ({"bandwidth": -1.5}, "bandwidth"),
        ({"bandwidth": float("nan")}, "bandwidth"),
        ({"bandwidth": float("inf")}, "bandwidth"),
        ({"bandwidth": True}, "bandwidth"),
        ({"bandwidth": np.array(True)}, "bandwidth"),
        ({"bandwidth": np.array([0.8])}, "bandwidth"),
    ],
)
def test_splitkci_invalid_options(kwargs, option_name):
    from causalts.ci_tests import SplitKCI

    data = np.random.default_rng(0).standard_normal((60, 3)).astype(np.float32)
    with pytest.raises(ValueError, match=option_name):
        SplitKCI(data, device="cpu", backend="numpy", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pval_method": "gamma"},
        {"pval_method": "hbe"},
        {"pval_method": "bootstrap", "n_bootstrap": 20},
        {"pval_method": "wild_bootstrap", "n_bootstrap": 20},
        {"pval_method": "wild", "n_bootstrap": 20},
        {"bandwidth": "median"},
        {"bandwidth": 1.5},
        {"bandwidth": 2},
        {"bandwidth": np.float32(0.8)},
        {"bandwidth": np.array(0.8)},
        {"bandwidth": np.array(2)},
    ],
)
def test_splitkci_valid_options(independent_data, kwargs):
    from causalts.ci_tests import SplitKCI

    ci = SplitKCI(independent_data(n=80), device="cpu", backend="numpy", **kwargs)
    p, _ = ci(0, 1, [2])
    assert 0 <= p <= 1


@pytest.mark.parametrize(
    "name, kwargs, option_name",
    [
        ("SplitKCIGPU", {"pval_method": "gama"}, "pval_method"),
        ("DFCITGPU", {"sig_blocklength": -1}, "sig_blocklength"),
    ],
)
def test_former_names_validate_options(name, kwargs, option_name):
    import causalts.ci_tests as ci_tests

    data = np.random.default_rng(0).standard_normal((60, 3)).astype(np.float32)
    with pytest.warns(FutureWarning, match=f"{name} is a former name"):
        cls = getattr(ci_tests, name)
    with pytest.raises(ValueError, match=option_name):
        cls(data, device="cpu", backend="numpy", **kwargs)


def test_zero_d_options_match_their_scalars(independent_data):
    """0-d arrays run as the number they hold, as before the validation."""
    from causalts.ci_tests import DFCIT, SplitKCI

    data = independent_data(n=80)
    kw = dict(device="cpu", backend="numpy")
    for cls, extra in ((SplitKCI, {}), (DFCIT, {"n_perm": 20})):
        ref = cls(data, bandwidth=0.8, **kw, **extra)(0, 1, [2])
        got = cls(data, bandwidth=np.array(0.8), **kw, **extra)(0, 1, [2])
        assert got == pytest.approx(ref, rel=1e-5)  # float64 width: last bits
    for bl in (0, 4):
        ref = DFCIT(data, n_perm=20, sig_blocklength=bl, **kw)(0, 1)
        assert DFCIT(data, n_perm=20, sig_blocklength=np.array(bl), **kw)(0, 1) == ref


def test_torch_scalar_options_are_accepted(independent_data):
    torch = pytest.importorskip("torch")
    from causalts.ci_tests import DFCIT, SplitKCI

    data = independent_data(n=80)
    kw = dict(device="cpu", backend="torch")
    for bw in (torch.tensor(0.8), torch.tensor(2)):
        for ci in (
            SplitKCI(data, bandwidth=bw, **kw),
            DFCIT(data, bandwidth=bw, n_perm=20, **kw),
        ):
            p, _ = ci(0, 1, [2])
            assert 0 <= p <= 1
    for cls, opt in ((SplitKCI, "bandwidth"), (DFCIT, "sig_blocklength")):
        with pytest.raises(ValueError, match=opt):
            cls(data, **{opt: torch.tensor(True)}, **kw)
