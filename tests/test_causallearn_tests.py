# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""fisherz / chisq / gsquared: causal-learn-compatible p-values, and a
plug-in-CMI link-strength statistic shared by chisq and gsquared."""

import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, norm

from causalts.ci_tests import create_ci_test


def _offset_data(T=2000):
    # Z has a large nonzero mean, and x and y have nonzero intercepts, so a
    # regression on Z without a constant term leaves Z in the residuals.
    rng = np.random.default_rng(0)
    z = rng.normal(size=T) + 10
    x = -3 + 0.3 * z + 0.5 * rng.normal(size=T)
    y = 20 - 0.5 * z + 0.5 * rng.normal(size=T)
    return np.c_[x, y, z]


def test_fisherz_statistic_matches_parcorr_when_z_has_nonzero_mean():
    data = _offset_data()
    pval, stat = create_ci_test("fisherz", data)(0, 1, [2])
    _, parcorr_stat = create_ci_test("parcorr", data)(0, 1, [2])
    assert abs(stat - parcorr_stat) < 1e-6
    # The p-value comes straight from causal-learn and is unchanged.
    assert abs(pval - 0.3924609094314029) < 1e-9


def test_fisherz_statistic_is_the_partial_correlation_behind_its_pvalue():
    data = _offset_data()
    n = data.shape[0]
    pval, stat = create_ci_test("fisherz", data)(0, 1, [2])

    # Partial correlation from the precision matrix of the correlation
    # matrix, which is what causal-learn's Fisher-Z p-value is built on.
    prec = np.linalg.inv(np.corrcoef(data.T))
    r = -prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])
    assert abs(stat - r) < 1e-9

    # Fisher's z-transform of the reported statistic gives back the p-value.
    z = 0.5 * np.log((1 + stat) / (1 - stat)) * np.sqrt(n - 1 - 3)
    assert abs(pval - 2 * (1 - norm.cdf(abs(z)))) < 1e-9


def test_fisherz_statistic_unconditional_is_pearson_correlation():
    data = _offset_data()
    _, stat = create_ci_test("fisherz", data)(0, 1, [])
    assert abs(stat - np.corrcoef(data[:, 0], data[:, 1])[0, 1]) < 1e-12


def test_fisherz_ignores_a_statistic_cached_before_the_intercept_fix(tmp_path):
    from causalts.ci_tests.causallearn_tests import CausalLearnFisherZ

    data = _offset_data()
    fresh = CausalLearnFisherZ(data, cache_dir=str(tmp_path))
    key = fresh._get_array_hash(0, 1, [2])
    pd.DataFrame(
        [[key, "fisherz", 0.5, -0.49]], columns=["key", "param_hash", "pval", "stats"]
    ).to_csv(fresh.cache_file, index=False)

    _, stat = CausalLearnFisherZ(data, cache_dir=str(tmp_path))(0, 1, [2])
    _, parcorr_stat = create_ci_test("parcorr", data)(0, 1, [2])
    assert abs(stat - parcorr_stat) < 1e-6


def test_fisherz_statistic_does_not_depend_on_the_units_of_z():
    data = _offset_data()
    _, stat = create_ci_test("fisherz", data)(0, 1, [2])
    tiny = data.copy()
    tiny[:, 2] *= 1e-13
    _, tiny_stat = create_ci_test("fisherz", tiny)(0, 1, [2])
    assert abs(stat - tiny_stat) < 1e-6


def test_fisherz_statistic_with_large_scale_float32_z():
    data = _offset_data()
    _, stat = create_ci_test("fisherz", data)(0, 1, [2])
    big = data.astype(np.float32)
    big[:, 2] *= np.float32(1e18)
    _, big_stat = create_ci_test("fisherz", big)(0, 1, [2])
    assert abs(stat - big_stat) < 1e-3


def test_fisherz_drops_a_conditioning_column_collinear_with_others():
    # A ramp and its lagged copy (ramp - 1) span the same space as the ramp
    # with an intercept. The correlation matrix is then singular: causal-learn
    # raised on Linux/OpenBLAS and inverted rounding noise on macOS.
    rng = np.random.default_rng(1)
    T = 400
    ramp = np.arange(T, dtype=float)
    z = rng.normal(size=T)
    x = 0.01 * ramp + 0.5 * z + rng.normal(size=T)
    y = 0.02 * ramp - 0.4 * z + rng.normal(size=T)
    data = np.c_[x, y, z, ramp, ramp - 1.0]
    full = create_ci_test("fisherz", data)(0, 1, [2, 3, 4])
    reduced = create_ci_test("fisherz", data)(0, 1, [2, 3])
    assert full == reduced


def test_fisherz_drops_collinear_float32_columns():
    # Non-integer collinear columns stored in float32 carry ~1e-7 rounding, so
    # a fixed 1e-8 cutoff would keep the redundant one.
    rng = np.random.default_rng(2)
    T = 400
    t = np.arange(T) / T
    z = rng.normal(size=T)
    x = 0.5 * t + 0.5 * z + rng.normal(size=T)
    y = -0.3 * t - 0.4 * z + rng.normal(size=T)
    data = np.c_[x, y, z, t, 0.7 * t + 0.1].astype(np.float32)
    full = create_ci_test("fisherz", data)(0, 1, [2, 3, 4])
    reduced = create_ci_test("fisherz", data)(0, 1, [2, 3])
    assert full == reduced


# --- chisq / gsquared: the statistic is the plug-in CMI in nats -------------

CATEGORICAL = [("chisq", "chisq"), ("gsquared", "gsq")]


def _oracle_cmi(data, X, Y, Z):
    """Plug-in CMI and df from explicit per-stratum count tables."""
    strata = {}
    for row in data:
        strata.setdefault(tuple(row[list(Z)]), []).append((row[X], row[Y]))
    stat, df = 0.0, 0
    for pairs in strata.values():
        cells = Counter(pairs)
        nx = Counter(a for a, _ in pairs)
        ny = Counter(b for _, b in pairs)
        if len(nx) < 2 or len(ny) < 2:
            continue
        df += (len(nx) - 1) * (len(ny) - 1)
        for (a, b), c in cells.items():
            stat += c * math.log(c * len(pairs) / (nx[a] * ny[b]))
    return stat / len(data), df


def _rows(table, z=None):
    """Expand a count table into rows of (x, y[, z])."""
    rows = [[i, j] for (i, j), c in np.ndenumerate(np.asarray(table)) for _ in range(c)]
    return np.array([r + ([z] if z is not None else []) for r in rows])


def _direct_pvalue(cl_method, data, X, Y, Z):
    pytest.importorskip("causallearn")
    from causallearn.utils.cit import Chisq_or_Gsq

    return float(Chisq_or_Gsq(data, cl_method)(X, Y, list(Z)))


def _dependent(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 3, n)
    y = np.where(rng.random(n) < 0.6, x, rng.integers(0, 3, n))
    return np.c_[x, y, rng.integers(0, 2, n), rng.integers(0, 3, n)]


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_exact_unconditional_value(method, cl_method):
    data = _rows([[30, 20], [20, 30]])
    pval, stat = create_ci_test(method, data)(0, 1, [])
    assert abs(stat - 0.0201355135506889) < 1e-12
    assert pval == _direct_pvalue(cl_method, data, 0, 1, [])


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_pools_strata_over_all_rows(method, cl_method):
    # Stratum B (X constant) is degenerate but its 10 rows count in n = 30.
    data = np.r_[_rows([[10, 0], [0, 10]], z=0), _rows([[5, 5]], z=1)]
    pval, stat = create_ci_test(method, data)(0, 1, [2])
    assert abs(stat - 20 / 30 * math.log(2)) < 1e-12
    assert abs(stat - 0.462098120373297) < 1e-12
    assert pval == _direct_pvalue(cl_method, data, 0, 1, [2])


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_matches_oracle_on_random_data(method, cl_method):
    labels = np.array([3.1, 3.5, 3.9])  # int() would merge all three
    mid = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        data = labels[rng.integers(0, 3, (70, 4))]
        for Z in ([], [2], [2, 3]):
            pval, stat = create_ci_test(method, data)(0, 1, Z)
            expected, df = _oracle_cmi(data, 0, 1, Z)
            assert abs(stat - expected) < 1e-12
            assert pval == _direct_pvalue(cl_method, data, 0, 1, Z)
            if method == "gsquared":
                ref = chi2.sf(2 * len(data) * stat, df) if df > 0 else 1.0
                assert abs(pval - ref) < 1e-10
            mid += 0.05 < pval < 0.95
    assert mid >= 10  # p-values away from 0 and 1


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
@pytest.mark.parametrize(
    "case",
    ["single_row", "x_constant", "y_constant", "zero_cell", "all_degenerate"],
)
def test_categorical_statistic_degenerate_strata(method, cl_method, case):
    informative = _rows([[8, 2], [3, 7]], z=0)
    other = {
        "single_row": np.array([[1, 0, 1]]),
        "x_constant": _rows([[4, 6]], z=1),
        "y_constant": _rows([[4], [6]], z=1),
        # The empty (1, 1) cell has positive row and column margins: kept.
        "zero_cell": _rows([[3, 4], [5, 0]], z=1),
        "all_degenerate": _rows([[4, 6]], z=1),
    }[case]
    if case == "all_degenerate":
        informative = _rows([[4], [6]], z=0)
    data = np.r_[informative, other]
    pval, stat = create_ci_test(method, data)(0, 1, [2])
    expected, df = _oracle_cmi(data, 0, 1, [2])
    assert abs(stat - expected) < 1e-12
    assert pval == _direct_pvalue(cl_method, data, 0, 1, [2])
    if case == "zero_cell":
        assert df == 2
    elif case == "all_degenerate":
        assert (pval, stat) == (1.0, 0.0)
    else:
        assert df == 1
        # Only the informative stratum contributes, divided by all rows.
        alone, _ = _oracle_cmi(informative, 0, 1, [2])
        assert abs(stat - alone * len(informative) / len(data)) < 1e-12


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_ignores_constant_conditioning_column(method, cl_method):
    data = _dependent()
    data[:, 2] = 7
    assert create_ci_test(method, data)(0, 1, [2]) == pytest.approx(
        create_ci_test(method, data)(0, 1, []), abs=1e-12
    )
    assert create_ci_test(method, data)(0, 1, [2, 3]) == pytest.approx(
        create_ci_test(method, data)(0, 1, [3]), abs=1e-12
    )


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_is_monotone_in_dependence(method, cl_method):
    tables = [[[25, 25], [25, 25]], [[30, 20], [20, 30]], [[40, 10], [10, 40]]]
    results = [create_ci_test(method, _rows(t))(0, 1, []) for t in tables]
    pvals, stats = zip(*results)
    assert stats[0] == 0.0
    assert stats[0] < stats[1] < stats[2]
    assert pvals[0] > pvals[1] > pvals[2]


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_null_scale(method, cl_method):
    ratios = []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        x = rng.integers(0, 3, 6000)
        y = rng.integers(0, 3, 6000)
        z = rng.integers(0, 4, 6000)
        data = np.c_[x, y, z]
        _, stat = create_ci_test(method, data)(0, 1, [2])
        _, df = _oracle_cmi(data, 0, 1, [2])
        assert df == 16
        ratios.append(2 * len(data) * stat / df)
    assert 0.8 < np.mean(ratios) < 1.2


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_invariances(method, cl_method):
    data = _dependent()

    def run(d, X=0, Y=1, Z=(2, 3)):
        return create_ci_test(method, d)(X, Y, Z)

    base = run(data)
    assert base[1] > 0
    assert run(data, 1, 0) == pytest.approx(base, abs=1e-12)
    perm = np.random.default_rng(1).permutation(len(data))
    assert run(data[perm]) == pytest.approx(base, abs=1e-12)
    assert run(data, Z=[3, 2]) == pytest.approx(base, abs=1e-12)
    assert run(data, Z=np.array([2, 3])) == pytest.approx(base, abs=1e-12)

    # Fractional labels that collide under int(), and integers that collide
    # as float64.
    frac = np.array([2.9, 2.1, 2.5])[data]
    assert run(frac) == pytest.approx(base, abs=1e-12)
    big = np.array([2**53 + 1, 2**53, 2**53 + 2], dtype=np.int64)[data]
    assert len(np.unique(big[:, 0].astype(np.float64))) < 3
    assert run(big) == pytest.approx(base, abs=1e-12)

    uncond = run(data, Z=[])
    assert uncond[1] > 0
    assert run(data, Z=None) == uncond
    assert run(data, Z=np.array([], dtype=int)) == uncond


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_follows_data_reassignment(method, cl_method):
    a, b = _dependent(300, seed=0), _dependent(120, seed=1)
    fresh_a = create_ci_test(method, a)(0, 1, [2])
    fresh_b = create_ci_test(method, b)(0, 1, [2])
    assert fresh_a != fresh_b

    delayed = create_ci_test(method, None)
    delayed.set_data(b)
    assert delayed(0, 1, [2]) == pytest.approx(fresh_b, abs=1e-12)

    test = create_ci_test(method, a)
    assert test(0, 1, [2]) == pytest.approx(fresh_a, abs=1e-12)
    test.set_data(b)
    assert test(0, 1, [2]) == pytest.approx(fresh_b, abs=1e-12)
    test.data = a
    assert test(0, 1, [2]) == pytest.approx(fresh_a, abs=1e-12)


@pytest.mark.parametrize("method, cl_method", CATEGORICAL)
def test_categorical_statistic_cache(method, cl_method, tmp_path, monkeypatch):
    from causalts.ci_tests import causallearn_tests

    cls = {
        "chisq": causallearn_tests.CausalLearnChisq,
        "gsquared": causallearn_tests.CausalLearnGsq,
    }[method]
    data = _dependent()
    expected, _ = _oracle_cmi(data, 0, 1, [2])
    assert expected > 0.1

    first = cls(data, cache_dir=str(tmp_path))
    key = first._get_array_hash(0, 1, [2])
    old = [key, method, 0.25, 0.0]
    pd.DataFrame([old], columns=["key", "param_hash", "pval", "stats"]).to_csv(
        first.cache_file, index=False
    )

    test = cls(data, cache_dir=str(tmp_path))  # loads the pre-fix row
    pval, stat = test(0, 1, [2])
    assert abs(stat - expected) < 1e-12
    assert pval == _direct_pvalue(cl_method, data, 0, 1, [2])

    def fail(*args, **kwargs):
        raise AssertionError("recomputed a cached result")

    monkeypatch.setattr(test, "_compute", fail)
    assert test(0, 1, [2]) == (pval, stat)

    test.flush_cache()
    rows = pd.read_csv(test.cache_file)
    assert list(rows.columns) == ["key", "param_hash", "pval", "stats"]
    assert rows.iloc[0].tolist() == old
    new = rows[rows["param_hash"] == f"{method}-cmi-native-v1"]
    assert len(new) == 1 and new["key"].iloc[0] == key
    assert new["pval"].iloc[0] == pytest.approx(pval, rel=1e-12, abs=1e-300)
    assert new["stats"].iloc[0] == pytest.approx(stat, rel=1e-12)

    reloaded = cls(data, cache_dir=str(tmp_path))
    monkeypatch.setattr(reloaded, "_compute", fail)
    assert reloaded(0, 1, [2]) == pytest.approx((pval, stat), rel=1e-12, abs=1e-300)


def test_plugin_cmi_puts_repeated_nans_in_one_category():
    # causal-learn encodes every NaN as one category; the statistic must too,
    # or gsquared's statistic stops matching its p-value.
    from causalts.ci_tests.causallearn_tests import _plugin_cmi

    d = np.array([[0, 0], [0, 0], [1, 1], [1, 1], [np.nan, 0], [np.nan, 1]], float)
    stat, df = _plugin_cmi(d, 0, 1, [])
    assert stat == pytest.approx(2 / 3 * np.log(2))
    assert df == 2


@pytest.mark.parametrize("name", ["chisq", "gsquared", "fisherz"])
@pytest.mark.parametrize("which", ["X", "Y"])
def test_x_or_y_in_the_conditioning_set_is_refused(name, which):
    # As in causal-learn: an overlapping query is a caller bug, not a
    # (cached) independence result that would drop an edge.
    rng = np.random.default_rng(0)
    data = rng.integers(0, 3, (100, 3)).astype(float)
    if name == "fisherz":
        data = data + rng.standard_normal(data.shape)
    ci = create_ci_test(name, data)
    with pytest.raises(AssertionError, match="X, Y cannot be in condition_set"):
        ci(0, 1, [2, 0 if which == "X" else 1])


@pytest.mark.parametrize("name", ["chisq", "gsquared", "fisherz"])
def test_pickled_tests_keep_answering(name):
    import pickle

    rng = np.random.default_rng(1)
    data = rng.integers(0, 3, (120, 4)).astype(float)
    if name == "fisherz":
        data = data + rng.standard_normal(data.shape)
    fresh = create_ci_test(name, data)
    want = fresh(0, 1, [2])

    unused = pickle.loads(pickle.dumps(create_ci_test(name, data)))
    assert unused(0, 1, [2]) == want
    used = pickle.loads(pickle.dumps(fresh))
    assert used(0, 3, [2]) == create_ci_test(name, data)(0, 3, [2])

    # An object pickled before the code / correlation caches existed.
    old = create_ci_test(name, data)
    for attr in ("_coded", "_corr"):
        old.__dict__.pop(attr, None)
    old = pickle.loads(pickle.dumps(old))
    assert old(0, 1, [2]) == want

    # causal-ts 0.29.0 kept causal-learn's test object; loading drops it, so
    # a re-pickled object no longer needs causal-learn (a stand-in here).
    old = create_ci_test(name, data)
    old.__dict__.update(_cl_test={"stand-in": 1}, _cl_data_id=123)
    old = pickle.loads(pickle.dumps(old))
    assert not hasattr(old, "_cl_test") and not hasattr(old, "_cl_data_id")
    assert old(0, 1, [2]) == want


@pytest.mark.parametrize("name", ["chisq", "gsquared", "fisherz"])
def test_a_generator_conditioning_set_is_not_used_up(name):
    # The X/Y check must not consume a one-shot iterable, which would turn the
    # conditional test into the unconditional one.
    rng = np.random.default_rng(0)
    d = rng.integers(0, 3, (300, 3)).astype(float)
    d[:, 1] = (d[:, 0] + d[:, 2]) % 3
    if name == "fisherz":
        d = d + 0.1 * rng.standard_normal(d.shape)
    want = create_ci_test(name, d)(0, 1, [2])
    assert create_ci_test(name, d)(0, 1, (c for c in [2])) == want
    assert want != create_ci_test(name, d)(0, 1, [])


def test_plugin_cmi_follows_the_tests_canonical_layout():
    from causalts.ci_tests.causallearn_tests import _plugin_cmi

    rng = np.random.default_rng(3)
    d = rng.integers(0, 4, (200, 5)).astype(float)
    want = create_ci_test("gsquared", d)(1, 3, [4, 0])[1]
    assert _plugin_cmi(d, 3, 1, np.array([4, 0]))[0] == want
    assert _plugin_cmi(d, 1, 3, [0, 4])[0] == want
    with pytest.raises(AssertionError, match="X, Y cannot be in condition_set"):
        _plugin_cmi(d, 1, 3, [3])


def _cl_pvalue(data, method, X, Y, S):
    cit = pytest.importorskip("causallearn.utils.cit")
    return float(cit.CIT(data, method)(X, Y, S))


@pytest.mark.parametrize("name", ["chisq", "gsquared"])
@pytest.mark.parametrize("labels", ["negative ints", "bool", "uint64 above 2**63"])
def test_category_types_match_causallearn_exactly(name, labels):
    rng = np.random.default_rng(5)
    codes = rng.integers(0, 3, (240, 4))
    codes[:, 1] = (codes[:, 0] + rng.integers(0, 2, 240)) % 3
    if labels == "negative ints":
        d = codes - 7
    elif labels == "bool":
        d = codes % 2 == 1
    else:
        d = (codes.astype(np.uint64) * np.uint64(2**62)) + np.uint64(2**63 - 1)
    method = {"chisq": "chisq", "gsquared": "gsq"}[name]
    ours = create_ci_test(name, d)
    for X, Y, S in [(0, 1, []), (1, 0, [3, 2]), (0, 2, [1])]:
        assert ours(X, Y, S)[0] == _cl_pvalue(d, method, X, Y, S), (X, Y, S)


@pytest.mark.parametrize("name", ["chisq", "gsquared"])
def test_causallearns_high_cardinality_branch_matches_exactly(name):
    # causal-learn counts through np.unique once prod(cardinalities) >= 1e5.
    rng = np.random.default_rng(6)
    d = rng.integers(0, 8, (500, 8)).astype(float)
    d[:, 1] = (d[:, 0] + rng.integers(0, 2, 500)) % 8
    method = {"chisq": "chisq", "gsquared": "gsq"}[name]
    ours = create_ci_test(name, d)
    for X, Y, S in [(0, 1, [2, 3, 4]), (1, 0, [7, 6, 5, 4, 3, 2])]:
        assert ours(X, Y, S)[0] == _cl_pvalue(d, method, X, Y, S), (X, Y, S)


@pytest.mark.parametrize("name", ["chisq", "gsquared"])
def test_strata_stay_apart_where_causallearns_key_overflows(name):
    """A deliberate divergence: with 65 binary conditioning columns
    causal-learn's int64 stratum key wraps and merges strata; ours keeps them
    apart and equals causal-learn on one column holding the strata."""
    rng = np.random.default_rng(7)
    n, k = 400, 65
    patterns = rng.integers(0, 2, (4, k - 1))
    patterns[0], patterns[1] = 0, 1  # so every column takes both values
    S = np.column_stack([rng.integers(0, 2, n), patterns[rng.integers(0, 4, n)]])
    x = rng.integers(0, 2, n)
    y = (x + S[:, 0] + rng.integers(0, 2, n)) % 2
    d = np.column_stack([x, y, S]).astype(float)
    cond = list(range(2, 2 + k))
    strata = np.unique(S, axis=0, return_inverse=True)[1].ravel()
    collapsed = np.column_stack([x, y, strata]).astype(float)
    method = {"chisq": "chisq", "gsquared": "gsq"}[name]
    ours = create_ci_test(name, d)(0, 1, cond)[0]
    assert ours == _cl_pvalue(collapsed, method, 0, 1, [2])
    assert ours != _cl_pvalue(d, method, 0, 1, cond)  # causal-learn merges strata


@pytest.mark.parametrize(
    "name, old_row",
    [
        # What causal-ts 0.29.0 (causal-learn 0.1.4.8 backed) cached for the
        # overflow query below; the native test keeps the strata apart.
        ("chisq", (0.6030001873352278, 0.007567363056001565)),
        ("gsquared", (0.6010315046205554, 0.007567363056001565)),
    ],
)
def test_rows_cached_by_the_causallearn_backed_release_are_not_reused(
    name, old_row, tmp_path
):
    rng = np.random.default_rng(7)  # the overflow test's data
    n, k = 400, 65
    patterns = rng.integers(0, 2, (4, k - 1))
    patterns[0], patterns[1] = 0, 1
    S = np.column_stack([rng.integers(0, 2, n), patterns[rng.integers(0, 4, n)]])
    x = rng.integers(0, 2, n)
    y = (x + S[:, 0] + rng.integers(0, 2, n)) % 2
    d = np.column_stack([x, y, S]).astype(float)
    cond = list(range(2, 2 + k))

    fresh = create_ci_test(name, d)(0, 1, cond)
    assert fresh[0] != old_row[0]
    seeded = create_ci_test(name, d, cache_dir=str(tmp_path))
    key = seeded._get_array_hash(0, 1, cond)
    pd.DataFrame(
        [[key, f"{name}-cmi", *old_row]],
        columns=["key", "param_hash", "pval", "stats"],
    ).to_csv(seeded.cache_file, index=False)
    assert create_ci_test(name, d, cache_dir=str(tmp_path))(0, 1, cond) == fresh
