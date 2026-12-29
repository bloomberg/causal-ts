# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The NumPy distance correlation (``causalts.utils._dcor``) against reference
values from the ``dcor`` package, and Cedar / ``import causalts`` without
``dcor`` installed.

``tests/golden/dcor_reference.json`` holds ``dcor`` 0.7's values for the cases
built in ``tests/golden/dcor_reference_gen.py`` (see there to regenerate), on
inputs pinned in ``tests/golden/dcor_reference_inputs.npz``;
causalts does not depend on ``dcor``. With ``dcor`` installed, the same cases
are also compared against it directly."""

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from causalts.utils import _dcor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_DIR = Path(__file__).parent / "golden"
sys.path.insert(0, str(GOLDEN_DIR))
import dcor_reference_gen as gen  # noqa: E402

_REFERENCE = json.loads((GOLDEN_DIR / "dcor_reference.json").read_text())
GOLDEN = _REFERENCE["values"]


def _pinned_cases():
    """The generator's cases with the inputs dcor saw: pinned arrays from the
    ``.npz``, so a change in NumPy's RNG streams cannot move them."""
    out = gen.cases()
    with np.load(gen.INPUTS) as pinned:
        for case, (_, _, stats) in out.items():
            if case not in gen.REBUILT:
                out[case] = (pinned[f"{case}/x"], pinned[f"{case}/y"], stats)
    return out


CASES = _pinned_cases()
STAT_CASES = [(case, s) for case, (_, _, stats) in CASES.items() for s in stats]
STAT_IDS = [f"{case}-{s}" for case, s in STAT_CASES]
OURS = {
    "u": _dcor.u_distance_correlation_sqr,
    "b": _dcor.distance_correlation,
    "p": _dcor.distance_correlation_t_test,
}
ATOL = 1e-12


def _tol(stat, x):
    """The largest gap to ``dcor`` 0.7 is ~8e-14 on the scores and ~1e-11 on
    the p-values, and ~3e-11 at n <= 5, where the U-centred variances nearly
    cancel (n = 4 has a single degree of freedom) so heavy-tailed draws lose a
    few more digits in dcor and here alike. Below n = 4 the unbiased score is
    NaN and the biased one is benign, so 1e-12 still applies there. The p-value
    tolerance also absorbs sqrt(df) ~ n / sqrt(2) scaling the score's rounding
    into the t statistic."""
    return 1e-9 if stat == "p" or 4 <= np.size(x) <= 5 else ATOL


def _assert_matches(case, stat, want):
    x, y, _ = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # short-input RuntimeWarning, tested below
        got = OURS[stat](x, y)
    if np.isnan(want):
        assert np.isnan(got), (case, stat, got)
    elif case.startswith("const-"):  # exactly 0
        assert got == want, (case, stat, got, want)
    else:
        assert got == pytest.approx(want, abs=_tol(stat, x))


@pytest.fixture(scope="module")
def dcor():
    return pytest.importorskip("dcor")


@pytest.fixture(params=["numba", "numpy"])
def path(request, monkeypatch):
    """Run a test on the numba kernel and on the NumPy merge fallback."""
    if request.param == "numba":
        pytest.importorskip("numba")
        xs = np.arange(4.0)
        assert _dcor._CONCORDANT(xs, np.arange(4), xs, np.zeros(4)), "no kernel"
    else:
        monkeypatch.setattr(_dcor, "_CONCORDANT", lambda *args: False)
    return request.param


@pytest.mark.parametrize("n", [1, 2, 3, 8, 101, 1000])
def test_kernel_matches_numpy_merge(n):
    """The Fenwick-tree kernel and the NumPy merge give the same concordant sum,
    with and without ties in x and y."""
    pytest.importorskip("numba")
    rng = np.random.default_rng(n)
    for x, y in [
        (rng.standard_normal(n), rng.standard_normal(n)),
        (np.round(rng.standard_normal(n)), np.round(rng.standard_normal(n))),
    ]:
        ox = np.argsort(x, kind="stable")
        xs, ys = x[ox], y[ox]
        y_rank = np.empty(n, dtype=np.int64)
        y_rank[np.argsort(ys, kind="stable")] = np.arange(n)
        out = np.zeros(n)
        assert _dcor._CONCORDANT(xs, y_rank, ys, out)
        want = _dcor._concordant_numpy(xs, y_rank, ys)
        assert np.sum(out) == pytest.approx(want, rel=1e-13, abs=1e-12)


@pytest.mark.parametrize("case", gen.REBUILT)
def test_rebuilt_inputs_are_the_ones_dcor_saw(case):
    """Cases too big to pin are rebuilt from NumPy's RNG; their reference
    values only hold for the same draws."""
    got = gen.draws_summary(*gen.DRAWS[case]())
    want = _REFERENCE["draws_summary"][case]
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12), (
        f"{case}: NumPy's RNG stream changed; regenerate the reference "
        "(see tests/golden/dcor_reference_gen.py)"
    )


@pytest.mark.parametrize("case,stat", STAT_CASES, ids=STAT_IDS)
def test_matches_dcor_reference(path, case, stat):
    """Random, dependent, tied, heavy-tailed, short, constant, non-finite and
    T = 20000 inputs against the stored ``dcor`` values."""
    v = GOLDEN[case][stat]
    _assert_matches(case, stat, float("nan") if v == "nan" else float.fromhex(v))


@pytest.mark.parametrize("case,stat", STAT_CASES, ids=STAT_IDS)
def test_matches_live_dcor(path, dcor, case, stat):
    """The same cases against an installed ``dcor`` (skipped without it)."""
    x, y, _ = CASES[case]
    fn = {
        "u": dcor.u_distance_correlation_sqr,
        "b": dcor.distance_correlation,
        "p": lambda a, b: dcor.independence.distance_correlation_t_test(a, b).pvalue,
    }[stat]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dcor's numba fallback / divide warnings
        want = float(fn(x, y))
    _assert_matches(case, stat, want)


@pytest.mark.parametrize("n", [4, 5, 10])
@pytest.mark.parametrize("which", gen.CONSTANT_WHICH)
def test_constant_input_t_test_is_half(path, n, which):
    assert _dcor.distance_correlation_t_test(*gen.constant_input(n, which)) == 0.5


@pytest.mark.parametrize("n", [4, 5, 10, 100])
@pytest.mark.parametrize("which", ["x", "y", "both"])
def test_inexact_constant_gives_zero(path, n, which):
    """A constant that is not a binary fraction still scores 0 (``dcor``'s AVL
    path can return rounding noise over rounding noise there, e.g. 5.1)."""
    x, y = gen.constant_case(n, which, 0.1, -3.7)
    assert _dcor.u_distance_correlation_sqr(x, y) == 0.0
    assert _dcor.distance_correlation(x, y) == 0.0


@pytest.mark.parametrize("n", gen.SHORT_NS)
def test_short_input_warnings(path, n):
    """Below four points the unbiased score is nan with a RuntimeWarning; the
    biased estimator is defined there and does not warn."""
    x, y = gen.short_input(n)
    with pytest.warns(RuntimeWarning):
        assert np.isnan(_dcor.u_distance_correlation_sqr(x, y))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(_dcor.distance_correlation(x, y))


def test_short_input_warning_follows_errstate():
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(_dcor.u_distance_correlation_sqr([1.0, 2.0], [3.0, 1.0]))


def test_nonfinite_input_t_test_gives_nan(path):
    assert np.isnan(_dcor.distance_correlation_t_test(*gen.nonfinite_input()))


def _naive_u(x, y):
    """O(T^2) U-centred reference on centred data."""
    n = x.size

    def uc(v):
        m = np.abs(v[:, None] - v[None, :])
        r = m.sum(1)
        u = m - r[:, None] / (n - 2) - r[None, :] / (n - 2)
        u += m.sum() / ((n - 1) * (n - 2))
        np.fill_diagonal(u, 0)
        return u

    a, b = uc(x - x.mean()), uc(y - y.mean())
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())


def _naive_v(x, y):
    """O(T^2) biased (double-centred) distance correlation."""

    def dc(v):
        m = np.abs(v[:, None] - v[None, :])
        return m - m.mean(0) - m.mean(1)[:, None] + m.mean()

    a, b = dc(x - np.median(x)), dc(y - np.median(y))
    return np.sqrt(max((a * b).mean(), 0.0) / np.sqrt((a * a).mean() * (b * b).mean()))


def test_dominant_point_keeps_precision(path):
    """One shared extreme point: the fast terms cancel badly here (the unbiased
    score came out 0.334, and dcor gives 0.419), so the direct fallback must
    give the 70-digit value 0.50866..., and the t-test stays below 0.05."""
    rng = np.random.default_rng(532)
    x, y = rng.normal(size=(2, 8))
    x[0] = y[0] = 2e7
    got = _dcor.u_distance_correlation_sqr(x, y)
    assert got == pytest.approx(0.5086611066414964, abs=1e-9)
    assert _dcor.distance_correlation_t_test(x, y) < 0.05


@pytest.mark.parametrize("n", [5, 16, 50, 300, 1000])
@pytest.mark.parametrize("shared", [True, False])
def test_outlier_samples_match_direct(path, n, shared):
    """Outliers from 1e2 to 1e8: unbiased and biased scores match the O(T^2)
    computation (the fast terms alone were off by up to ~0.1 here). Float64
    itself limits any method to about 1e-16 * outlier (checked against a
    70-digit reference), hence the tolerance."""
    rng = np.random.default_rng(n + shared)
    for big in (1e2, 1e5, 1e8):
        x, y = rng.standard_normal((2, n))
        x[0] = big
        y[0 if shared else 1] = big / 3
        tol = max(1e-10, 1e-16 * big)
        u = _dcor.u_distance_correlation_sqr(x, y)
        assert u == pytest.approx(_naive_u(x, y), abs=tol)
        assert _dcor.distance_correlation(x, y) == pytest.approx(
            _naive_v(x, y), abs=tol
        )


def test_well_conditioned_samples_skip_the_direct_path(monkeypatch):
    """Normal, dependent and AR data stay on the O(T log T) path."""

    def boom(*args):
        raise AssertionError("direct fallback on well-conditioned data")

    monkeypatch.setattr(_dcor, "_dcov_direct", boom)
    rng = np.random.default_rng(11)
    for n in (8, 100, 1000, 5000):
        x, e = rng.standard_normal((2, n))
        _dcor.u_distance_correlation_sqr(x, e)
        _dcor.u_distance_correlation_sqr(x, np.sin(2 * x) + 0.3 * e)
        w = np.cumsum(e)
        _dcor.distance_correlation(w, np.r_[0.0, w[:-1]] + 0.1 * x)


@pytest.mark.parametrize("unbiased", [True, False])
def test_direct_fallback_blocks_agree(monkeypatch, unbiased):
    """Row blocks of the direct fallback sum to the single-block result."""
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal((2, 257))
    whole = _dcor._dcov_direct(x, y, unbiased)
    monkeypatch.setattr(_dcor, "_DIRECT_BLOCK", 600)  # 2-row blocks, last ragged
    np.testing.assert_allclose(_dcor._dcov_direct(x, y, unbiased), whole, rtol=1e-12)


def _no_direct(monkeypatch):
    def boom(*args):
        raise AssertionError("direct O(T^2) fallback ran")

    monkeypatch.setattr(_dcor, "_dcov_direct", boom)


@pytest.mark.parametrize("n", [4, 5, 9, 50, 100000])
def test_u_degenerate_samples_score_zero(monkeypatch, n):
    """All values equal but one below and/or one above: the U-centred matrix is
    identically zero, so the score is 0 (not rounding noise normalised to 1)
    and the t-test gives 0.5, at any length and without the O(T^2) path."""
    _no_direct(monkeypatch)
    rng = np.random.default_rng(n)
    for below, above in [(None, 0), (0, None), (0, n - 1), (n // 2, 1)]:
        x = np.full(n, 2.0)
        if below is not None:
            x[below] = -3.0
        if above is not None:
            x[above] = 7.5
        assert _dcor.u_distance_correlation_sqr(x, x) == 0.0
        assert _dcor.u_distance_correlation_sqr(x, rng.standard_normal(n)) == 0.0
        assert _dcor.distance_correlation_t_test(x, x) == 0.5
    assert _dcor.distance_correlation(x, x) == pytest.approx(1.0)  # V-centred: not 0


def test_u_degenerate_rule_is_exact():
    """The rule matches a 50-digit check of the U-centred variance on every
    sample of 4 to 6 points with values in {0, 1, 2, 5}."""
    import itertools
    from decimal import Decimal, getcontext

    getcontext().prec = 50

    def uvar(v):
        n = len(v)
        m = [[abs(Decimal(a) - Decimal(b)) for b in v] for a in v]
        r = [sum(row) for row in m]
        t = sum(r)
        return sum(
            (m[i][j] - r[i] / (n - 2) - r[j] / (n - 2) + t / ((n - 1) * (n - 2))) ** 2
            for i in range(n)
            for j in range(n)
            if i != j
        )

    for n in (4, 5, 6):
        for v in itertools.product([0, 1, 2, 5], repeat=n):
            if min(v) == max(v) or v[0] != min(v):
                continue
            zero = uvar(v) < Decimal("1e-40")
            assert zero == _dcor._u_degenerate(np.array(v, dtype=float)), v


def test_two_points_apart_on_one_side_keep_their_dependence(path):
    """Two points above the rest are not degenerate, however small the gap
    between them: self-correlation is 1 (a noise floor once zeroed it)."""
    x = np.zeros(10000)
    x[:2] = [1.0, 1e-8]
    assert _dcor.u_distance_correlation_sqr(x, x) == pytest.approx(1.0, abs=1e-9)
    assert _dcor.distance_correlation_t_test(x, x) < 1e-6


@pytest.mark.parametrize("n", [5000, 20000])
def test_ties_after_an_outlier_keep_precision(path, n):
    """Many tied small values summed after an outlier's large one lost a few
    hundred ulps in plain running sums, amplified to 2e-8 of the score (dcor
    itself is off by 6.5e-9 at n=5000)."""
    x = (np.arange(n) < 0.8 * n) * 0.7
    x[0] = -5600.0
    assert _dcor.u_distance_correlation_sqr(x, x) == pytest.approx(1.0, abs=1e-9)


def test_tiny_variation_next_to_an_outlier_is_resolved(path):
    """Apart from one point, the samples vary by 1e-17: float64 centring
    turned that into a score of 1 (p = 0), later 0 with a warning, for a true
    -1/6. The double-double direct path gets -1/6."""
    x = np.array([1, 1e-17, 0, 0, 0, 0, 0, 0.0])
    y = np.array([1, 0, 1e-17, 0, 0, 0, 0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _dcor.u_distance_correlation_sqr(x, y) == pytest.approx(
            -1 / 6, abs=1e-14
        )
        assert _dcor.distance_correlation_t_test(x, y) > 0.5


def test_unresolvable_variation_is_nan_not_zero(path):
    """At 1e-25 next to 1 not even double-double certifies the tolerance: the
    score is nan with a warning (0 would read as measured independence), and
    so is the t-test."""
    x = np.array([1, 1e-25, 0, 0, 0, 0, 0, 0.0])
    y = np.array([1, 0, 1e-25, 0, 0, 0, 0, 0.0])
    with pytest.warns(RuntimeWarning, match="double-double"):
        assert np.isnan(_dcor.u_distance_correlation_sqr(x, y))
    with pytest.warns(RuntimeWarning, match="double-double"):
        assert np.isnan(_dcor.distance_correlation_t_test(x, y))


def _exact_u(x, y):
    """Exact unbiased squared dcor: the samples times one power of two are
    integers, so the U-centred matrices times (n-1)(n-2) are exact Python ints;
    only the final ratio is rounded (50-digit Decimal)."""
    from decimal import Decimal, localcontext
    from fractions import Fraction

    def centred(v):
        v = np.asarray(v)
        exact = int if v.dtype.kind in "iu" else float  # big ints as they are
        fr = [Fraction(exact(t)) for t in v]
        den = max(f.denominator for f in fr)
        a = [int(f * den) for f in fr]
        n = len(a)
        d = [[abs(p - q) for q in a] for p in a]
        r = [sum(row) for row in d]
        t = sum(r)
        k = (n - 1) * (n - 2)
        return [
            k * d[i][j] - (n - 1) * (r[i] + r[j]) + t
            for i in range(n)
            for j in range(n)
            if i != j
        ]

    a, b = centred(x), centred(y)
    cov = sum(p * q for p, q in zip(a, b))
    vx, vy = sum(p * p for p in a), sum(q * q for q in b)
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal(cov) / (Decimal(vx) * Decimal(vy)).sqrt())


@pytest.mark.parametrize("n", [30, 80])
@pytest.mark.parametrize("big", [1e10, 1e12, 1e14, 1e16])
def test_mixed_scale_outliers_match_exact(path, n, big):
    """One extreme point in x and another in y: float64 centring in the direct
    path was silently off by up to 2e-6 at 1e12 and, from 1e14, scored 0 with
    a warning for a true 0.5-0.75. Against exact integer arithmetic, with no
    warning, and the t-test p agrees to the same precision."""
    from scipy.stats import t as t_dist

    rng = np.random.default_rng(n)
    x = rng.standard_normal(n)
    y = x + 0.5 * rng.standard_normal(n)
    x[0], y[1] = big, -big / 3
    want = _exact_u(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _dcor.u_distance_correlation_sqr(x, y)
        p = _dcor.distance_correlation_t_test(x, y)
    assert got == pytest.approx(want, abs=1e-12)
    t_stat, df = _dcor.u_distance_correlation_t_statistic(want, n)
    assert p == pytest.approx(1 - t_dist.cdf(t_stat, df=df), abs=1e-10)


def test_direct_path_matches_exact_on_adversarial_samples():
    """The direct path alone, on its own inputs (the samples scaled by a power
    of two), against exact arithmetic: clustered outliers, ties after
    outliers, far-from-zero data and tiny spread next to a large value."""
    rng = np.random.default_rng(123)
    cases = []
    x, y = rng.standard_normal((2, 40))
    x[[3, 7]] = [3e15, 3e15 + 1.5]  # two outliers 1.5 apart
    y[3] = -3e15
    cases.append((x, y))
    x, y = np.round(rng.standard_normal(40)), rng.integers(0, 3, 40) / 3
    x[0] = 7e13
    cases.append((x, y))
    x, y = rng.standard_normal((2, 40))
    cases.append((x + 4e11, y - 2e9))
    x = rng.integers(0, 3, 40) * 1e-14
    x[0] = 1.0
    y = rng.standard_normal(40)
    y[5] = -1e12
    cases.append((x, y))
    for x, y in cases:
        cov, vx, vy, rel = _dcor._dcov_direct(
            _dcor._pow2_scale(x), _dcor._pow2_scale(y), True
        )
        assert rel < 1e-10
        assert _dcor._ratio(cov, vx, vy) == pytest.approx(_exact_u(x, y), abs=1e-14)


@pytest.mark.parametrize(
    "n,value,outlier", [(200000, 0.3, -26000.0), (10**6, 0.1, -17000.0)]
)
def test_long_ties_after_an_outlier_keep_precision(path, n, value, outlier):
    """BLAS dot products drifted by 1e-8 of the score here; pairwise sums.
    Past ``_DIRECT_MAX_N`` the score is within the tolerance (1e-9 at 1e6
    points) or warns: NumPy 2.2's pairwise sums round differently, leaving it
    2.6e-9 off, flagged by the twin check."""
    if path == "numpy" and n > 200000:
        pytest.skip("covered on the numba path; slow in plain NumPy")
    x = (np.arange(n) < n // 2) * value
    x[0] = outlier
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _dcor.u_distance_correlation_sqr(x, x)
    warned = any("too long to recompute" in str(w.message) for w in caught)
    assert got == pytest.approx(1.0, abs=5e-9 if warned else _dcor._tolerance(n))


def test_split_cumsum_segments_are_accurate():
    """Segment sums from ``_split_cumsum`` match exact rational sums."""
    from fractions import Fraction

    rng = np.random.default_rng(4)
    v = np.r_[1e8, rng.standard_normal(500) * 1e-3, -3e7, rng.random(500)]
    hi, lo = _dcor._split_cumsum(v)
    exact = [Fraction(0)]
    for t in v:
        exact.append(exact[-1] + Fraction(float(t)))
    for a, b in [(1, 501), (502, 1002), (0, 1002), (300, 700)]:
        seg = (hi[0, b] - hi[0, a]) + (lo[0, b] - lo[0, a])
        want = float(exact[b] - exact[a])
        assert seg == pytest.approx(want, rel=4e-16, abs=1e-300)


@pytest.mark.parametrize("scale", [1e-200, 1e-85, 1e85, 1e200])
def test_scale_invariant_at_extreme_magnitudes(path, scale):
    """Rescaling never under- or overflows: a tiny Cauchy sample keeps its
    self-correlation of 1 (the direct path once returned 0 at 1e-85)."""
    rng = np.random.default_rng(50)
    x = rng.standard_cauchy(1000)
    y = np.sin(x) + rng.standard_normal(1000)
    for fn in (_dcor.u_distance_correlation_sqr, _dcor.distance_correlation):
        assert fn(scale * x, scale * x) == pytest.approx(1.0, abs=1e-10)
        assert fn(scale * x, y) == pytest.approx(fn(x, y), abs=1e-10)


def test_long_tied_sample_keeps_precision(path):
    """A million-point sparse binary sample: summing the kernel's terms in one
    running total lost 7e-9 here; self-correlation must stay 1."""
    n = 10**6 if path == "numba" else 2 * 10**5
    x = (np.random.default_rng(0).random(n) < 0.997) * 0.1
    assert _dcor.u_distance_correlation_sqr(x, x) == pytest.approx(1.0, abs=1e-10)


def test_large_heavy_tailed_samples_stay_fast(monkeypatch):
    """Lognormal and t(2) data at T = 20000 are well conditioned: no O(T^2)
    path (it took over a second per call)."""
    _no_direct(monkeypatch)
    rng = np.random.default_rng(50)
    _dcor.u_distance_correlation_sqr(*rng.lognormal(0, 2, (2, 20000)))
    _dcor.u_distance_correlation_sqr(*rng.standard_t(2, (2, 20000)))


def test_decision_near_alpha_uses_the_exact_value(path):
    """T = 20000 with one shared 1e6 outlier: the fast score is ~1e-7 off and
    moved the t-test p from 0.0501 to 0.0499; it must take the exact path.
    Under NumPy 2.2 the two negated re-evaluations agreed with the fast score
    to 1e-11 (all three off by 7.9e-8, the estimate 1.1x the tolerance), and
    that agreement once accepted it. The expected value is exact integer
    arithmetic (computed once; too slow for the test)."""
    x, y = np.random.default_rng(6014).standard_normal((2, 20000))
    x[0] = y[0] = 1e6
    want = float.fromhex("0x1.e789e797e0abap-14")  # 0.00011623828174659847
    assert _dcor.u_distance_correlation_sqr(x, y) == pytest.approx(want, abs=1e-14)
    assert _dcor.distance_correlation_t_test(x, y) > 0.05


def test_long_sample_beyond_exact_recompute_warns():
    """At T = 1e6 the tolerance shrinks with the null standard error, so a
    sample whose fast score moves the t-test (p 0.057 -> 0.042) warns."""
    pytest.importorskip("numba")
    vals = np.array([[0, 0], [0, 0.7], [0.3, 0], [0.3, 0.7], [2.8e6, 2.8e6]])
    xy = np.repeat(vals, [250450, 249550, 249550, 250449, 1], axis=0)
    xy = xy[np.random.default_rng(1).permutation(len(xy))]
    with pytest.warns(RuntimeWarning, match="too long to recompute exactly"):
        _dcor.u_distance_correlation_sqr(xy[:, 0], xy[:, 1])


@pytest.mark.parametrize("seed,n", [(6, 2000), (8, 8000), (13, 5000)])
def test_twin_check_catches_an_understated_error(path, seed, n):
    """Ties after an outlier where the estimate is under the tolerance but the
    fast score errs 4-10x over it: the twin evaluations disagree, so the exact
    path runs."""
    r = np.random.default_rng(seed)
    x = (np.arange(n) < n // 2) * r.choice([0.1, 0.3, 0.7])
    x[0] = -(10 ** r.uniform(2, 5))
    assert _dcor.u_distance_correlation_sqr(x, x) == pytest.approx(1.0, abs=1e-11)


def test_estimate_above_tolerance_takes_the_exact_path(monkeypatch):
    """A Cauchy pair at T = 20000 whose estimate is 3.6x the tolerance: the
    twin evaluations agree with the fast score, but agreement cannot vouch
    for an estimate above the tolerance (see the near-alpha case), so the
    O(T^2) path runs. Such pairs are rare (none of 40 Cauchy, t(2) or
    lognormal pairs at T = 2000-20000)."""
    calls = []
    direct = _dcor._dcov_direct
    monkeypatch.setattr(_dcor, "_dcov_direct", lambda *a: calls.append(1) or direct(*a))
    x, y = np.random.default_rng(1013).standard_cauchy((2, 20000))
    assert np.isfinite(_dcor.u_distance_correlation_sqr(x, y))
    assert calls == [1]


def test_cauchy_lag_scan_stays_fast(monkeypatch):
    """A Cauchy lag scan at T = 20000 ran the O(T^2) fallback six times (7.7 s
    instead of 0.2 s); the tolerance now grows with T past 2000 points."""
    from causalts.cedar.lag_selection import compute_lag_importance

    _no_direct(monkeypatch)
    data = np.random.default_rng(10).standard_cauchy((2, 20000)).T
    data = (data - data.min(0)) / (data.max(0) - data.min(0))
    compute_lag_importance(data, 2, method="dcor")


def test_ill_conditioned_long_sample_warns(monkeypatch):
    """Past ``_DIRECT_MAX_N`` an ill-conditioned sample keeps the fast result
    and says how far off it may be."""
    monkeypatch.setattr(_dcor, "_DIRECT_MAX_N", 100)
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((2, 200))
    x[0] = y[0] = 1e8
    with pytest.warns(RuntimeWarning, match="too long to recompute exactly"):
        assert np.isfinite(_dcor.u_distance_correlation_sqr(x, y))


def test_far_from_zero_keeps_precision(path):
    """Shift invariance holds to rounding (``dcor`` loses ~1e-4 here)."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(300)
    y = np.sin(x) + rng.standard_normal(300)
    xs, ys = 1e6 + x, -3e5 + y  # loses ~1e-10 of x's digits on input
    got = _dcor.u_distance_correlation_sqr(xs, ys)
    assert got == pytest.approx(_naive_u(xs, ys), abs=1e-12)
    assert got == pytest.approx(_dcor.u_distance_correlation_sqr(x, y), abs=1e-9)


def test_t_statistic_sign_and_domain():
    """As dcor's formula: R = -1 gives -inf (t-test p = 1, not 0), |R| beyond
    1 by more than rounding or too few points give nan, not significance."""
    assert _dcor.u_distance_correlation_t_statistic(1.0, 50)[0] == np.inf
    assert _dcor.u_distance_correlation_t_statistic(1 + 1e-15, 50)[0] == np.inf
    assert _dcor.u_distance_correlation_t_statistic(-1.0, 50)[0] == -np.inf
    for r in (1.0001, -1.0001, np.nan):
        assert np.isnan(_dcor.u_distance_correlation_t_statistic(r, 50)[0])
    assert np.isnan(_dcor.u_distance_correlation_t_statistic(0.5, 3)[0])  # df -1
    t, df = _dcor.u_distance_correlation_t_statistic(-0.3, 50)
    assert t == pytest.approx(-np.sqrt(df) * 0.3 / np.sqrt(1 - 0.09))


def test_tie_floor_counts_rounded_ties():
    """A binary sample coded {0, 1} (exact sums) and {0.1, 0.2}: every shifted
    score that ties the observed one in exact arithmetic reaches the tie floor
    in both codings."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, y = (rng.random((2, 200)) < 0.5).astype(float)
        for f in (_dcor.u_distance_correlation_sqr, _dcor.distance_correlation):
            obs = [f(x, y), f(0.1 + 0.1 * x, 0.1 + 0.1 * y)]
            for k in rng.integers(1, 200, 10):
                yk = np.roll(y, k)
                p0, p1 = f(x, yk), f(0.1 + 0.1 * x, 0.1 + 0.1 * yk)
                assert (p0 >= _dcor.tie_floor(obs[0])) == (
                    p1 >= _dcor.tie_floor(obs[1])
                )


def test_large_integers_stay_distinct(path):
    """Integers beyond 2^53 are shifted by their minimum in exact integer
    arithmetic before the float64 conversion: 2^60, 2^60 + 1, 2^60 + 2 once
    collapsed to one value (score 0, also in corrplot), where dcor gives 1.
    The int64 extremes and uint64 values above 2^63 shift without overflow."""
    import pandas as pd

    from causalts.plotting import compute_association_matrix

    x = np.array([2**60, 2**60 + 1, 2**60 + 2], dtype=np.int64)
    assert _dcor.distance_correlation(x, np.arange(3)) == pytest.approx(1.0)
    frame = pd.DataFrame({"x": x, "y": np.arange(3)})
    m = compute_association_matrix(frame, metric="dcor").to_numpy()
    np.testing.assert_allclose(m, 1.0)
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    x = np.array([lo, lo + 1, hi - 1, hi, 0, 7])
    y = np.arange(6.0)
    want = _dcor.distance_correlation(x.astype(float), y)
    assert _dcor.distance_correlation(x, y) == pytest.approx(want, abs=1e-12)
    u = np.array([2**64 - 1, 2**64 - 2, 3, 5], dtype=np.uint64)
    assert _dcor.u_distance_correlation_sqr(u, u) == pytest.approx(1.0)


_I64 = np.iinfo(np.int64)
_B = 2**60


@pytest.mark.parametrize(
    "x,y",
    [
        ([-(2**60), 0, 1, 2, 3, 4, 5, 6], np.arange(8)),  # extreme minimum
        ([_B, _B + 1, _B + 2, _B + 5, _B + 3], np.arange(5)),
        ([3, 1, 4, 1, 5, 9, 2, 6, 2**62], np.arange(9)),  # extreme maximum
        ([_I64.min, -3, 0, 2, 5, 7, 8, 11, _I64.max], np.arange(9)),
        ([0, 1, 2, 3, _B, _B + 1, _B + 2, _B + 3] * 3, [0, 1, 2, 3, 0, 0, 0, 0] * 3),
    ],
    ids=["min-outlier", "2^60-run", "max-outlier", "int64-ends", "two-clusters"],
)
def test_integer_samples_match_exact(path, x, y):
    """int64 samples beyond 2^53 against exact rational arithmetic. Shifting
    by the minimum once rounded the bulk next to an extreme minimum to one
    value (score 0 and t-test p 0.5 for a true 1); the median keeps it."""
    x = np.array(x, dtype=np.int64)
    y = np.asarray(y)
    assert _dcor.u_distance_correlation_sqr(x, y) == pytest.approx(
        _exact_u(x, y), abs=1e-12
    )


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer_offsets_are_exact_and_rounded_once(dtype):
    """``_as_float`` gives every offset from the median rounded once, as exact
    Python integers would, over the full range of the dtype (no per-element
    Python loop), and keeps integers distinct when the offsets are
    representable."""
    from fractions import Fraction

    info = np.iinfo(dtype)
    rng = np.random.default_rng(5)
    v = rng.integers(info.min, info.max, 2001, dtype=dtype, endpoint=True)
    v[:3] = [info.min, info.max, info.min + 1]
    med = int(np.sort(v)[1000])
    want = np.array([float(Fraction(int(t) - med)) for t in v])
    np.testing.assert_array_equal(_dcor._as_float(v), want)
    near = np.arange(50, dtype=dtype) + dtype(2**62)
    assert np.unique(_dcor._as_float(near)).size == 50


def _exact_v(x, y):
    """Exact biased (V-statistic) distance correlation (not squared), as
    :func:`_exact_u` with double centring."""
    from decimal import Decimal, localcontext
    from fractions import Fraction

    def centred(v):
        fr = [Fraction(float(t)) for t in v]
        den = max(f.denominator for f in fr)
        a = [int(f * den) for f in fr]
        n = len(a)
        d = [[abs(p - q) for q in a] for p in a]
        r = [sum(row) for row in d]
        t = sum(r)
        return [
            n * n * d[i][j] - n * (r[i] + r[j]) + t for i in range(n) for j in range(n)
        ]

    a, b = centred(x), centred(y)
    cov = sum(p * q for p, q in zip(a, b))
    vx, vy = sum(p * p for p in a), sum(q * q for q in b)
    with localcontext() as ctx:
        ctx.prec = 50
        return float((Decimal(max(cov, 0)) / (Decimal(vx) * Decimal(vy)).sqrt()).sqrt())


@pytest.mark.parametrize("big", [1e10, 1e14, 1e16])
def test_biased_mixed_scale_outliers_match_exact(path, big):
    """The biased score and the direct path's double centring against exact
    arithmetic on mixed-scale samples."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(40)
    y = np.sin(2 * x) + 0.3 * rng.standard_normal(40)
    x[0], y[1] = big, -big / 7
    want = _exact_v(x, y)
    assert _dcor.distance_correlation(x, y) == pytest.approx(want, abs=1e-12)
    cov, vx, vy, rel = _dcor._dcov_direct(
        _dcor._pow2_scale(x), _dcor._pow2_scale(y), False
    )
    assert np.sqrt(_dcor._ratio(cov, vx, vy)) == pytest.approx(want, abs=1e-14)


def test_uint64_sample_next_to_zero_matches_exact(path):
    x = np.array([2**64 - 1, 2**64 - 3, 2**64 - 2, 2**64 - 7, 0], dtype=np.uint64)
    y = np.arange(5)
    assert _dcor.u_distance_correlation_sqr(x, y) == pytest.approx(
        _exact_u(x, y), abs=1e-12
    )
    assert _dcor.distance_correlation_t_test(x, y) < 0.5


def test_column_vector_and_bad_shapes():
    x = np.arange(10.0)
    y = np.sin(x)
    assert _dcor.distance_correlation(x[:, None], y) == _dcor.distance_correlation(x, y)
    with pytest.raises(ValueError, match="univariate"):
        _dcor.distance_correlation(np.ones((10, 2)), y)
    with pytest.raises(ValueError, match="length"):
        _dcor.u_distance_correlation_sqr(x, y[:-1])


def test_cedar_pvalue_shares_the_t_statistic():
    from causalts.cedar.lag_selection import _dcor_t_pvalue

    t_stat, df = _dcor.u_distance_correlation_t_statistic(0.05, 200)
    from scipy.stats import t as t_dist

    assert _dcor_t_pvalue(0.05, 200) == pytest.approx(t_dist.sf(t_stat, df))
    assert _dcor_t_pvalue(-0.01, 200) == 1.0


_NO_DCOR = (
    "import sys; sys.modules['dcor'] = None\n"
    "import numpy as np, pandas as pd, causalts\n"
    "from causalts.cedar import run_cedar\n"
    "from causalts.ci_tests import ParCorr\n"
    "rng = np.random.default_rng(0); T = 300\n"
    "x = rng.standard_normal(T); y = np.zeros(T); z = np.zeros(T)\n"
    "for t in range(1, T):\n"
    "    y[t] = 0.8 * x[t-1] + 0.3 * rng.standard_normal()\n"
    "    z[t] = np.tanh(y[t-1]) + 0.3 * rng.standard_normal()\n"
    "df = pd.DataFrame({'x': x, 'y': y, 'z': z})\n"
    "res = run_cedar(df, ParCorr(np.zeros((2, 2)), device='cpu'), max_lag=2)\n"
    "assert res.cg_tig[0, 1].any() and res.cg_tig[1, 2].any(), res.cg_tig\n"
    "run_cedar(df, ParCorr(np.zeros((2, 2)), device='cpu'), max_lag=2,\n"
    "          filter_children=True, lag_pvalue_method='circular_shift',\n"
    "          n_permutations=19)\n"
    "from causalts.plotting.corrplot import compute_association_matrix\n"
    "compute_association_matrix(np.column_stack([x, y]), metric='dcor')\n"
    "print('ok')\n"
)


@pytest.mark.parametrize("blocked", [["dcor"], ["dcor", "numba"]], ids="+".join)
def test_import_and_default_cedar_without_dcor(blocked):
    """``import causalts``, a default Cedar run and the dcor corrplot work with
    ``dcor`` unimportable (and with numba unimportable too, on the NumPy
    fallback)."""
    env = dict(os.environ, PYTHONPATH=ROOT)
    block = "".join(f"sys.modules[{m!r}] = None; " for m in blocked)
    out = subprocess.run(
        [sys.executable, "-c", _NO_DCOR.replace("sys.modules['dcor'] = None", block)],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env=env,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("ok")
