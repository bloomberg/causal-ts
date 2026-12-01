# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for per-edge delay estimation (causalts.experimental.leadlag)."""

import numpy as np
import pytest

from causalts.experimental.leadlag import (
    best_lag,
    lag_evidence,
    lag_instability,
    prewhiten_same,
    viterbi_path,
)


def _ar1(rng, innov, phi):
    out = np.zeros(len(innov))
    for t in range(1, len(innov)):
        out[t] = phi * out[t - 1] + innov[t]
    return out


def _pair(n, seed, delay=None, gain=0.8):
    """Persistent cause; effect follows it at ``delay`` (callable, int, or drift 1->4)."""
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7)
    gain = np.broadcast_to(np.asarray(gain, dtype=float), (n,))
    true = np.zeros(n, dtype=int)
    y = noise.copy()
    for t in range(n):
        if delay is None:
            d = int(round(1 + 3 * t / n))
        elif callable(delay):
            d = int(delay(t))
        else:
            d = int(delay)
        true[t] = d
        if t >= d:
            y[t] += gain[t] * x[t - d]
    return x, y, true


def test_prewhiten_same_shapes_and_zero_head():
    x, y, _ = _pair(300, 0, delay=3)
    c, e = prewhiten_same(x, y, order=2)
    assert c.shape == e.shape == (300,)
    assert np.all(c[:2] == 0) and np.all(e[:2] == 0)
    # the filter whitens the cause
    assert abs(np.corrcoef(c[3:-1], c[4:])[0, 1]) < 0.15


def test_input_validation():
    x, y, _ = _pair(200, 0, delay=2)
    with pytest.raises(ValueError, match="same length"):
        prewhiten_same(x, y[:-1])
    bad = x.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        best_lag(bad, y)
    with pytest.raises(ValueError, match="null must be"):
        lag_instability(x, y, null="nope", n_boot=5)


@pytest.mark.parametrize("delay", [1, 3, 5])
def test_best_lag_recovers_fixed_delay(delay):
    x, y, _ = _pair(1000, 1, delay=delay)
    k, ev = best_lag(x, y, max_lag=8)
    assert k == delay
    assert ev > 0


def test_best_lag_is_scale_invariant():
    x, y, _ = _pair(800, 2, delay=3)
    assert (
        best_lag(x, y, max_lag=8)[0] == best_lag(1e4 * x, 1e-3 * y + 7.0, max_lag=8)[0]
    )


def test_lag_evidence_peaks_at_true_lag():
    x, y, _ = _pair(1000, 3, delay=4)
    c, e = prewhiten_same(x, y)
    lags, ev = lag_evidence(c, e, 8, 100)
    assert lags[ev.sum(axis=0).argmax()] == 4
    assert ev.shape == (1000, 8)


def test_viterbi_penalty_controls_switching():
    rng = np.random.default_rng(0)
    ev = rng.random((400, 5))
    switches = [
        np.count_nonzero(np.diff(viterbi_path(ev, p))) for p in (0.0, 1.0, 50.0)
    ]
    assert switches[0] >= switches[1] >= switches[2]
    assert switches[2] == 0


def test_drift_path_recovers_stepwise_delay():
    scores = []
    for seed in range(5):
        x, y, true = _pair(1000, seed)
        res = lag_instability(x, y, max_lag=8, window=100, n_boot=9, seed=seed)
        keep = np.arange(1000) >= 20
        scores.append(np.mean(res.lag_path[keep] == true[keep]))
    assert np.mean(scores) >= 0.85


def test_drift_detected_and_constant_not_flagged():
    flagged_drift = [
        lag_instability(
            *_pair(800, s)[:2], max_lag=8, n_boot=39, seed=s
        ).tail_probability
        <= 0.05
        for s in range(6)
    ]
    flagged_const = [
        lag_instability(
            *_pair(800, s, delay=3)[:2], max_lag=8, n_boot=39, seed=s
        ).tail_probability
        <= 0.05
        for s in range(10)
    ]
    assert np.mean(flagged_drift) >= 0.8
    assert np.mean(flagged_const) <= 0.2


@pytest.mark.slow
def test_changing_gain_calibration_tv_wild_vs_wild():
    """Changing coupling strength at a FIXED delay: only the tv_wild null stays calibrated."""
    n = 3000
    gain = np.where((np.arange(n) // 600) % 2 == 0, 0.8, 0.1)
    rej = {"tv_wild": 0, "wild": 0}
    n_seeds = 25
    for s in range(n_seeds):
        x, y, _ = _pair(n, s, delay=3, gain=gain)
        for null in rej:
            res = lag_instability(
                x, y, max_lag=8, window=300, n_boot=39, null=null, seed=s
            )
            rej[null] += res.tail_probability <= 0.05
    assert rej["tv_wild"] / n_seeds <= 0.2
    assert rej["wild"] / n_seeds >= 0.5  # documents why tv_wild is the default


def _even_pair(n, seed, drift):
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.9)
    x = (x - x.mean()) / x.std()
    y = 0.6 * _ar1(rng, rng.normal(size=n), 0.5)
    true = np.zeros(n, dtype=int)
    for t in range(6, n):
        d = int(round(1 + 3 * t / n)) if drift else 3
        true[t] = d
        y[t] += x[t - d] ** 2 - 1.0
    return x, y, true


def test_poly_evidence_sees_even_mechanism_pearson_does_not():
    p_poly, p_lin = [], []
    for s in range(8):
        x, y, true = _even_pair(1500, s, drift=True)
        for ev, acc in (("poly", p_poly), ("pearson", p_lin)):
            res = lag_instability(
                x, y, max_lag=8, window=150, n_boot=0, evidence=ev, seed=s
            )
            keep = np.arange(1500) >= 20
            acc.append(np.mean(res.lag_path[keep] == true[keep]))
    assert np.mean(p_poly) >= 0.75
    assert np.mean(p_poly) > np.mean(p_lin) + 0.05


def test_evidence_option_validation():
    x, y, _ = _pair(200, 0, delay=2)
    with pytest.raises(ValueError, match="evidence must be"):
        best_lag(x, y, evidence="nope")
    with pytest.raises(ValueError, match="degree"):
        best_lag(x, y, evidence="poly", degree=5)


def test_lag_instability_is_scale_invariant_in_both_series():
    x, y, _ = _pair(600, 0)
    base = lag_instability(x, y, max_lag=8, window=60, n_boot=19, seed=1)
    tiny = lag_instability(1e-5 * x, 1e-5 * y, max_lag=8, window=60, n_boot=19, seed=1)
    huge = lag_instability(1e6 * x, 3e5 * y, max_lag=8, window=60, n_boot=19, seed=1)
    for other in (tiny, huge):
        assert np.array_equal(base.lag_path, other.lag_path)
        assert other.tail_probability == base.tail_probability
        assert other.instability_per_n == pytest.approx(
            base.instability_per_n, rel=1e-6
        )


def test_constant_path_has_exactly_zero_gain():
    rng = np.random.default_rng(17)
    x = rng.normal(size=800)
    y = np.roll(x, 3) + 0.1 * rng.normal(size=800)
    res = lag_instability(x, y, max_lag=8, n_boot=39, seed=17)
    assert np.all(res.lag_path == res.lag_path[0]) and res.best_lag == 3
    assert res.instability_statistic == 0.0 and res.tail_probability == 1.0


def test_multicolumn_input_is_rejected_not_flattened():
    x, y, _ = _pair(300, 0, delay=2)
    two = np.column_stack([x, y])
    with pytest.raises(ValueError, match="single series"):
        best_lag(two, y)
    with pytest.raises(ValueError, match="single series"):
        lag_instability(x, two, n_boot=5)
    # a single column is fine
    assert best_lag(x[:, None], y[:, None], max_lag=4)[0] == 2


def test_tied_bootstrap_gains_do_not_create_significance():
    """Block >= n: half the sign patterns reproduce the data exactly (tied gains).

    Roundoff in ``mean + resid`` must not make those ties look smaller than the
    observed gain; seeds 3 and 5 gave p = 0.01 before the tolerance was added.
    """
    for seed in (3, 5):
        x, y, _ = _pair(300, seed)
        res = lag_instability(
            x, y, max_lag=8, window=60, n_boot=99, block=300, seed=seed
        )
        assert res.tail_probability >= 0.3


def test_evidence_counts_only_valid_lagged_pairs():
    """A window holding one valid lagged pair must not be weighted like a full one."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=300), rng.normal(size=300)
    lags, ev = lag_evidence(x, y, max_lag=30, window=20)
    j = int(np.flatnonzero(lags == 30)[0])
    # window centered at t=20 spans 10..30: only sample 30 has a lagged partner
    assert ev[20, j] < 5.0
    assert np.all(ev[:20, j] == 0.0)


def test_poly_degree_one_equals_pearson_on_centered_series():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = np.roll(x, 3) + 0.3 * rng.normal(size=400)
    x, y = x - x.mean(), y - y.mean()
    _, poly = lag_evidence(x, y, 8, 40, evidence="poly", degree=1)
    _, lin = lag_evidence(x, y, 8, 40)
    assert np.allclose(poly, lin, atol=1e-5)


def test_constant_cause_carries_no_polynomial_evidence():
    effect = np.sin(np.arange(300) / 7.0)
    for ev in ("poly", "pearson"):
        _, e = lag_evidence(np.zeros(300), effect, 6, 40, evidence=ev)
        assert np.allclose(e, 0.0)


def test_penalized_evidence_subtracts_the_bic_term():
    from causalts.experimental.leadlag import lag_evidence

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=500), rng.normal(size=500)
    for ev, q in (("pearson", 1), ("poly", 3)):
        lags, raw = lag_evidence(x, y, 4, 60, evidence=ev)
        _, pen = lag_evidence(x, y, 4, 60, evidence=ev, penalized=True)
        mid = slice(40, 460)  # interior: 60 valid pairs per window
        assert np.allclose(raw[mid] - pen[mid], 0.5 * q * np.log(60))


def test_nested_kinds_score_the_true_lag_and_run_the_instability_test():
    from causalts.experimental.leadlag import lag_evidence, lag_instability

    rng = np.random.default_rng(2)
    n = 800
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    y[3:] += 0.6 * x[:-3] ** 2
    for ev in ("partial_poly", "auto"):
        lags, surf = lag_evidence(x, y, 6, 80, evidence=ev, penalized=True)
        assert lags[surf.sum(axis=0).argmax()] == 3
        res = lag_instability(x, y, 6, 80, n_boot=9, prewhiten=False, evidence=ev)
        assert res.best_lag == 3 and 0 < res.tail_probability <= 1


def test_gaussian_kernel_matches_window_effective_size_and_finds_the_lag():
    from causalts.experimental.leadlag import lag_evidence, lag_instability
    from causalts.experimental.leadlag.core import _gaussian_weights

    for window in (20, 80, 300):
        w = _gaussian_weights(window)
        assert abs(w.sum() ** 2 / (w**2).sum() - window) < 0.02 * window
    rng = np.random.default_rng(3)
    n = 1200
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    y[2:] += 0.5 * x[:-2]
    for ev in ("pearson", "poly", "partial", "partial_poly", "auto"):
        box = lag_evidence(x, y, 6, 100, evidence=ev, penalized=True)[1]
        gau = lag_evidence(x, y, 6, 100, evidence=ev, penalized=True, kernel="gaussian")
        lags, surf = gau
        assert lags[surf.sum(axis=0).argmax()] == 2
        # the kernel surface changes more smoothly from one time step to the next
        mid = slice(200, 1000)
        assert (
            np.abs(np.diff(surf[mid], axis=0)).mean()
            < np.abs(np.diff(box[mid], axis=0)).mean()
        )
    res = lag_instability(x, y, 6, 100, n_boot=9, evidence="auto", kernel="gaussian")
    assert res.best_lag == 2 and 0 < res.tail_probability <= 1
    with pytest.raises(ValueError, match="kernel"):
        lag_evidence(x, y, 6, 100, kernel="triangle")
