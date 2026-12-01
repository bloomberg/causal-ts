# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validation harness for the delay tests: stress generators and size/power tables.

Each generator returns ``(cause, effect, true_delay)`` and has a known truth:
``h0`` is True when the delay is constant (a test should NOT reject) and False when it
varies (a test should reject). :func:`calibrate` measures the rejection rate of
:func:`causalts.experimental.leadlag.lag_instability` on one generator; :func:`run_validation_suite` runs
all of them and reports pass or fail against fixed tolerances.

The generators cover the failure modes that broke simpler nulls: changing coupling
strength, volatility regimes, a changing latent confounder, long-memory noise and
imputed missing blocks.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import lag_instability

__all__ = ["GENERATORS", "Generator", "calibrate", "run_validation_suite"]


def _ar1(rng: np.random.Generator, innov: np.ndarray, phi: float) -> np.ndarray:
    out = np.zeros(len(innov))
    for t in range(1, len(innov)):
        out[t] = phi * out[t - 1] + innov[t]
    return out


def _markov_sigma(
    rng: np.random.Generator, n: int, stay: float = 0.995, lo=1.0, hi=4.0
) -> np.ndarray:
    sig = np.empty(n)
    cur = lo
    for t in range(n):
        if rng.random() > stay:
            cur = hi if cur == lo else lo
        sig[t] = cur
    return sig


def _arfima(rng: np.random.Generator, n: int, d: float = 0.35) -> np.ndarray:
    """ARFIMA(0, d, 0) noise via a truncated MA(infinity) filter (FFT convolution)."""
    psi = np.ones(n)
    for k in range(1, n):
        psi[k] = psi[k - 1] * (k - 1 + d) / k
    z = rng.normal(size=n)
    size = 2 * n
    return np.fft.irfft(np.fft.rfft(z, size) * np.fft.rfft(psi, size), size)[:n]


def _alternating(n: int, a: float, b: float, blocks: int = 5) -> np.ndarray:
    return np.where((np.arange(n) // max(n // blocks, 1)) % 2 == 0, a, b)


def _combine(
    x: np.ndarray,
    noise: np.ndarray,
    delay: Callable[[int], int],
    gain: np.ndarray | float = 0.8,
    shape: Callable[[float], float] = lambda u: u,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    gain = np.broadcast_to(np.asarray(gain, dtype=float), (n,))
    y = noise.copy()
    true = np.zeros(n, dtype=int)
    for t in range(n):
        d = int(delay(t, n))
        true[t] = d
        if t >= d:
            y[t] += gain[t] * shape(x[t - d])
    return x, y, true


def _fixed(d: int = 3):
    return lambda t, n: d


def _drift(t: int, n: int) -> int:
    return int(round(1 + 3 * t / n))


def _reference(n, seed):
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7) * _alternating(
        n, 1.0, 2.5, blocks=max(n // 200, 1)
    )
    return _combine(x, noise, _fixed())


def _changing_gain(n, seed):
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7)
    return _combine(x, noise, _fixed(), gain=_alternating(n, 0.8, 0.1))


def _volatility(n, seed):
    rng = np.random.default_rng(seed)
    s = _markov_sigma(rng, n)
    x = _ar1(rng, s * rng.normal(size=n), 0.95)
    noise = _ar1(rng, s * rng.normal(size=n), 0.7)
    return _combine(x, noise, _fixed())


def _gain_and_volatility(n, seed):
    rng = np.random.default_rng(seed)
    s = _markov_sigma(rng, n)
    x = _ar1(rng, s * rng.normal(size=n), 0.95)
    noise = _ar1(rng, s * rng.normal(size=n), 0.7)
    return _combine(x, noise, _fixed(), gain=_alternating(n, 0.8, 0.1))


def _confounding(n, seed):
    """Fixed direct delay 3; a slow latent drives both, with changing strength."""
    rng = np.random.default_rng(seed)
    lat = _ar1(rng, rng.normal(size=n), 0.98)
    x = rng.normal(size=n)
    x[1:] += lat[:-1]
    b = _alternating(n, 0.0, 1.2, blocks=4)
    noise = rng.normal(size=n)
    noise[1:] += b[1:] * lat[:-1]
    return _combine(x, noise, _fixed())


def _long_memory(n, seed):
    rng = np.random.default_rng(seed)
    x = _arfima(rng, n)
    noise = _arfima(rng, n)
    return _combine(x, noise, _fixed())


def _missing_blocks(n, seed):
    """Delete ~10% of samples in blocks of 20-80, then linearly interpolate."""
    x, y, true = _reference(n, seed)
    rng = np.random.default_rng(seed + 10_000)
    keep = np.ones(n, dtype=bool)
    removed = 0
    while removed < 0.1 * n:
        length = min(int(rng.integers(20, 81)), max(n // 4, 1))
        start = int(rng.integers(0, n - length))
        removed += int(keep[start : start + length].sum())
        keep[start : start + length] = False
    idx = np.arange(n)
    return np.interp(idx, idx[keep], x[keep]), np.interp(idx, idx[keep], y[keep]), true


def _drift_gen(n, seed):
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7)
    return _combine(x, noise, _drift)


def _drift_changing_gain(n, seed):
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7)
    return _combine(x, noise, _drift, gain=_alternating(n, 0.8, 0.3))


def _dispersion(n, seed):
    """Mean delay 3 throughout; in alternate blocks it spreads over {1, 5}."""
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7)
    odd = (np.arange(n) // max(n // 4, 1)) % 2 == 1
    choice = rng.choice([1, 5], size=n)
    return _combine(x, noise, lambda t, nn: choice[t] if odd[t] else 3)


def _even_pair(n, seed, delay):
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.9)
    x = (x - x.mean()) / x.std()
    noise = 0.6 * _ar1(rng, rng.normal(size=n), 0.5)
    gain = _alternating(n, 1.0, 0.3)
    return _combine(x, noise, delay, gain=gain, shape=lambda u: u**2 - 1.0)


def _even_fixed(n, seed):
    return _even_pair(n, seed, _fixed())


def _even_drift(n, seed):
    return _even_pair(n, seed, _drift)


def _changing_persistence(n, seed):
    """Structural lag fixed at 3; the effect's own AR coefficient alternates 0.1/0.9."""
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = rng.normal(size=n)
    a = _alternating(n, 0.1, 0.9)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = a[t] * y[t - 1] + noise[t]
        if t >= 3:
            y[t] += 0.8 * x[t - 3]
    return x, y, np.full(n, 3)


def _changing_lag_weights(n, seed):
    """Two fixed structural lags (2 and 5); their relative weights alternate."""
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7)
    w = _alternating(n, 0.9, 0.1)
    y = noise.copy()
    for t in range(5, n):
        y[t] += 0.8 * (w[t] * x[t - 2] + (1.0 - w[t]) * x[t - 5])
    return x, y, np.full(n, 3)


def _sign_gain(n, seed):
    """Constant delay 3; the gain alternates between +0.8 and -0.8."""
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    noise = _ar1(rng, rng.normal(size=n), 0.7)
    return _combine(x, noise, _fixed(), gain=_alternating(n, 0.8, -0.8))


def _heavy_tails(n, seed):
    """Constant delay 3; Student-t(3) innovations in the cause and the noise."""
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.standard_t(3, size=n), 0.95)
    noise = _ar1(rng, rng.standard_t(3, size=n), 0.7)
    return _combine(x, noise, _fixed())


def _smooth_delay(n, seed):
    """Delay moves continuously from 1 to 4 (fractional, by linear interpolation)."""
    rng = np.random.default_rng(seed)
    x = _ar1(rng, rng.normal(size=n), 0.95)
    y = _ar1(rng, rng.normal(size=n), 0.7)
    true = np.zeros(n, dtype=int)
    for t in range(5, n):
        d = 1.0 + 3.0 * t / n
        lo = int(np.floor(d))
        w = d - lo
        y[t] += 0.8 * ((1.0 - w) * x[t - lo] + w * x[t - lo - 1])
        true[t] = int(round(d))
    return x, y, true


@dataclass(frozen=True)
class Generator:
    """A stress generator with known truth (``h0``: the structural delay is constant).

    ``limitation`` is non-empty for cases where the structural delay is fixed but the
    best *predictive* lag legitimately moves; a rejection there is the documented
    limitation of the test, not a calibration failure, and they are left out of the
    pass or fail gate.
    """

    name: str
    func: Callable
    h0: bool
    evidence: str  # evidence type the generator is meant for
    note: str
    limitation: str = ""


GENERATORS: dict[str, Generator] = {
    g.name: g
    for g in [
        Generator("reference", _reference, True, "pearson", "persistent + vol blocks"),
        Generator("changing_gain", _changing_gain, True, "pearson", "gain 0.8/0.1"),
        Generator("volatility", _volatility, True, "pearson", "Markov volatility"),
        Generator("gain_and_volatility", _gain_and_volatility, True, "pearson", ""),
        Generator("confounding", _confounding, True, "pearson", "changing latent"),
        Generator("long_memory", _long_memory, True, "pearson", "ARFIMA(0,.35,0)"),
        Generator("missing_blocks", _missing_blocks, True, "pearson", "10% imputed"),
        Generator("sign_gain", _sign_gain, True, "pearson", "gain +0.8/-0.8"),
        Generator("heavy_tails", _heavy_tails, True, "pearson", "Student-t(3)"),
        Generator("even_fixed", _even_fixed, True, "poly", "effect = cause^2"),
        Generator("drift", _drift_gen, False, "pearson", "delay 1 to 4"),
        Generator("drift_changing_gain", _drift_changing_gain, False, "pearson", ""),
        Generator("dispersion", _dispersion, False, "pearson", "mean delay fixed"),
        Generator("even_drift", _even_drift, False, "poly", "effect = cause^2"),
        Generator("smooth_delay", _smooth_delay, False, "pearson", "fractional 1 to 4"),
        Generator(
            "changing_persistence",
            _changing_persistence,
            True,
            "pearson",
            "effect AR coefficient 0.1/0.9",
            limitation="changing target dynamics move the predictive lag",
        ),
        Generator(
            "changing_lag_weights",
            _changing_lag_weights,
            True,
            "pearson",
            "lags 2 and 5, weights alternate",
            limitation="distributed lags: the best predictive lag switches",
        ),
    ]
}


def _one(args) -> tuple[float, float]:
    name, n, seed, evidence, null, n_boot, max_lag = args
    x, y, _ = GENERATORS[name].func(n, seed)
    res = lag_instability(
        x,
        y,
        max_lag=max_lag,
        n_boot=n_boot,
        evidence=evidence,
        null=null,
        seed=seed + 1_000_003,  # bootstrap stream independent of the data stream
    )
    return res.tail_probability, res.instability_per_n


def calibrate(
    generator: str,
    n: int = 2000,
    n_seeds: int = 100,
    evidence: str | None = None,
    null: str = "tv_wild",
    n_boot: int = 39,
    max_lag: int = 8,
    alpha: float = 0.05,
    n_jobs: int = 1,
) -> dict:
    """Rejection rate of :func:`lag_instability` on one stress generator.

    Returns a dict with ``rejection_rate`` (size if ``h0`` else power),
    ``median_gain_per_n``, and the settings used. ``evidence`` defaults to the type
    the generator is meant for.
    """
    gen = GENERATORS[generator]
    ev = evidence or gen.evidence
    jobs = [(generator, n, s, ev, null, n_boot, max_lag) for s in range(n_seeds)]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as pool:
            out = list(pool.map(_one, jobs))
    else:
        out = [_one(j) for j in jobs]
    p = np.array([o[0] for o in out])
    rejections = int(np.sum(p <= alpha))
    low, high = _clopper_pearson(rejections, n_seeds)
    return {
        "generator": generator,
        "h0": gen.h0,
        "evidence": ev,
        "null": null,
        "n": n,
        "n_seeds": n_seeds,
        "rejection_rate": rejections / n_seeds,
        "rate_low": low,  # exact 95% binomial interval of the rejection rate
        "rate_high": high,
        "median_gain_per_n": float(np.median([o[1] for o in out])),
    }


def _clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial confidence interval for a rate of ``k`` successes in ``n``."""
    from scipy.stats import beta

    a = (1.0 - level) / 2.0
    low = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return low, high


def run_validation_suite(
    n: int = 2000,
    n_seeds: int = 100,
    generators: list[str] | None = None,
    max_size: float = 0.10,
    min_power: float = 0.5,
    n_jobs: int = 1,
    include_limitations: bool = False,
    **kwargs,
) -> pd.DataFrame:
    """Run the stress generators and check size (H0) and power (not H0).

    A row passes when ``rejection_rate <= max_size`` for constant-delay generators and
    ``>= min_power`` for varying-delay ones. The gate is deliberately loose: with
    ``n_seeds=100`` the Monte Carlo error of a rate near 0.05 is about 0.02, so use many
    more seeds (and ``rate_high``, the upper end of the exact binomial interval) before
    claiming a calibrated size. Passing means "controlled size in these synthetic
    cells", nothing more.

    Generators with a ``limitation`` (structural delay fixed but the best predictive
    lag moves, such as changing target persistence) are skipped unless
    ``include_limitations=True``; their ``passes`` is then ``None`` and the
    ``limitation`` column says why. Extra keyword arguments go to :func:`calibrate`.
    """
    rows = []
    names = generators or [
        k for k, g in GENERATORS.items() if include_limitations or not g.limitation
    ]
    for name in names:
        r = calibrate(name, n=n, n_seeds=n_seeds, n_jobs=n_jobs, **kwargs)
        gen = GENERATORS[name]
        if gen.limitation:
            r["passes"] = None
        else:
            r["passes"] = (
                r["rejection_rate"] <= max_size
                if r["h0"]
                else r["rejection_rate"] >= min_power
            )
        r["note"] = gen.note
        r["limitation"] = gen.limitation
        rows.append(r)
    return pd.DataFrame(rows)
