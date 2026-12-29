# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reference values from the ``dcor`` package for ``tests/test_dcor_numpy.py``.

causalts no longer depends on ``dcor``, not even as a test reference, so the
parity tests of ``causalts.utils._dcor`` compare against
``tests/golden/dcor_reference.json``, which this script wrote with ``dcor``
0.7 (NumPy 2.4.6, numba 0.68.1, Python 3.11). Floats are stored as
``float.hex`` (``"nan"`` for NaN). The case builders below draw from NumPy's
RNG, whose streams NumPy does not promise to keep across releases, so the
inputs are pinned too: ``dcor_reference_inputs.npz`` holds every case's
``(x, y)`` except ``large-20000`` (320 kB of draws), which the test rebuilds
and checks against a summary of its draws stored in the JSON.

To regenerate, install ``dcor`` in a scratch environment and run, from any
directory::

    pip install "dcor==0.7"
    PYTHONPATH=/path/to/checkout python /path/to/checkout/tests/golden/dcor_reference_gen.py

Regenerate only to add cases. Not collected by pytest.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("dcor_reference.json")
INPUTS = OUT.with_name("dcor_reference_inputs.npz")
# Too big to pin; a summary of the RNG draws behind them is checked instead.
REBUILT = ("large-20000",)


def pairs():
    """Named ``(x, y)`` inputs: random, dependent, tied, short, heavy-tailed."""
    rng = np.random.default_rng(0)
    out = []
    for n in (4, 5, 7, 16, 33, 100, 257, 1000):
        x, e = rng.standard_normal(n), rng.standard_normal(n)
        out.append((f"indep-{n}", x, rng.standard_normal(n)))
        out.append((f"dep-{n}", x, x**2 + 0.1 * e))
        out.append((f"ties-{n}", np.round(x), np.round(2 * e)))
        out.append((f"heavy-{n}", rng.standard_cauchy(n), rng.standard_cauchy(n)))
    out.append(("int-10", np.arange(10), np.arange(10) % 3))
    out.append(("binary-50", rng.integers(0, 2, 50), rng.integers(0, 2, 50)))
    return out


def constant_case(n, which, value_x, value_y):
    """Random ``(x, y)`` of length ``n`` with ``x``, ``y`` or both constant."""
    rng = np.random.default_rng(n)
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    if which in ("x", "both"):
        x = np.full(n, value_x)
    if which in ("y", "both"):
        y = np.full(n, value_y)
    return x, y


CONSTANT_NS = (1, 2, 3, 4, 5, 10)
CONSTANT_WHICH = ("x", "y", "both")
SHORT_NS = (1, 2, 3)


def constant_input(n, which):
    return constant_case(n, which, 1.0, -3.0)


def short_input(n):
    rng = np.random.default_rng(n)
    return rng.standard_normal(n), rng.standard_normal(n)


def nonfinite_input():
    return np.r_[np.nan, np.arange(9.0)], np.arange(10.0) ** 2


def large_draws():
    """The RNG draws behind ``large_input``."""
    rng = np.random.default_rng(7)
    return rng.standard_normal(20000), rng.standard_normal(20000)


def large_input():
    x, e = large_draws()
    return x, np.sin(x) + e


DRAWS = {"large-20000": large_draws}


def cases():
    """``{case id: (x, y, statistics)}``. ``u`` is the unbiased squared dcor,
    ``b`` the biased dcor and ``p`` the t-test p-value."""
    out = {name: (x, y, "ubp") for name, x, y in pairs()}
    for n in CONSTANT_NS:
        for which in CONSTANT_WHICH:
            out[f"const-{which}-{n}"] = (*constant_input(n, which), "ub")
    for n in SHORT_NS:
        out[f"short-{n}"] = (*short_input(n), "b")
    out["nonfinite"] = (*nonfinite_input(), "ub")
    out["large-20000"] = (*large_input(), "ub")
    return out


def draws_summary(*draws):
    """The first 8 values and the sum of each draw array. Compared with a
    relative tolerance, not hashed: libm / SIMD builds (``exp``/``log1p`` in
    the normal sampler's tail, ``np.sin`` in the inputs) may differ in the
    last bit across platforms, while a changed RNG stream moves every value."""
    return [[float(v) for v in d[:8]] + [float(np.sum(d))] for d in draws]


def write_inputs(all_cases, path=INPUTS):
    arrays = {}
    for case, (x, y, _) in all_cases.items():
        if case not in REBUILT:
            arrays[f"{case}/x"], arrays[f"{case}/y"] = np.asarray(x), np.asarray(y)
    np.savez_compressed(path, **arrays)


def _hex(v):
    v = float(v)
    return "nan" if np.isnan(v) else v.hex()


def main(out=OUT):
    import dcor

    fns = {
        "u": dcor.u_distance_correlation_sqr,
        "b": dcor.distance_correlation,
        "p": lambda x, y: dcor.independence.distance_correlation_t_test(x, y).pvalue,
    }
    all_cases = cases()
    write_inputs(all_cases, Path(out).with_name(INPUTS.name))
    values = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dcor's numba fallback / divide warnings
        for case, (x, y, stats) in all_cases.items():
            values[case] = {s: _hex(fns[s](x, y)) for s in stats}
    summary = {c: draws_summary(*DRAWS[c]()) for c in REBUILT}
    golden = {
        "dcor_version": dcor.__version__,
        "draws_summary": summary,
        "values": values,
    }
    Path(out).write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(values)} cases to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
