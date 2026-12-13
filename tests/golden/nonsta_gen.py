# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regenerate ``GOLDEN`` in ``tests/test_infer_nonsta_dir_backends.py``.

The table pins the statistic that ``infer_nonsta_dir`` gave on origin/main
1a93fa254 (torch only, before the array backend). Run it against a checkout or
export of that commit with ``python -P`` so ``PYTHONPATH`` wins::

    PYTHONPATH=/path/to/checkout-of-1a93fa254 python -P tests/golden/nonsta_gen.py

Against the current code, pass a backend to compare torch and NumPy::

    PYTHONPATH=. python -P tests/golden/nonsta_gen.py numpy

The cases must match ``_cases`` in the test. Not collected by pytest.
"""

import sys

import numpy as np
import pandas as pd


def cases():
    """(name, X, Y, c_indx, width): X a DataFrame, Y a Series, as phase three
    passes them."""
    for T, seed in ((80, 0), (150, 1)):
        rng = np.random.default_rng(seed)
        t = np.arange(T) / T
        c_lin = pd.DataFrame({"c": t})
        c_sin = pd.DataFrame({"c": t, "s": np.sin(2 * np.pi * t)})
        a = rng.standard_normal(T) + 2 * t
        b = 0.8 * a + rng.standard_normal(T) * (1 + t)
        c = 0.5 * b - 0.4 * a + rng.standard_normal(T)
        df = pd.DataFrame({0: a, 1: b, 2: c})
        for width in ("empirical", "median"):
            for cname, cidx in (("lin", c_lin), ("sin", c_sin)):
                tag = f"T{T}-{width}-{cname}"
                yield f"{tag}-a->b", df.iloc[:, [0]], df.iloc[:, 1], cidx, width
                yield f"{tag}-b->a", df.iloc[:, [1]], df.iloc[:, 0], cidx, width
                yield f"{tag}-ab->c", df.iloc[:, [0, 1]], df.iloc[:, 2], cidx, width


def main():
    from causalts.cdnots.phase3_utils import infer_nonsta_dir

    kw = {"backend": sys.argv[1]} if len(sys.argv) > 1 else {}
    out = {
        name: float(infer_nonsta_dir(X, Y, c, w, **kw)) for name, X, Y, c, w in cases()
    }
    import causalts

    print("# from", causalts.__file__)
    print(repr(out))


if __name__ == "__main__":
    main()
