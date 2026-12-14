# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regenerate the golden tables in ``tests/test_ci_golden.py``.

The tables pin the (p, stat) that the torch CI tests give on main (first
generated at origin/main 1a93fa254, before the NumPy backend; last regenerated
from main 36c1608d, see the test's docstring). To regenerate them, check out the
latest main merged into this branch (or export it:
``git archive <commit> causalts | tar -x -C /some/dir``) and run this script
against it with ``python -P``, so the current directory and an editable install
cannot shadow ``PYTHONPATH``::

    PYTHONPATH=/path/to/checkout-of-main python -P tests/golden/golden_gen.py
    PYTHONPATH=/path/to/checkout-of-main python -P tests/golden/golden_gen.py f64

The first prints ``GOLDEN`` (torch's default float32 dtype), the second
``GOLDEN_F64`` (under ``torch.set_default_dtype(torch.float64)``; only the
classes that run under it on that commit). Paste the printed dict into the test
and update the commit and versions in its docstring. Values from another machine
can differ within the test's ``_TOL``; regenerate only after an intended change.
The first output line shows which ``causalts`` was imported: check it is the
checkout. The data and SPECS here must match ``_data`` and ``_specs`` in the test.

Not collected by pytest (the file name does not start with ``test_``).
"""

import sys
import warnings

import numpy as np

TESTS = [(0, 1, []), (0, 1, [2]), (3, 1, [0, 2])]

# Run with and without missing values (the pairwise-complete path).
NAN_CASES = (
    "parcorr",
    "gcmi",
    "kci",
    "splitkci",
    "rcot",
    "dfcit",
    "linsig",
    "cmiknn",
)

# The classes 1a93fa254 runs under a float64 default (the others raise a dtype
# mismatch there).
F64_CASES = (
    "parcorr",
    "parcorr-ols",
    "gcmi",
    "kci",
    "kci-sw",
    "rcot",
    "linsig",
    "cmiknn",
    "cmiknn-mixed",
)


def data(nan=False):
    rng = np.random.default_rng(11)
    T = 120
    X = rng.standard_normal((T, 5))
    X[:, 2] += 0.8 * X[:, 0]
    X[:, 1] += 0.7 * X[:, 2] + 0.3 * X[:, 0] ** 2
    X[:, 4] = (X[:, 3] > 0).astype(float)  # discrete column for CMIknnMixed
    if nan:
        X[rng.integers(0, T, 8), 3] = np.nan
    return X


def specs():
    from causalts.ci_tests.cmiknn import CMIknn
    from causalts.ci_tests.cmiknn_mixed import CMIknnMixed
    from causalts.ci_tests.dfcit import DFCIT
    from causalts.ci_tests.gcmi import GCMI
    from causalts.ci_tests.kci import KCI
    from causalts.ci_tests.linsig import LinSig
    from causalts.ci_tests.parcorr import ParCorr
    from causalts.ci_tests.rcot import RCoT
    from causalts.ci_tests.splitkci import SplitKCI

    return {
        "parcorr": (ParCorr, {}),
        "parcorr-ols": (ParCorr, {"method": "ols"}),
        "gcmi": (GCMI, {}),
        "kci": (KCI, {}),
        "kci-sw": (KCI, {"approx": "sw"}),
        "kci-perm": (KCI, {"approx": "perm", "nperms": 30}),
        "kci-bootstrap": (KCI, {"approx": "bootstrap", "nperms": 30}),
        "splitkci": (SplitKCI, {}),
        "splitkci-hbe": (SplitKCI, {"pval_method": "hbe"}),
        "splitkci-boot": (SplitKCI, {"pval_method": "wild", "n_bootstrap": 100}),
        "splitkci-alldata": (SplitKCI, {"use_all_data": True}),
        "rcot": (RCoT, {}),
        "rcot-sw": (RCoT, {"approx": "sw"}),
        "rcot-perm": (RCoT, {"approx": "perm", "nperm": 30}),
        "dfcit": (DFCIT, {"n_perm": 100}),
        "dfcit-noblock": (DFCIT, {"n_perm": 100, "sig_blocklength": None}),
        "linsig": (LinSig, {}),
        "linsig-gamma": (LinSig, {"approx": "gamma"}),
        "linsig-perm": (LinSig, {"approx": "perm", "nperms": 30}),
        "cmiknn": (CMIknn, {"sig_samples": 30}),
        "cmiknn-mixed": (CMIknnMixed, {"sig_samples": 30, "discrete_cols": [4]}),
    }


def main():
    warnings.filterwarnings("ignore")
    f64 = len(sys.argv) > 1 and sys.argv[1] == "f64"
    if f64:
        import torch

        torch.set_default_dtype(torch.float64)
    out = {}
    for name, (cls, kw) in specs().items():
        if f64 and name not in F64_CASES:
            continue
        for tag in ("clean", "nan"):
            if tag == "nan" and name not in NAN_CASES:
                continue
            ci = cls(data(tag == "nan"), device="cpu", **kw)
            out[f"{name}/{tag}"] = [
                tuple(float(v) for v in ci(x, y, z)) for x, y, z in TESTS
            ]
    import causalts

    print("# from", causalts.__file__, "float64 default" if f64 else "float32 default")
    print(repr(out))


if __name__ == "__main__":
    main()
