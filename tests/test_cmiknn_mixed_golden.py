# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Golden (p, stat) for CMIknnMixed queries that include a discrete column.

``tests/test_ci_golden.py`` never puts the discrete column in a query, so it
only exercises the continuous path. These cases do: discrete Z (all-discrete and
mixed), discrete X or Y only, heavy ties, integer and fractional ``k``, the
three transforms, early stopping on and off.

``GOLDEN`` was recorded on the NumPy backend by ``tests/golden/mixed_golden_gen.py``
at 1f782d72, before the fused MSinf kernel (issue 155), when every estimate went
through the per-subspace ``_chebyshev`` kernels. The fused kernel must give the
same values: p-values exactly (counts over the shuffles), statistics to 1e-6,
which tolerates float32 digamma rounding across scipy releases but not a single
changed neighbour count.
"""

import numpy as np
import pytest


def _data(T=150, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((T, 7))
    X[:, 4] = rng.integers(0, 3, T)  # 3 levels
    X[:, 5] = (rng.random(T) < 0.3).astype(float)  # binary
    X[:, 6] = np.round(X[:, 6], 0)  # continuous with heavy ties
    X[:, 1] += np.sin(X[:, 0]) + 0.5 * X[:, 4]
    X[:, 2] += 0.6 * X[:, 1] - 0.4 * X[:, 5]
    X[:, 3] += 0.5 * X[:, 4] * X[:, 0]
    X[0, 4] = 7.0  # a singleton stratum
    return X


QUERIES = [
    (0, 1, [4]),  # all-discrete Z: block shuffle
    (0, 1, [4, 5]),  # two discrete Z columns
    (0, 2, [4, 1]),  # mixed Z: neighbour shuffle
    (0, 3, [6, 4]),  # tied continuous Z next to a discrete one
    (4, 1, [0]),  # discrete X only
    (0, 5, [2, 3]),  # discrete Y only
    (4, 5, []),  # discrete X and Y, unconditional
    (4, 5, [0]),
    (3, 2, [0, 5, 4]),
]

CONFIGS = {
    "default": {},
    "k7": {"k": 7},
    "k0.1-standardize-noes": {
        "k": 0.1,
        "transform": "standardize",
        "early_stop": False,
    },
    "uniform-noes": {"transform": "uniform", "early_stop": False},
    "none-k3": {"transform": None, "k": 3},
}

DISCRETE = [4, 5]


def run_case(config, backend="numpy"):
    from causalts.ci_tests import create_ci_test

    kw = dict(CONFIGS[config])
    ci = create_ci_test(
        "cmiknn-mixed",
        _data(),
        backend=backend,
        device="cpu",
        seed=0,
        sig_samples=60,
        discrete_cols=DISCRETE,
        **kw,
    )
    return [tuple(float(v) for v in ci(x, y, z)) for x, y, z in QUERIES]


GOLDEN = {
    "default": [
        (0.0, 0.26837369868995753),
        (0.0, 0.26320397621558883),
        (0.6666666666666666, 0.015222390719872152),
        (0.0, 0.14673176997236353),
        (0.0, 0.11956253117139305),
        (0.7833333333333333, 0.0073534165959301375),
        (0.7, -0.046207187281076444),
        (0.75, 0.0027223762222352015),
        (0.26666666666666666, 0.024500958148721837),
    ],
    "k7": [
        (0.0, 0.29132116456685525),
        (0.0, 0.2150853197819202),
        (0.8166666666666667, 0.0034815166593166066),
        (0.0, 0.18926727587470352),
        (0.0, 0.1494248879008413),
        (0.4666666666666667, 0.03716986843129213),
        (0.7, -0.046207187281076444),
        (0.8166666666666667, -0.00014166648230216057),
        (0.36666666666666664, 0.02010714343455892),
    ],
    "k0.1-standardize-noes": [
        (0.0, 0.2494385031484947),
        (0.0, 0.21153396511763595),
        (0.7333333333333333, -0.02427348384128821),
        (0.0, 0.16987660557623976),
        (0.0, 0.11812711372463794),
        (0.6333333333333333, -0.006537067948297756),
        (0.7, -0.046207187281076444),
        (0.9, -0.038538607737705385),
        (0.8333333333333334, -0.027367161987155254),
    ],
    "uniform-noes": [
        (0.0, 0.26837369868995753),
        (0.0, 0.26320397621558883),
        (0.6333333333333333, 0.015222390719872152),
        (0.0, 0.14673176997236353),
        (0.0, 0.11956253117139305),
        (0.8, 0.0073534165959301375),
        (0.7, -0.046207187281076444),
        (0.7333333333333333, 0.0027223762222352015),
        (0.35, 0.024500958148721837),
    ],
    "none-k3": [
        (0.0, 0.33429537547240384),
        (0.0, 0.20564598628864253),
        (1.0, -0.07430848235526279),
        (0.0, 0.18375207297479607),
        (0.0, 0.16457004378831686),
        (0.4666666666666667, 0.017628077945909874),
        (0.7, -0.046207187281076444),
        (0.35, 0.00388003939475852),
        (0.8, -0.01556084756357495),
    ],
}


@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_numpy_mixed_queries_match_golden(config):
    got = np.array(run_case(config))
    want = np.array(GOLDEN[config])
    np.testing.assert_array_equal(got[:, 0], want[:, 0], err_msg="p")
    # The statistic is the mean of scipy's float32 digamma of the counts, so a
    # scipy release can move it by a few float32 ulps (< 1e-6 here) with the
    # same counts. One count changed by one moves it by more than 4e-5 (1/k over
    # T = 150 rows, k <= 150). Bit-identity of the fused and per-subspace paths
    # is checked within one environment in test_cmiknn_mixed_fused.py.
    np.testing.assert_allclose(got[:, 1], want[:, 1], rtol=0, atol=1e-6, err_msg="stat")
