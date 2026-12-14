# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``infer_nonsta_dir`` (CDNOTS phase-three orientation score) on both backends."""

import importlib.util
import os
import warnings

import numpy as np
import pytest

from causalts.cdnots.phase3_utils import infer_nonsta_dir

_GEN = os.path.join(os.path.dirname(__file__), "golden", "nonsta_gen.py")
_spec = importlib.util.spec_from_file_location("nonsta_gen", _GEN)
nonsta_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nonsta_gen)

# The statistic on origin/main 1a93fa254 (torch, before the array backend), from
# tests/golden/nonsta_gen.py run against that commit.
GOLDEN = {
    "T80-empirical-lin-a->b": 0.002420847862958908,
    "T80-empirical-lin-b->a": 0.0030394673347473146,
    "T80-empirical-lin-ab->c": 0.002252304553985596,
    "T80-empirical-sin-a->b": 0.0028416335582733157,
    "T80-empirical-sin-b->a": 0.003031007945537567,
    "T80-empirical-sin-ab->c": 0.0021999548375606537,
    "T80-median-lin-a->b": 0.0020847490429878237,
    "T80-median-lin-b->a": 0.0025637033581733704,
    "T80-median-lin-ab->c": 0.0023654338717460635,
    "T80-median-sin-a->b": 0.002478384077548981,
    "T80-median-sin-b->a": 0.00257613480091095,
    "T80-median-sin-ab->c": 0.002408837676048279,
    "T150-empirical-lin-a->b": 0.0021068052503797744,
    "T150-empirical-lin-b->a": 0.001984962632921007,
    "T150-empirical-lin-ab->c": 0.0012486819797092015,
    "T150-empirical-sin-a->b": 0.0021446436564127604,
    "T150-empirical-sin-b->a": 0.0015977130466037328,
    "T150-empirical-sin-ab->c": 0.0011734520806206598,
    "T150-median-lin-a->b": 0.0015797566731770834,
    "T150-median-lin-b->a": 0.0015943289862738717,
    "T150-median-lin-ab->c": 0.001515488009982639,
    "T150-median-sin-a->b": 0.0016274776882595487,
    "T150-median-sin-b->a": 0.00123190426296658,
    "T150-median-sin-ab->c": 0.0014459482828776042,
}


def _cases():
    return list(nonsta_gen.cases())


def test_golden_cases_match_the_generator():
    assert [c[0] for c in _cases()] == list(GOLDEN)


def test_torch_matches_main():
    pytest.importorskip("torch")
    for name, X, Y, c, w in _cases():
        got = infer_nonsta_dir(X, Y, c, w, backend="torch")
        # torch computes in float32: on Linux x86_64 (torch 2.15 MKL, AVX-512)
        # the stored values drift by up to 2.7e-5, with three more cases near
        # 1e-5, so the same rtol as the NumPy check below.
        np.testing.assert_allclose(got, GOLDEN[name], rtol=1e-4, err_msg=name)


def test_numpy_matches_main_to_float32_rounding():
    for name, X, Y, c, w in _cases():
        got = infer_nonsta_dir(X, Y, c, w, backend="numpy")
        np.testing.assert_allclose(got, GOLDEN[name], rtol=1e-4, err_msg=name)


def test_numpy_keeps_the_orientation_order():
    """Phase three orients towards the smallest score: same ranking per group."""
    cases = _cases()
    for i in range(0, len(cases), 3):
        group = cases[i : i + 3]
        want = np.argsort([GOLDEN[name] for name, *_ in group])
        got = np.argsort(
            [infer_nonsta_dir(*rest, backend="numpy") for _, *rest in group]
        )
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_phase_three_scores_on_the_ci_tests_backend(backend, binary, monkeypatch):
    """Also with a binary column, where the runners wrap the test in
    ``StratifiedCIT``: the score still follows the inner test's backend."""
    if backend == "torch":
        pytest.importorskip("torch")
    import pandas as pd

    from causalts import run_cdnots, run_cdnots_plus
    from causalts.cdnots import phase3_utils as p3
    from causalts.ci_tests.parcorr import ParCorr

    seen = []
    orig = p3.infer_nonsta_dir

    def spy(*a, **k):
        seen.append(k.get("backend"))
        return orig(*a, **k)

    monkeypatch.setattr(p3, "infer_nonsta_dir", spy)
    rng = np.random.default_rng(3)
    n = 400
    t = np.arange(n) / n
    a = rng.standard_normal(n) + 3 * t  # a fork with shifting means: C-adjacent
    b = a + rng.standard_normal(n) + 2 * t  # undirected lag-0 edges to score
    c = a + rng.standard_normal(n) - 2 * t
    df = pd.DataFrame({"a": a, "b": b, "c": c})
    if binary:
        df["d"] = rng.integers(0, 2, n).astype(float)
    for run in (run_cdnots, run_cdnots_plus):
        seen.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the StratifiedCIT auto-wrap notice
            run(df, ParCorr(df.values, device="cpu", backend=backend), num_lags=1)
        assert seen and set(seen) == {backend}, (run.__name__, seen)


def _degenerate_cases():
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 60
    x = pd.DataFrame({0: rng.standard_normal(n)})
    y = pd.Series(rng.standard_normal(n), name=1)
    c = pd.DataFrame({"c": np.arange(n) / n})
    ones = pd.DataFrame({0: np.ones(n)})
    nan_y = pd.Series(np.r_[np.nan, rng.standard_normal(n - 1)], name=1)
    return {
        "all-zero C": (x, y, pd.DataFrame({"c": np.zeros(n)})),
        "one row": (x.iloc[:1], y.iloc[:1], pd.DataFrame({"c": [0.0]})),
        "constant X": (ones, y, c),
        "NaN in Y": (x, nan_y, c),
    }


@pytest.mark.parametrize("case", sorted(_degenerate_cases()))
def test_degenerate_input_gives_nan_on_both_backends(case):
    """No positive distance to take a median of: NaN (phase three then abstains),
    as torch's median of an empty tensor gives, not an IndexError. Silently, as on
    torch: no NumPy divide/invalid warning even when warnings are errors."""
    import warnings

    X, Y, c = _degenerate_cases()[case]
    backends = ["numpy"]
    try:
        import torch  # noqa: F401

        backends.append("torch")
    except ImportError:
        pass
    for backend in backends:
        with warnings.catch_warnings(), np.errstate(divide="raise", invalid="raise"):
            # NumPy's floating-point divide/invalid warnings must not appear; the
            # one-row "degrees of freedom <= 0" warning is kept, as torch warns too
            warnings.filterwarnings(
                "error",
                message=".*(divide by zero|invalid value)",
                category=RuntimeWarning,
            )
            assert np.isnan(infer_nonsta_dir(X, Y, c, "median", backend=backend))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("constant", ["X", "Y", "C"])
def test_constant_input_returns_nan_before_the_solve(backend, constant, monkeypatch):
    """A zero-variance X, Y or C gives NaN before any kernel solve: on CUDA the
    eigensolver raises on the all-NaN kernel instead of passing NaN through.
    Simulated on CPU with a solver that raises. (No warning check: the
    function's own ``np.errstate(ignore)`` would hide one anyway.)"""
    import pandas as pd

    from causalts.ci_tests._backend import get_backend

    if backend == "torch":
        pytest.importorskip("torch")

    def failing_solve(self, a, *args, **kwargs):
        raise AssertionError("the solve must not run for a constant input")

    monkeypatch.setattr(
        type(get_backend(backend)), "pinv_hermitian_safe", failing_solve
    )
    rng = np.random.default_rng(1)
    n = 50
    X = pd.DataFrame({0: rng.standard_normal(n)})
    Y = pd.Series(rng.standard_normal(n), name=1)
    c = pd.DataFrame({"c": np.arange(n) / n})
    if constant == "X":
        X = pd.DataFrame({0: np.full(n, 3.0)})
    elif constant == "Y":
        Y = pd.Series(np.full(n, -2.0), name=1)
    else:  # a constant C: on some BLAS builds rounding left a finite score
        c = pd.DataFrame({"c": np.full(n, 0.7)})
    assert np.isnan(infer_nonsta_dir(X, Y, c, "median", backend=backend))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_phase_three_abstains_on_degenerate_scores(backend, monkeypatch):
    """Degenerate scores (here: the C column zeroed inside the score) are NaN on
    both backends, and phase three abstains instead of raising."""
    if backend == "torch":
        pytest.importorskip("torch")
    from causalts import run_cdnots
    from causalts.cdnots import phase3_utils as p3
    from causalts.ci_tests.parcorr import ParCorr

    scores = []
    orig = p3.infer_nonsta_dir

    def zero_c(X, Y, c, w, **k):
        s = orig(X, Y, c * 0.0, w, **k)
        scores.append(s)
        return s

    df = _fork_shift()
    ci = ParCorr(df.values, device="cpu", backend=backend)
    want = run_cdnots(df, ci, num_lags=1, include_C=True)
    monkeypatch.setattr(p3, "infer_nonsta_dir", zero_c)
    got = run_cdnots(df, ParCorr(df.values, device="cpu", backend=backend), num_lags=1)
    assert scores and all(np.isnan(s) for s in scores)
    assert isinstance(got.cg_tig, np.ndarray) and got.cg_tig.shape == want.cg_tig.shape


def _fork_shift():
    import pandas as pd

    rng = np.random.default_rng(3)
    n = 400
    t = np.arange(n) / n
    a = rng.standard_normal(n) + 3 * t
    b = a + rng.standard_normal(n) + 2 * t
    c = a + rng.standard_normal(n) - 2 * t
    return pd.DataFrame({"a": a, "b": b, "c": c})


def _main_copy():
    """The frozen origin/main torch implementation (tests/golden/)."""
    pytest.importorskip("torch")
    path = os.path.join(
        os.path.dirname(__file__), "golden", "_main_infer_nonsta_dir.py"
    )
    spec = importlib.util.spec_from_file_location("_main_infer_nonsta_dir", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main_infer_nonsta_dir


def test_torch_is_bit_identical_to_main_in_process():
    """Same build, same device: exactly main's value, not just to rtol."""
    main = _main_copy()
    for name, X, Y, c, w in _cases():
        assert infer_nonsta_dir(X, Y, c, w, backend="torch") == main(X, Y, c, w), name


def test_cdnots_on_torch_is_bit_identical_to_main_scores():
    """End to end: every phase-three score, and the graph, equal those obtained
    with main's implementation swapped in."""
    main = _main_copy()
    from causalts import run_cdnots, run_cdnots_plus
    from causalts.cdnots import phase3_utils as p3
    from causalts.ci_tests.parcorr import ParCorr

    df = _fork_shift()
    orig = p3.infer_nonsta_dir
    for run in (run_cdnots, run_cdnots_plus):
        runs = {}
        for impl in ("port", "main"):
            scores = []

            def score(X, Y, c, w, backend=None, _impl=impl, _scores=scores):
                s = (
                    orig(X, Y, c, w, backend=backend)
                    if _impl == "port"
                    else main(X, Y, c, w)
                )
                _scores.append(s)
                return s

            p3.infer_nonsta_dir = score
            try:
                res = run(
                    df, ParCorr(df.values, device="cpu", backend="torch"), num_lags=1
                )
            finally:
                p3.infer_nonsta_dir = orig
            runs[impl] = (scores, np.asarray(res.cg_tig))
        assert runs["port"][0] and runs["port"][0] == runs["main"][0], run.__name__
        np.testing.assert_array_equal(runs["port"][1], runs["main"][1])
