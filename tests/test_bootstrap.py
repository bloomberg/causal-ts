# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for ``temporal_bootstrap``."""

import types

import numpy as np
import pandas as pd
import pytest

from causalts import temporal_bootstrap


def _df(T=100, cols=("a", "b")):
    return pd.DataFrame(
        np.random.default_rng(0).normal(size=(T, len(cols))), columns=list(cols)
    )


def _const_fn(shape=(2, 2, 2)):
    def fn(window):
        return np.zeros(shape)

    return fn


def test_each_run_keeps_its_own_output_when_discovery_fn_reuses_a_buffer():
    buffer = np.zeros((1, 1, 2))
    count = [0]

    def reuse_output(window):
        count[0] += 1
        buffer[0, 0, 1] = count[0]
        return buffer

    r = temporal_bootstrap(
        pd.DataFrame({"X": range(30)}),
        reuse_output,
        n_bootstrap=3,
        window_frac=0.5,
        show_progress=False,
    )

    assert [float(g[0, 0, 1]) for g in r["graphs"]] == [1.0, 2.0, 3.0]
    assert float(r["persistence"][0, 0, 1]) == 2.0


def test_same_seed_reproduces_persistence():
    def window_stat(window):
        m = float(window["a"].mean())
        return np.array([[[m, 0.0], [0.0, m]]])

    r1 = temporal_bootstrap(
        _df(),
        window_stat,
        n_bootstrap=8,
        window_frac=0.5,
        seed=123,
        show_progress=False,
    )
    r2 = temporal_bootstrap(
        _df(),
        window_stat,
        n_bootstrap=8,
        window_frac=0.5,
        seed=123,
        show_progress=False,
    )

    np.testing.assert_allclose(r1["persistence"], r2["persistence"])
    assert len(r1["graphs"]) == len(r2["graphs"]) == 8
    for g1, g2 in zip(r1["graphs"], r2["graphs"]):
        np.testing.assert_allclose(g1, g2)


def test_persistence_in_unit_interval_for_binary_outputs():
    def binary_fn(window):
        c = np.corrcoef(window.to_numpy().T)
        g = (np.abs(c) > 0.2).astype(float)
        return np.stack([g, g], axis=-1)  # shape (2, 2, 2)

    r = temporal_bootstrap(
        _df(T=120),
        binary_fn,
        n_bootstrap=10,
        window_frac=0.5,
        seed=1,
        show_progress=False,
    )

    p = r["persistence"]
    assert p.shape == (2, 2, 2)
    assert np.all(p >= 0.0)
    assert np.all(p <= 1.0)


def test_partly_failing_discovery_fn_records_errors():
    calls = {"n": 0}

    def flaky(window):
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise RuntimeError("boom")
        return np.zeros((2, 2, 2))

    # Failed windows now warn; the result is unchanged.
    with pytest.warns(UserWarning, match="3 of 9 runs failed.*RuntimeError: boom"):
        r = temporal_bootstrap(
            _df(), flaky, n_bootstrap=9, window_frac=0.5, seed=3, show_progress=False
        )

    assert r["n_success"] == 6
    assert r["n_errors"] == 3
    assert [i for i, _ in r["errors"]] == [2, 5, 8]
    assert all("boom" in msg for _, msg in r["errors"])
    assert r["persistence"].shape == (2, 2, 2)


def test_all_runs_failing_raises_runtime_error():
    def always_fail(window):
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError, match="All 2 bootstrap runs failed"):
        temporal_bootstrap(
            _df(), always_fail, n_bootstrap=2, window_frac=0.5, show_progress=False
        )


@pytest.mark.parametrize(
    "bad_frac", [0.0, 1.0, 1.5, -0.5, float("nan"), float("inf"), "0.5"]
)
def test_window_frac_outside_open_unit_interval_raises(bad_frac):
    with pytest.raises(ValueError, match="window_frac"):
        temporal_bootstrap(
            _df(), _const_fn(), window_frac=bad_frac, show_progress=False
        )


def test_too_small_window_message_says_to_increase_window_frac():
    with pytest.raises(ValueError, match="Increase window_frac"):
        temporal_bootstrap(_df(), _const_fn(), window_frac=0.05, show_progress=False)


@pytest.mark.parametrize("bad_n", [0, -3, 2.5, "20", True])
def test_invalid_n_bootstrap_raises(bad_n):
    with pytest.raises(ValueError, match="n_bootstrap"):
        temporal_bootstrap(_df(), _const_fn(), n_bootstrap=bad_n, show_progress=False)


def test_mismatched_output_shapes_raise_clear_error():
    calls = {"n": 0}

    def growing(window):
        calls["n"] += 1
        return np.zeros((2, 2, 2)) if calls["n"] == 1 else np.zeros((3, 3, 3))

    with pytest.raises(ValueError) as excinfo:
        temporal_bootstrap(
            _df(), growing, n_bootstrap=3, window_frac=0.5, show_progress=False
        )

    msg = str(excinfo.value)
    assert "run 1" in msg
    assert "(3, 3, 3)" in msg
    assert "(2, 2, 2)" in msg


def _window_fn_failing_on_run(fail_on):
    calls = {"n": 0}

    def fn(window):
        calls["n"] += 1
        if calls["n"] == fail_on:
            raise RuntimeError("boom")
        a = window["a"].to_numpy()
        return np.stack([np.outer(a[:2], a[1:3]), np.outer(a[2:4], a[3:5])], axis=-1)

    return fn


def test_retain_graphs_false_matches_default_persistence():
    kwargs = dict(n_bootstrap=7, window_frac=0.5, seed=5, show_progress=False)
    with pytest.warns(UserWarning, match="1 of 7 runs failed"):
        full = temporal_bootstrap(_df(), _window_fn_failing_on_run(3), **kwargs)
    with pytest.warns(UserWarning, match="1 of 7 runs failed"):
        lean = temporal_bootstrap(
            _df(), _window_fn_failing_on_run(3), retain_graphs=False, **kwargs
        )

    assert lean["graphs"] is None
    assert len(full["graphs"]) == 6
    assert np.allclose(lean["persistence"], full["persistence"])
    assert lean["n_success"] == full["n_success"] == 6
    assert lean["n_errors"] == full["n_errors"] == 1
    assert [i for i, _ in lean["errors"]] == [2]
    assert lean["window_size"] == full["window_size"]


def test_retain_graphs_false_does_not_alias_a_reused_buffer():
    # Runs write 1, 10, 100 into one buffer, so the mean is 37.  A total that
    # aliased the buffer would instead end at 2 * 100, giving 200 / 3.
    buffer = np.zeros((1, 1, 2))
    values = iter([1.0, 10.0, 100.0])

    def reuse_output(window):
        buffer[0, 0, 1] = next(values)
        return buffer

    r = temporal_bootstrap(
        pd.DataFrame({"X": range(30)}),
        reuse_output,
        n_bootstrap=3,
        window_frac=0.5,
        show_progress=False,
        retain_graphs=False,
    )

    assert float(r["persistence"][0, 0, 1]) == 37.0


def test_retain_graphs_false_all_runs_failing_raises_runtime_error():
    def always_fail(window):
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError, match="All 2 bootstrap runs failed"):
        temporal_bootstrap(
            _df(),
            always_fail,
            n_bootstrap=2,
            window_frac=0.5,
            show_progress=False,
            retain_graphs=False,
        )


def test_retain_graphs_false_mismatched_output_shapes_raise_clear_error():
    calls = {"n": 0}

    def growing(window):
        calls["n"] += 1
        return np.zeros((2, 2, 2)) if calls["n"] == 1 else np.zeros((3, 3, 3))

    with pytest.raises(ValueError, match=r"run 1.*\(3, 3, 3\).*\(2, 2, 2\)"):
        temporal_bootstrap(
            _df(),
            growing,
            n_bootstrap=3,
            window_frac=0.5,
            show_progress=False,
            retain_graphs=False,
        )


def test_no_failure_warning_when_every_run_succeeds():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        temporal_bootstrap(_df(), _const_fn(), n_bootstrap=3, show_progress=False)


@pytest.mark.parametrize(
    "output, name",
    [
        (types.SimpleNamespace(cg_tig=np.zeros((2, 2, 2))), "SimpleNamespace"),
        (None, "NoneType"),
    ],
)
def test_non_array_output_raises_clear_type_error(output, name):
    """Returning the result object failed with "unsupported operand"."""
    with pytest.raises(TypeError, match=f"it returned {name}.*result.cg_tig"):
        temporal_bootstrap(_df(), lambda w: output, n_bootstrap=2, show_progress=False)


def test_object_array_of_numbers_still_averages():
    """Unchanged: an object-dtype array of numbers averages as before."""
    r = temporal_bootstrap(
        _df(),
        lambda w: np.array([[1, 0], [0, 1]], dtype=object),
        n_bootstrap=2,
        show_progress=False,
    )
    assert np.allclose(np.asarray(r["persistence"], dtype=float), np.eye(2))


def test_all_failed_message_has_no_output_hint_for_other_errors():
    def always_fail(window):
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError) as info:
        temporal_bootstrap(
            _df(), always_fail, n_bootstrap=2, window_frac=0.5, show_progress=False
        )
    assert "result.cg_tig" not in str(info.value)
    assert "nope" in str(info.value)


def test_all_failed_message_hints_at_array_output():
    with pytest.raises(RuntimeError, match=r"result.cg_tig rather than"):
        temporal_bootstrap(
            _df(),
            lambda w: types.SimpleNamespace(),
            n_bootstrap=2,
            show_progress=False,
            retain_graphs=False,
        )


def test_none_output_without_retained_graphs_warns_and_keeps_nan():
    """retain_graphs=False reads None as NaN; that call succeeds, so it only warns."""
    with pytest.warns(UserWarning, match="None is read as NaN"):
        r = temporal_bootstrap(
            _df(),
            lambda w: None,
            n_bootstrap=2,
            show_progress=False,
            retain_graphs=False,
        )
    assert np.isnan(r["persistence"])
    assert r["n_success"] == 2


def test_result_object_without_retained_graphs_raises_runtime_error_with_hint():
    with pytest.raises(RuntimeError, match="result.cg_tig"):
        temporal_bootstrap(
            _df(),
            lambda w: types.SimpleNamespace(cg_tig=np.zeros((2, 2, 2))),
            n_bootstrap=2,
            show_progress=False,
            retain_graphs=False,
        )


def test_array_output_does_not_warn_about_scalars():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for retain in (True, False):
            temporal_bootstrap(
                _df(),
                _const_fn(),
                n_bootstrap=2,
                show_progress=False,
                retain_graphs=retain,
            )


def test_numeric_scalar_output_warns_and_still_averages():
    with pytest.warns(UserWarning, match=r"returned a scalar \(float\)"):
        r = temporal_bootstrap(_df(), lambda w: 1.0, n_bootstrap=2, show_progress=False)
    assert r["persistence"] == 1.0
