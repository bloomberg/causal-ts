# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CI-test constructors warn about keyword arguments they ignore (#229)."""

import warnings

import numpy as np
import pytest

from causalts.ci_tests import _REGISTRY, create_ci_test, list_ci_tests, register_ci_test
from causalts.ci_tests.cit_test import CIT_Base
from causalts.cli import _make_ci_test


@pytest.fixture
def data():
    rng = np.random.default_rng(2)
    data = rng.normal(size=(150, 3))
    data[:, 1] += 0.3 * data[:, 0]
    return data


def _unknown_kwarg_warnings(build):
    # Record every warning, whatever the environment's filters, so none is hidden.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = build()
    messages = [str(w.message) for w in caught if "unknown keyword" in str(w.message)]
    return result, messages


@pytest.mark.parametrize(
    ("name", "kwargs", "key", "suggestion"),
    [
        (
            "rcot",
            {"device": "cpu", "approx": "perm", "nperms": 5000},
            "nperms",
            "nperm",
        ),
        ("kci", {"device": "cpu", "approx": "perm", "nperm": 7}, "nperm", "nperms"),
        ("kci", {"device": "cpu", "widht_x": 0.01}, "widht_x", "width_x"),
        ("pcm", {"regressor": "tree"}, "regressor", "regressors"),
    ],
)
def test_unknown_kwarg_warns_naming_the_key(data, name, kwargs, key, suggestion):
    _, messages = _unknown_kwarg_warnings(lambda: create_ci_test(name, data, **kwargs))
    assert len(messages) == 1
    assert f"'{key}'" in messages[0]
    assert f"did you mean '{suggestion}'" in messages[0]


def test_unknown_kwarg_keeps_the_defaults(data):
    test, _ = _unknown_kwarg_warnings(
        lambda: create_ci_test("rcot", data, device="cpu", approx="perm", nperms=5000)
    )
    assert test.nperm == 200
    test, _ = _unknown_kwarg_warnings(
        lambda: create_ci_test("kci", data, device="cpu", widht_x=0.01)
    )
    assert test.width_x == "median"


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("kci", {"device": "cpu"}),
        ("kci", {"device": "cpu", "approx": "perm", "nperms": 7, "width_x": 0.5}),
        (
            "kci",
            {
                "device": "cpu",
                "width_xz": 1.0,
                "width_z": 1.0,
                "lamda": 1e-3,
                "thresh": 1e-5,
            },
        ),
        (
            "rcot",
            {"device": "cpu", "approx": "perm", "nperm": 7, "rcot_backend": "python"},
        ),
        ("pcm", {"regressors": ("ridge",), "projection": "ridge"}),
        # Shared base options and the CLI's device on a CPU-only test
        (
            "pcm",
            {"device": "cpu", "min_samples": 20, "order_independent": True, "seed": 3},
        ),
    ],
)
def test_valid_kwargs_stay_quiet(data, name, kwargs):
    _, messages = _unknown_kwarg_warnings(lambda: create_ci_test(name, data, **kwargs))
    assert messages == []


def test_valid_kci_options_are_applied(data):
    test, _ = _unknown_kwarg_warnings(
        lambda: create_ci_test("kci", data, device="cpu", nperms=7, width_x=0.5)
    )
    assert test.nperms == 7
    assert test.width_x == 0.5
    assert test.kci_ci_kwargs["nperms"] == 7


@pytest.mark.parametrize("name", list_ci_tests())
def test_cli_factory_builds_every_test_quietly(data, name):
    # The CLI passes device (and seed) to every test, including CPU-only ones.
    _, messages = _unknown_kwarg_warnings(
        lambda: _make_ci_test(name, data, "cpu", seed=1)
    )
    assert messages == []


def test_registered_custom_test_warns_and_keeps_its_options(data):
    @register_ci_test("_unknown_kwargs_custom")
    class CustomCIT(CIT_Base):
        def __init__(self, data, n_draws=100, **kwargs):
            self.n_draws = n_draws
            super().__init__(data=data, method="custom", **kwargs)

        def __call__(self, X, Y, condition_set=None):
            return 1.0, 0.0

    try:
        test, quiet = _unknown_kwarg_warnings(
            lambda: create_ci_test(
                "_unknown_kwargs_custom", data, n_draws=50, device="cpu"
            )
        )
        assert quiet == []
        assert test.n_draws == 50
        _, messages = _unknown_kwarg_warnings(
            lambda: create_ci_test("_unknown_kwargs_custom", data, n_draw=50)
        )
        assert len(messages) == 1
        assert "'n_draw' (did you mean 'n_draws'?)" in messages[0]
    finally:
        _REGISTRY.pop("_unknown_kwargs_custom", None)


def test_unrelated_type_error_still_propagates(data):
    @register_ci_test("_unknown_kwargs_broken")
    class BrokenCIT(CIT_Base):
        def __init__(self, data, **kwargs):
            super().__init__(data=data, method="broken", **kwargs)
            raise TypeError("something else went wrong")

    try:
        with pytest.raises(TypeError, match="something else went wrong"):
            create_ci_test("_unknown_kwargs_broken", data, device="cpu")
    finally:
        _REGISTRY.pop("_unknown_kwargs_broken", None)


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [("kci", {"device": "cpu", "nperm": 7}), ("pcm", {"regressor": "tree"})],
)
def test_warning_points_at_the_caller(data, name, kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        create_ci_test(name, data, **kwargs)
    (w,) = [w for w in caught if "unknown keyword" in str(w.message)]
    assert w.filename == __file__
