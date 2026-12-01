# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for the delay validation harness (causalts.experimental.leadlag.validation)."""

import numpy as np
import pytest

from causalts.experimental.leadlag import GENERATORS, calibrate, run_validation_suite


@pytest.mark.parametrize("name", list(GENERATORS))
def test_generators_shapes_and_truth(name):
    x, y, true = GENERATORS[name].func(600, 0)
    assert x.shape == y.shape == true.shape == (600,)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    if GENERATORS[name].h0:
        assert len(np.unique(true[10:])) == 1
    else:
        assert len(np.unique(true[10:])) > 1 or name == "dispersion"


def test_generators_are_reproducible():
    a = GENERATORS["changing_gain"].func(400, 3)
    b = GENERATORS["changing_gain"].func(400, 3)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_calibrate_power_and_size_smoke():
    power = calibrate("drift", n=800, n_seeds=6, n_boot=19)
    size = calibrate("reference", n=800, n_seeds=6, n_boot=19)
    assert power["rejection_rate"] >= 0.5 and power["h0"] is False
    assert size["rejection_rate"] <= 0.5 and size["h0"] is True
    assert set(power) >= {"rejection_rate", "median_gain_per_n", "evidence", "null"}


def test_run_validation_suite_columns():
    out = run_validation_suite(
        n=600, n_seeds=3, generators=["reference", "drift"], n_boot=9
    )
    assert list(out.generator) == ["reference", "drift"]
    assert {"passes", "rejection_rate", "h0", "note"} <= set(out.columns)


@pytest.mark.parametrize("name", ["reference", "missing_blocks"])
def test_generators_and_calibrate_work_for_short_series(name):
    x, y, true = GENERATORS[name].func(100, 0)
    assert x.shape == y.shape == true.shape == (100,)
    out = calibrate(name, n=100, n_seeds=2, n_boot=9)
    assert 0.0 <= out["rejection_rate"] <= 1.0
