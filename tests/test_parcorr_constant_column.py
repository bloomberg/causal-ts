# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""ParCorr on a constant column: p = 1, never NaN."""

import warnings

import numpy as np
import pytest

from causalts.ci_tests.parcorr import ParCorr
from causalts.cli import create_ci_test


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    z = rng.standard_normal(200)
    return np.column_stack(
        [x, np.full(200, 3.0), z, 0.8 * z + rng.standard_normal(200)]
    )


@pytest.mark.parametrize("name", ["parcorr", "parcorr-gpu", "fisherz"])
@pytest.mark.parametrize("cond", [[], [2]])
def test_constant_column_is_independent(data, name, cond):
    # A constant column is independent of everything: p must be 1, never NaN
    # (NaN > alpha is False, so the skeleton search would keep the edge).
    test = create_ci_test(name, data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for x, y in ((0, 1), (1, 3)):
            pval, stat = test(x, y, cond)
            assert pval == 1.0 and stat == 0.0


@pytest.mark.parametrize("name", ["parcorr", "fisherz"])
def test_constant_column_does_not_change_other_tests(data, name):
    pval, stat = create_ci_test(name, data)(2, 3, [])
    assert np.isfinite(pval) and pval < 1e-6 and 0.4 < stat < 0.9


def test_fisherz_constant_conditioning_column_is_ignored(data):
    # A constant Z carries no information: a dependent pair stays dependent,
    # with the same result as the unconditional test (#134).
    test = create_ci_test("fisherz", data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pval, stat = test(2, 3, [1])
    assert np.isfinite(pval) and np.isfinite(stat)
    assert (pval, stat) == pytest.approx(test(2, 3, []))


def test_fisherz_boolean_data():
    # The constant-column check must not use np.ptp, which raises on bool.
    rng = np.random.default_rng(0)
    data = rng.random((200, 3)) > 0.5
    data[:, 2] = True
    test = create_ci_test("fisherz", data)
    assert test(0, 2, []) == (1.0, 0.0)
    pval, stat = test(0, 1, [2])
    assert np.isfinite(pval) and np.isfinite(stat)


def _parcorr(*columns):
    return ParCorr(np.column_stack(columns), device="cpu")


def test_parcorr_constant_column_given_an_empty_z():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(200)
    assert _parcorr(x, np.ones(200))(0, 1, []) == (1.0, 0.0)


@pytest.mark.parametrize("T", [37, 200, 999])
@pytest.mark.parametrize("c", [0.1, 1 / 3, 123.456])
def test_non_representable_constant_conditional(T, c):
    # Centring such a constant leaves ~1e-17, and regressing it on Z leaves
    # round-off that varies (not bit-for-bit constant): still independent.
    # (The removed PartialCorr snapped this to exactly (0, 1); ParCorr leaves
    # the round-off, |r| ~ 1e-17.)
    rng = np.random.default_rng(T)
    x = rng.standard_normal(T)
    z = rng.standard_normal((T, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pval, stat = _parcorr(x, np.full(T, c), z)(0, 1, [2, 3])
    assert abs(stat) < 1e-12 and pval > 1 - 1e-12


def test_small_genuine_residual_keeps_its_dependence():
    # A variable almost explained by Z can still depend on Y through a tiny
    # residual; only a constant input column means independence.
    rng = np.random.default_rng(0)
    z = rng.standard_normal(200)
    y = rng.standard_normal(200)
    pval, stat = _parcorr(z + 1e-11 * y, y, z)(0, 1, [2])
    assert stat > 0.99 and pval < 1e-10
