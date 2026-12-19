# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The CMIknn shuffle test's Z-neighbours: max-norm, ties broken by index."""

import numpy as np
import pytest

from causalts.ci_tests import _shuffle_neighbors as nbrs


def _brute(z, k):
    d = np.abs(z[:, None, :] - z[None, :, :]).max(axis=2)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def _z(kind, T, dz, rng):
    if kind == "ranks":
        return rng.standard_normal((T, dz)).argsort(0).argsort(0).astype(float)
    if kind == "few-values":  # tie groups far larger than k
        return rng.integers(0, 3, size=(T, dz)).astype(float)
    return rng.standard_normal((T, dz))


@pytest.mark.parametrize("kind", ["ranks", "few-values", "continuous"])
@pytest.mark.parametrize("dz", [1, 2, 3])
@pytest.mark.parametrize("T,k", [(7, 7), (60, 1), (200, 5), (200, 13)])
def test_matches_stable_brute_force(kind, dz, T, k):
    z = _z(kind, T, dz, np.random.default_rng(T * 10 + dz))
    got = nbrs.shuffle_neighbors(z, k)
    assert got.dtype == np.int32 and got.shape == (T, k)
    np.testing.assert_array_equal(got, _brute(z, k))


def test_tie_group_at_the_kth_distance_keeps_the_lowest_indices():
    # Row 0 at the origin; rows 1-8 all at max-norm distance 1.
    z = np.array(
        [[0, 0], [1, 1], [-1, 0], [0, 1], [1, -1], [-1, -1], [1, 0], [0, -1], [-1, 1]],
        dtype=float,
    )
    assert nbrs.shuffle_neighbors(z, 4)[0].tolist() == [0, 1, 2, 3]


def test_all_rows_tied_keeps_the_first_rows():
    # Every distance is 0: each row gets rows 0, 1, 2, so rows 3-5 are not in
    # their own lists (more than k rows share their value).
    got = nbrs.shuffle_neighbors(np.zeros((6, 2)), 3)
    assert (got == [0, 1, 2]).all()


@pytest.mark.parametrize("k", [0, 8])
def test_k_out_of_range_raises(k):
    with pytest.raises(ValueError):
        nbrs.shuffle_neighbors(np.zeros((7, 1)), k)


def test_constant_z_is_fast_and_small():
    # Constant Z (e.g. transform=None): one tie group of all T rows. Each
    # distinct row is searched once, so this needs no T x T candidates.
    got = nbrs.shuffle_neighbors(np.ones((20000, 2)), 5)
    assert (got == [0, 1, 2, 3, 4]).all()


@pytest.mark.parametrize("kind", ["ranks", "few-values", "continuous"])
def test_batched_candidates_match_brute_force(kind, monkeypatch):
    monkeypatch.setattr(nbrs, "_MAX_CANDIDATES", 37)
    z = _z(kind, 150, 2, np.random.default_rng(5))
    np.testing.assert_array_equal(nbrs.shuffle_neighbors(z, 5), _brute(z, 5))
