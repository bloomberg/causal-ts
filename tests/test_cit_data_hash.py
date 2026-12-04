# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""The default ``CIT_Base.data_hash`` follows the array contents."""

import numpy as np

from causalts.ci_tests.cit_test import CIT_Base


def _pair():
    a = np.arange(2000, dtype=float).reshape(200, 10)
    b = a.copy()
    b[150, 5] = 999999.0  # inside the part str() elides
    assert str(a) == str(b)
    return a, b


def test_default_hash_differs_for_data_hidden_by_str():
    a, b = _pair()
    assert CIT_Base(data=a, method="dummy").data_hash != (
        CIT_Base(data=b, method="dummy").data_hash
    )


def test_set_data_hash_differs_for_data_hidden_by_str():
    a, b = _pair()
    t = CIT_Base(data=a, method="dummy")
    before = t.data_hash
    t.set_data(b)
    assert t.data_hash != before
    assert t.data_hash == CIT_Base(data=b, method="dummy").data_hash


def test_hash_is_stable_and_tracks_shape_and_dtype():
    a, _ = _pair()
    h = CIT_Base(data=a, method="dummy").data_hash
    assert CIT_Base(data=a.copy(), method="dummy").data_hash == h
    # Fortran order holds the same values, so it gets the same key.
    assert CIT_Base(data=np.asfortranarray(a), method="dummy").data_hash == h
    assert CIT_Base(data=a.reshape(100, 20), method="dummy").data_hash != h
    assert CIT_Base(data=a.astype(np.float32), method="dummy").data_hash != h
    # Same shape and the same bytes: only the dtype tells these apart.
    zeros_int = np.zeros((4, 4), dtype=np.int64)
    zeros_float = np.zeros((4, 4), dtype=np.float64)
    assert zeros_int.tobytes() == zeros_float.tobytes()
    assert CIT_Base(data=zeros_int, method="dummy").data_hash != (
        CIT_Base(data=zeros_float, method="dummy").data_hash
    )


def test_explicit_data_hash_is_kept():
    a, b = _pair()
    assert CIT_Base(data=a, method="dummy", data_hash="mine").data_hash == "mine"
    t = CIT_Base(data=a, method="dummy")
    t.set_data(b, data_hash="other")
    assert t.data_hash == "other"


def test_cache_files_are_separate_for_data_hidden_by_str(tmp_path):
    a, b = _pair()
    ta = CIT_Base(data=a, method="dummy", cache_dir=str(tmp_path))
    tb = CIT_Base(data=b, method="dummy", cache_dir=str(tmp_path))
    assert ta.cache_file != tb.cache_file
