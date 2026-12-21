# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""KCI, RCoT and LinSig check ``approx`` when they are built.

An unknown value raises ``ValueError`` naming the accepted values, instead of
quietly running another null or failing at the first test. Also: LinSig's
ignored ``path_transform`` warns, and its lag-structured permutation error
names the valid values.
"""

import warnings

import numpy as np
import pytest

from causalts.ci_tests import KCI, LinSig, RCoT

ACCEPTED = {
    KCI: ("perm", "bootstrap", "sw", "hbe"),
    RCoT: ("hbe", "sw", "perm"),
    LinSig: ("gamma", "hbe", "perm"),
}


@pytest.fixture
def data():
    return np.random.default_rng(0).normal(size=(80, 3))


@pytest.mark.parametrize(
    "cls, approx",
    [(cls, approx) for cls, values in ACCEPTED.items() for approx in values],
)
def test_accepted_approx_builds_without_warning(data, cls, approx):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cls(data, approx=approx).approx == approx


@pytest.mark.parametrize(
    "cls, bad",
    [
        (KCI, "gama"),
        (KCI, "gamma"),
        (RCoT, "gamma"),
        (RCoT, "bootstrap"),
        (LinSig, "gama"),
        (LinSig, "sw"),
    ],
)
def test_unknown_approx_raises_at_construction(data, cls, bad):
    with pytest.raises(ValueError) as err:
        cls(data, approx=bad)
    msg = str(err.value)
    assert "approx" in msg
    assert repr(bad) in msg
    for value in ACCEPTED[cls]:
        assert repr(value) in msg


def test_kci_auto_device_records_only_the_given_arguments(data):
    # device="auto" keeps the constructor arguments to build the CPU / CUDA
    # copies; the approx check must not add a default to them.
    assert KCI(data, device="auto")._device_ctor[1] == {}


def test_linsig_path_transform_warns_and_is_ignored(data):
    with pytest.warns(UserWarning, match=r"path_transform='lead_lag' is ignored"):
        bad = LinSig(data, path_transform="lead_lag")
    good = LinSig(data)
    assert bad(0, 1, [2]) == good(0, 1, [2])


def test_linsig_perm_on_row_paths_names_the_options(data):
    ci = LinSig(data, approx="perm", nperms=10)
    ci.set_lag_structure(3, [0])
    with pytest.raises(ValueError, match=r"approx='gamma' or 'hbe'"):
        ci(0, 1)
