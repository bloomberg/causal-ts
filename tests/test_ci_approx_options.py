# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""KCI and LinSig: unknown ``approx`` / ignored ``path_transform`` warn.

The warnings leave every p-value unchanged; the conditional KCI error and the
lag-structured LinSig permutation error now name the valid values.
"""

import warnings

import numpy as np
import pytest

from causalts.ci_tests import KCI, LinSig


@pytest.fixture
def data():
    return np.random.default_rng(0).normal(size=(80, 3))


def _quiet(cls, x, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(x, **kw)


@pytest.mark.parametrize("approx", ["perm", "bootstrap", "sw", "hbe"])
def test_kci_known_approx_does_not_warn(data, approx):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        KCI(data, approx=approx, nperms=20)


def test_kci_unknown_approx_warns_and_keeps_the_gamma_p(data):
    with pytest.warns(UserWarning, match=r"approx='gamma' is not one of"):
        bad = KCI(data, approx="gamma")
    # unconditional: the same gamma null as "sw"
    assert bad(0, 1) == _quiet(KCI, data, approx="sw")(0, 1)


def test_kci_unknown_approx_conditional_raises_valueerror(data):
    bad = _quiet(KCI, data, approx="gamma")
    with pytest.raises(ValueError, match=r"approx='gamma' is not supported"):
        bad(0, 1, [2])


@pytest.mark.parametrize("approx", ["gamma", "hbe", "perm"])
def test_linsig_known_approx_does_not_warn(data, approx):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LinSig(data, approx=approx, nperms=20)


def test_linsig_unknown_approx_warns_and_keeps_the_hbe_p(data):
    with pytest.warns(UserWarning, match=r"approx='sw' is not one of"):
        bad = LinSig(data, approx="sw")
    good = _quiet(LinSig, data, approx="hbe")
    assert bad(0, 1, [2]) == good(0, 1, [2])
    assert bad(0, 1) == good(0, 1)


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
