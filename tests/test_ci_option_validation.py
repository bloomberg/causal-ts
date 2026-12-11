# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""CI-test constructors reject unknown ``approx`` methods (#274).

A misspelled ``approx`` used to be accepted and then either ran a different
null approximation (LinSigCIGPU treats anything but "gamma"/"perm" as HBE)
or failed much later with an unrelated error, so the typo was hard to spot.
"""

import numpy as np
import pytest

from causalts.ci_tests.kci_gpu import KCIGPU
from causalts.ci_tests.linsig_gpu import LinSigCIGPU
from causalts.ci_tests.pyRcot_gpu import RCOTGPU


@pytest.fixture
def data():
    rng = np.random.default_rng(2)
    return rng.normal(size=(150, 3))


@pytest.mark.parametrize(
    ("cls", "approx"),
    [
        (KCIGPU, "hbe"),
        (KCIGPU, "sw"),
        (KCIGPU, "perm"),
        (KCIGPU, "bootstrap"),
        (RCOTGPU, "hbe"),
        (RCOTGPU, "sw"),
        (RCOTGPU, "perm"),
        (LinSigCIGPU, "hbe"),
        (LinSigCIGPU, "gamma"),
        (LinSigCIGPU, "perm"),
    ],
)
def test_legal_approx_values_construct(data, cls, approx):
    test = cls(data, device="cpu", approx=approx)
    assert test.approx == approx


@pytest.mark.parametrize(
    ("cls", "bad"),
    [
        (KCIGPU, "hbb"),
        (KCIGPU, "gammma"),
        (KCIGPU, "HBE"),
        (RCOTGPU, "hbb"),
        (RCOTGPU, "gamma"),
        (RCOTGPU, "bootstrap"),
        (LinSigCIGPU, "hbb"),
        (LinSigCIGPU, "sw"),
        (LinSigCIGPU, "bootstrap"),
    ],
)
def test_unknown_approx_raises_value_error(data, cls, bad):
    with pytest.raises(ValueError) as excinfo:
        cls(data, device="cpu", approx=bad)
    assert "approx" in str(excinfo.value)
    assert bad in str(excinfo.value)
