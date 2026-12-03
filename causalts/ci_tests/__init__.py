# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib

_REGISTRY = {}

_LAZY_REGISTRY = {
    "parcorr-gpu": ("causalts.ci_tests.parcorr_gpu", "ParCorrGPU"),
    "kci": ("causalts.ci_tests.kci_gpu", "KCIGPU"),
    "rcot": ("causalts.ci_tests.pyRcot_gpu", "RCOTGPU"),
    "cmiknn": ("causalts.ci_tests.cmiknn", "CMIKNN"),
    "cmiknn-gpu": ("causalts.ci_tests.cmiknn_gpu", "CMIknnGPU"),
    "parcorr": ("causalts.ci_tests.parcorr", "PartialCorr"),
    "splitkci": ("causalts.ci_tests.splitkci_gpu", "SplitKCIGPU"),
    "dfcit": ("causalts.ci_tests.dfcit_gpu", "DFCITGPU"),
    "linsig": ("causalts.ci_tests.linsig_gpu", "LinSigCIGPU"),
    # Deprecated alias for "linsig"; warns on construction.
    "sigkci": ("causalts.ci_tests.sigkci_gpu", "SigKCIGPU"),
    "gcmi": ("causalts.ci_tests.gcmi_gpu", "GCMIGPU"),
    "cmiknn-mixed-gpu": ("causalts.ci_tests.cmiknn_mixed_gpu", "CMIknnMixedGPU"),
    "gsquared": ("causalts.ci_tests.causallearn_tests", "CausalLearnGsq"),
    "fisherz": ("causalts.ci_tests.causallearn_tests", "CausalLearnFisherZ"),
    "chisq": ("causalts.ci_tests.causallearn_tests", "CausalLearnChisq"),
    "gcm": ("causalts.ci_tests.gcm", "GCM"),
    "wgcm": ("causalts.ci_tests.wgcm", "WGCM"),
    "pcm": ("causalts.ci_tests.pcm", "PCM"),
    "raft": ("causalts.ci_tests.raft", "RAFTCI"),
    "rift": ("causalts.ci_tests.raft", "RIFTCI"),
}


def register_ci_test(name):
    """Decorator to register a custom CI test class by name.

    Example::

        from causalts.ci_tests import register_ci_test
        from causalts.ci_tests.cit_test import CIT_Base

        @register_ci_test("my_test")
        class MyCITest(CIT_Base):
            def __init__(self, data, **kwargs):
                super().__init__(data=data, method="my_test", **kwargs)

            def __call__(self, X, Y, condition_set=None):
                # Return (p_value, test_statistic)
                ...

    Options go in as named ``__init__`` parameters. Keys the class only reads
    back from ``kwargs`` after ``super().__init__`` must be listed in a
    ``_kwargs_read_by_subclass`` frozenset, or constructing the test warns that
    they are unknown.
    """

    def decorator(cls):
        _REGISTRY[name] = cls
        return cls

    return decorator


def create_ci_test(name, data, **kwargs):
    """Instantiate a CI test by its registered name.

    Parameters
    ----------
    name : str
        Registered name (e.g. ``"splitkci"``, ``"parcorr-gpu"``).
    data : np.ndarray
        Data array of shape ``(T, d)``.
    **kwargs
        Passed to the test constructor (e.g. ``device="cuda"``). ``device`` is
        dropped for CPU-only tests whose constructor does not take it. For
        ``"cmiknn-mixed-gpu"``, ``discrete_cols`` defaults to the columns of
        ``data`` that look discrete.

    Returns
    -------
    CIT_Base instance
    """
    if name in _REGISTRY:
        cls = _REGISTRY[name]
    elif name in _LAZY_REGISTRY:
        mod_path, cls_name = _LAZY_REGISTRY[name]
        cls = getattr(importlib.import_module(mod_path), cls_name)
        _REGISTRY[name] = cls
    else:
        raise ValueError(
            f"Unknown CI test '{name}'. Available: {sorted(list_ci_tests())}"
        )
    if name == "cmiknn-mixed-gpu" and "discrete_cols" not in kwargs:
        import numpy as np
        import pandas as pd

        from ..cdnots.phase3_utils import _detect_discrete_cols

        arr = np.asarray(data)
        # Too few rows to tell discrete from continuous (e.g. a placeholder that
        # a discovery run replaces): assume continuous.
        kwargs["discrete_cols"] = (
            _detect_discrete_cols(pd.DataFrame(arr), len(arr))
            if arr.ndim == 2 and len(arr) >= 20
            else []
        )
    try:
        return cls(data=data, **kwargs)
    except TypeError as e:
        # CPU-only tests (parcorr, cmiknn, ...) take no device argument
        if "device" not in kwargs or "unexpected keyword argument 'device'" not in str(
            e
        ):
            raise
        kwargs.pop("device")
        return cls(data=data, **kwargs)


def list_ci_tests():
    """Return sorted list of all registered CI test names."""
    return sorted(set(_REGISTRY.keys()) | set(_LAZY_REGISTRY.keys()))


_CLASS_TO_MODULE = {
    cls_name: mod_path for mod_path, cls_name in _LAZY_REGISTRY.values()
}
# Exported classes that are wrappers rather than registered tests.
_CLASS_TO_MODULE["StratifiedCIT"] = "causalts.ci_tests.stratified_cit"
_CLASS_TO_MODULE["MIPooledCIT"] = "causalts.ci_tests.mi_pooled"


def __getattr__(name):
    """Lazy import CI test classes by name.

    Allows ``from causalts.ci_tests import SplitKCIGPU`` without eagerly
    loading torch or other heavy dependencies.
    """
    if name in _CLASS_TO_MODULE:
        mod = importlib.import_module(_CLASS_TO_MODULE[name])
        cls = getattr(mod, name)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module 'causalts.ci_tests' has no attribute {name!r}")
