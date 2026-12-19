# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conditional-independence tests and their name registry.

Each built-in test has one registry name; the device (``device=``) and array
library (``backend=``) decide where it runs, not the name. ``parcorr``,
``cmiknn`` and ``cmiknn-mixed`` were ``parcorr-gpu``, ``cmiknn-gpu`` and
``cmiknn-mixed-gpu``; the old names still work as aliases of the new ones,
with a ``FutureWarning`` (once per name and process).
:func:`resolve_ci_test` turns any accepted name into a :class:`CITestSpec`, and
code that needs to know something about a named test asks the spec, not the
spelling.

The PCMCI wrappers (:mod:`causalts.tigramite_discovery`) take these names too
(run through an adapter); tigramite's own tests are ``"tigramite:<name>"``,
e.g. ``"tigramite:parcorr"``; with no ``ci_test`` they run the causal-ts ``"parcorr"``.
"""

import importlib
import sys
from typing import NamedTuple

#: Tests registered with :func:`register_ci_test`.
_REGISTRY = {}
#: Spec flags given to :func:`register_ci_test`, by registered name.
_REGISTRY_FLAGS = {}

_LAZY_REGISTRY = {
    "parcorr": ("causalts.ci_tests.parcorr", "ParCorr"),
    "parcorr-hac": ("causalts.ci_tests.parcorr_hac", "ParCorrHAC"),
    "kci": ("causalts.ci_tests.kci", "KCI"),
    "rcot": ("causalts.ci_tests.rcot", "RCoT"),
    "cmiknn": ("causalts.ci_tests.cmiknn", "CMIknn"),
    "splitkci": ("causalts.ci_tests.splitkci", "SplitKCI"),
    "dfcit": ("causalts.ci_tests.dfcit", "DFCIT"),
    "linsig": ("causalts.ci_tests.linsig", "LinSig"),
    "gcmi": ("causalts.ci_tests.gcmi", "GCMI"),
    "cmiknn-mixed": ("causalts.ci_tests.cmiknn_mixed", "CMIknnMixed"),
    "gsquared": ("causalts.ci_tests.causallearn_tests", "CausalLearnGsq"),
    "fisherz": ("causalts.ci_tests.causallearn_tests", "CausalLearnFisherZ"),
    "chisq": ("causalts.ci_tests.causallearn_tests", "CausalLearnChisq"),
    "gcm": ("causalts.ci_tests.gcm", "GCM"),
    "wgcm": ("causalts.ci_tests.wgcm", "WGCM"),
    "pcm": ("causalts.ci_tests.pcm", "PCM"),
    "raft": ("causalts.ci_tests.raft", "RAFTCI"),
    "rift": ("causalts.ci_tests.raft", "RIFTCI"),
}

#: Former names, accepted as aliases of the current ones.
_ALIASES = {
    "parcorr-gpu": "parcorr",
    "cmiknn-gpu": "cmiknn",
    "cmiknn-mixed-gpu": "cmiknn-mixed",
}

#: Properties of the built-in tests (see :class:`CITestSpec`).
_LINEAR = frozenset({"parcorr", "parcorr-hac", "fisherz"})
_AUTO_DISCRETE = frozenset({"cmiknn-mixed"})
_EXPENSIVE = frozenset({"kci", "cmiknn", "cmiknn-mixed", "dfcit", "linsig"})

# Classes loaded from _LAZY_REGISTRY, by registry name.
_LOADED = {}


class CITestSpec(NamedTuple):
    """What the registry knows about a CI-test name (see :func:`resolve_ci_test`).

    Attributes
    ----------
    name : str
        The registry name (an alias is replaced by its current name).
    requested : str
        The name as given.
    builtin : bool
        A built-in test (not one added with :func:`register_ci_test`).
    linear : bool
        Tests linear (partial-correlation) dependence only.
    auto_discrete_cols : bool
        Takes ``discrete_cols``, which :func:`create_ci_test` detects from the
        data when not given.
    expensive : bool
        Slow per call: kernel, nearest-neighbour, resampling (dfcit) or
        signature (linsig) cost growing faster than T.
    """

    name: str
    requested: str
    builtin: bool = True
    linear: bool = False
    auto_discrete_cols: bool = False
    expensive: bool = False

    @property
    def is_alias(self):
        """True when ``requested`` is a former name of ``name``."""
        return self.requested != self.name


def resolve_ci_test(name):
    """The :class:`CITestSpec` of a registered CI-test name or alias.

    Raises ``ValueError`` for a name that is neither registered nor an alias.
    A test added with :func:`register_ci_test` wins over a built-in name it
    overrides.
    """
    if not isinstance(name, str):
        raise TypeError(f"CI-test name must be a string, got {type(name).__name__}")
    if name in _REGISTRY:
        return CITestSpec(name, name, builtin=False, **_registered_flags(name))
    canonical = _ALIASES.get(name, name)
    if canonical != name:
        _warn_alias(name, canonical)
    if canonical in _REGISTRY:
        return CITestSpec(
            canonical, name, builtin=False, **_registered_flags(canonical)
        )
    if canonical not in _LAZY_REGISTRY:
        from ._renamed import RETIRED_TESTS

        if name in RETIRED_TESTS:
            raise ValueError(
                f"CI test '{name}' was removed; use '{RETIRED_TESTS[name]}'."
            )
        raise ValueError(
            f"Unknown CI test '{name}'. Available: {sorted(list_ci_tests())}"
        )
    return CITestSpec(canonical, name, **_builtin_flags(canonical))


# Former names already warned about. The library resolves the same string
# several times per call (create_ci_test, discover, the GRACE factory, the
# CLI), and its own warnings.catch_warnings() blocks reset the per-line
# dedup, so warn once per name and process.
_WARNED_ALIASES = set()


def _warn_alias(name, canonical):
    if name in _WARNED_ALIASES:
        return
    from ._renamed import warn_former

    warn_former(f"CI-test name {name!r}", repr(canonical))
    _WARNED_ALIASES.add(name)  # after: an "error" filter raising leaves it unwarned


def _builtin_flags(name):
    canonical = _ALIASES.get(name, name)
    return {
        "linear": canonical in _LINEAR,
        "auto_discrete_cols": canonical in _AUTO_DISCRETE,
        "expensive": canonical in _EXPENSIVE,
    }


def _registered_flags(name):
    """A registered test's flags: those of the built-in name it overrides
    (all False for a new name), replaced by any given to
    :func:`register_ci_test`."""
    flags = _builtin_flags(name)
    flags.update(_REGISTRY_FLAGS.get(name, {}))
    return flags


def ci_test_class(name):
    """The class a registered CI-test name or alias builds."""
    spec = resolve_ci_test(name)
    if not spec.builtin:
        return _REGISTRY[spec.name]
    cls = _LOADED.get(spec.name)
    if cls is None:
        mod_path, cls_name = _LAZY_REGISTRY[spec.name]
        cls = getattr(importlib.import_module(mod_path), cls_name)
        _LOADED[spec.name] = cls
    return cls


def register_ci_test(
    name, *, override=False, linear=None, auto_discrete_cols=None, expensive=None
):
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

    A built-in name or alias (e.g. ``"parcorr"``, ``"parcorr-gpu"``) raises
    ``ValueError`` unless ``override=True``, which makes that name build the
    registered class instead. An alias is stored under its registry name, so
    overriding ``"parcorr-gpu"`` replaces ``"parcorr"`` too.

    ``linear``, ``auto_discrete_cols`` and ``expensive`` set the name's
    :class:`CITestSpec` flags, which other code branches on. ``None`` (the
    default) keeps the flags of the built-in name being overridden (so an
    override of ``"parcorr"`` stays linear), and ``False`` for a new name.
    """
    if (name in _LAZY_REGISTRY or name in _ALIASES) and not override:
        raise ValueError(
            f"'{name}' is a built-in CI-test name; pass override=True to replace it"
        )
    if name in _ALIASES:
        _warn_alias(name, _ALIASES[name])
    name = _ALIASES.get(name, name)  # one entry for a name and its aliases

    given = {
        k: bool(v)
        for k, v in (
            ("linear", linear),
            ("auto_discrete_cols", auto_discrete_cols),
            ("expensive", expensive),
        )
        if v is not None
    }

    def decorator(cls):
        _REGISTRY[name] = cls
        _REGISTRY_FLAGS[name] = given
        return cls

    return decorator


def _default_discrete_cols(data):
    """``discrete_cols`` for ``cmiknn-mixed`` when the caller gives none."""
    import numpy as np
    import pandas as pd

    from ..cdnots.phase3_utils import _detect_discrete_cols

    arr = np.asarray(data)
    # Too few rows to tell discrete from continuous (e.g. a placeholder that a
    # discovery run replaces): assume continuous.
    if arr.ndim == 2 and len(arr) >= 20:
        return _detect_discrete_cols(pd.DataFrame(arr), len(arr))
    return []


def create_ci_test(name, data, **kwargs):
    """Instantiate a CI test by its registered name.

    Parameters
    ----------
    name : str
        Registered name (e.g. ``"splitkci"``, ``"parcorr"``) or a former name
        (``"parcorr-gpu"``, ``"cmiknn-gpu"``, ``"cmiknn-mixed-gpu"``).
    data : np.ndarray
        Data array of shape ``(T, d)``.
    **kwargs
        Passed to the test constructor (e.g. ``device="cuda"``,
        ``backend="numpy"``). ``device`` is dropped for CPU-only tests whose
        constructor does not take it. For ``"cmiknn-mixed"``,
        ``discrete_cols`` defaults to the columns of ``data`` that look
        discrete.

    Returns
    -------
    CIT_Base instance
        With ``ci_test_name`` (the registry name) and ``ci_test_requested``
        (the name as given) set, for :func:`device_record`.
    """
    spec = resolve_ci_test(name)
    cls = ci_test_class(name)
    if spec.auto_discrete_cols and "discrete_cols" not in kwargs:
        kwargs["discrete_cols"] = _default_discrete_cols(data)
    try:
        test = cls(data=data, **kwargs)
    except TypeError as e:
        # CPU-only tests (gsquared, ...) take no device argument
        if "device" not in kwargs or "unexpected keyword argument 'device'" not in str(
            e
        ):
            raise
        kwargs.pop("device")
        test = cls(data=data, **kwargs)
    try:
        test.ci_test_name = spec.name
        test.ci_test_requested = spec.requested
    except AttributeError:  # a class with __slots__ or read-only attributes
        pass
    return test


def list_ci_tests(aliases=False):
    """Sorted registry names; with ``aliases=True`` the former names too."""
    names = set(_REGISTRY) | set(_LAZY_REGISTRY)
    if aliases:
        names |= set(_ALIASES)
    return sorted(names)


_CLASS_TO_MODULE = {
    cls_name: mod_path for mod_path, cls_name in _LAZY_REGISTRY.values()
}
# Exported classes that are wrappers rather than registered tests.
_CLASS_TO_MODULE["StratifiedCIT"] = "causalts.ci_tests.stratified_cit"
_CLASS_TO_MODULE["MIPooledCIT"] = "causalts.ci_tests.mi_pooled"
# device="auto" helpers (see causalts.ci_tests._device)
_CLASS_TO_MODULE["probe_device"] = "causalts.ci_tests._device"
_CLASS_TO_MODULE["device_record"] = "causalts.ci_tests._device"
# CUDA float32 eigh padding switch (see causalts.ci_tests._backend)
_CLASS_TO_MODULE["set_eigh_padding"] = "causalts.ci_tests._backend"
_CLASS_TO_MODULE["eigh_padding_enabled"] = "causalts.ci_tests._backend"

# The former module paths (causalts.ci_tests.kci_gpu, ...) still import.
from ._renamed import install_former_modules  # noqa: E402

install_former_modules()


def __getattr__(name):
    """Lazy import CI test classes by name.

    Allows ``from causalts.ci_tests import SplitKCI`` without eagerly
    loading torch or other heavy dependencies. The former class names
    (``ParCorrGPU``, ``KCIGPU``, ...) give the same classes, with a
    ``FutureWarning`` (not cached, so every use warns).
    """
    from ._renamed import OLD_CLASS_NAMES, REMOVED, missing, warn_former

    if name == "independence_tests_base":
        # `from causalts.ci_tests import independence_tests_base` asks here
        # first; an ImportError from the import hook would be swallowed.
        raise ImportError(
            f"{__name__}.{name} was removed (CondIndTest was a copy of tigramite "
            f"code); {REMOVED['CondIndTest']}.",
            name=f"{__name__}.{name}",
        )
    current = OLD_CLASS_NAMES.get(name, name)
    if current in _CLASS_TO_MODULE:
        mod = importlib.import_module(_CLASS_TO_MODULE[current])
        cls = getattr(mod, current)
        if current != name:
            # `from causalts.ci_tests import X` asks twice: the import system's
            # hasattr probe (_handle_fromlist), then the real lookup. Warn once.
            if sys._getframe(1).f_code.co_name != "_handle_fromlist":
                warn_former(f"{__name__}.{name}", f"{__name__}.{current}")
            return cls
        globals()[name] = cls
        return cls
    raise missing(__name__, name, REMOVED)
