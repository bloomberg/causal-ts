# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

import csv
import difflib
import hashlib
import inspect
import math
import numbers
import operator
import os
import sys
import time
import warnings
from collections.abc import Iterable
from hashlib import sha1

import numpy as np
import pandas as pd

from ._device import cache_device_tag, resolve_pending_device

#: Default ``min_samples`` of every CI test (fewer complete rows: untestable).
DEFAULT_MIN_SAMPLES = 30


def stable_seed(*parts):
    """Deterministic 32-bit seed from arbitrary values.

    ``hash()`` must not be used for this. Python randomises string hashing per
    process (PYTHONHASHSEED), so a seed derived from it changes between runs:
    a bootstrap or permutation test reseeded that way silently returns a
    different p-value in every process, and any harness pairing methods on a
    shared draw stops being paired. blake2b is stable across processes,
    platforms and versions.
    """
    h = hashlib.blake2b(repr(parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") % (2**32)


def _cache_float(v):
    return float(v) if v != "" else np.nan


def _read_cache_csv(path):
    """Read a CI cache CSV with its p-values and statistics exactly as written:
    pandas < 3's default float parser can be one ulp off, so a cache hit would
    differ from the computed value."""
    return pd.read_csv(path, converters={"pval": _cache_float, "stats": _cache_float})


def _hash_array(data):
    """MD5 of an array's shape, dtype and contents, used as the cache key.

    ``str(data)`` is not usable for this: NumPy elides the middle of large
    arrays with ``...``, so datasets that differ only there would share a key
    and read each other's cached p-values.
    """
    arr = np.ascontiguousarray(data)
    h = hashlib.md5()
    h.update(repr((arr.shape, arr.dtype.str)).encode("utf-8"))
    h.update(arr)  # the C-contiguous buffer itself, no further copy
    return h.hexdigest()


def _test_columns(X, Y, condition_set):
    """Column indices a CI test (X, Y, condition_set) reads, as Python ints.

    Plain ints matter: a list mixing ``np.uint64`` with ``int`` would become a
    float64 index array, which numpy refuses for indexing.
    """
    cols = [X] if isinstance(X, (int, np.integer)) else list(X)
    cols += [Y] if isinstance(Y, (int, np.integer)) else list(Y)
    if isinstance(condition_set, (int, np.integer)):
        cols.append(condition_set)
    elif condition_set is not None and len(condition_set) > 0:
        cols += list(condition_set)
    return [operator.index(c) for c in cols]


def _scalar_value(value):
    """``value`` as a Python number when it is a 0-d array or tensor, else as is.

    The kernels take 0-d NumPy arrays and torch scalars (e.g. a width loaded
    from an ``.npz``) as they would the number, so validation does too.
    """
    if getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        return value.item()
    return value


def _validate_bandwidth(value, default_name):
    """Validate a bandwidth option accepting ``default_name`` or a finite positive number."""
    if isinstance(value, str) and value == default_name:
        return
    value = _scalar_value(value)
    if (
        isinstance(value, numbers.Real)
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(value)
        and value > 0
    ):
        return
    raise ValueError(
        f"bandwidth must be {default_name!r} or a finite positive number, got {value!r}"
    )


class CIUntestableError(Exception):
    """A CI query that cannot be tested: no p-value exists for it.

    Raised instead of returning a p-value when the query is untestable: too
    few rows (``reason="insufficient_samples"``, see :func:`sample_adequate`)
    or a numerical failure such as singular algebra
    (``reason="numerical_failure"``). Untestable is not independence: a
    discovery engine that catches it abstains on that query (PC / PCMCI /
    CDNOTS keep the adjacency and record the query; Cedar skips the decision)
    instead of reading a p-value into it.

    A test raises it only in strict mode (``strict_untestable = True``, set by
    the engines when the data have missing values or ``impute="mi"``, and on
    every copy of :class:`~causalts.ci_tests.mi_pooled.MIPooledCIT`).
    Otherwise it keeps its legacy answer ``(1.0, 0.0)``, so complete-data
    results are unchanged.
    """

    REASONS = ("insufficient_samples", "numerical_failure")

    def __init__(self, reason, detail="", n_rows=None):
        if reason not in self.REASONS:
            raise ValueError(f"reason must be one of {self.REASONS}, got {reason!r}")
        self.reason = reason
        self.detail = detail
        self.n_rows = n_rows
        msg = reason if not detail else f"{reason}: {detail}"
        super().__init__(msg)

    def __reduce__(self):
        # rebuild from the structured fields (``args`` holds the message), so
        # pickle and deepcopy work
        return (type(self), (self.reason, self.detail, self.n_rows))


def _had_torch_only(cls):
    """``cls`` is, or subclasses, a causal-ts CI test that had only a torch
    implementation before the array backends (one of the former ``*GPU``
    classes)."""
    from ._renamed import OLD_CLASS_NAMES

    names = set(OLD_CLASS_NAMES.values())
    return any(
        k.__name__ in names and k.__module__.startswith(__package__ + ".")
        for k in cls.__mro__
    )


def fresh_untestable(err):
    """A new :class:`CIUntestableError` with the fields of a cached one.

    Raising a cached instance attaches the current traceback to it, which keeps
    that call's frames (and their data) alive for as long as the cache does.
    Other exceptions are returned unchanged.
    """
    if isinstance(err, CIUntestableError):
        return CIUntestableError(err.reason, err.detail, err.n_rows)
    return err


def sample_adequate(n_rows, min_samples=30, n_cond=0):
    """The shared sample-adequacy rule for a CI query.

    A query is testable when it has at least ``min_samples`` complete rows and
    at least ``n_cond + 4`` of them (so a partial correlation on ``n_cond``
    conditioning variables keeps ``n - n_cond - 3 >= 1`` degrees of freedom).
    Used by the CI tests in strict mode, the tigramite complete-case adapter
    and :class:`~causalts.ci_tests.mi_pooled.MIPooledCIT`.
    """
    return int(n_rows) >= max(int(min_samples), int(n_cond) + 4)


def reject_inf(data, X, Y, condition_set, name):
    """Raise ``ValueError`` if a tested column holds +/-inf.

    Missing values (NaN) are left to each test's pairwise-complete handling.
    An infinite value is not missing: without this check moment- and
    kernel-based tests returned p = 1 or NaN for it, which a discovery
    algorithm reads as independence.
    """
    if data is None:
        return  # _get_array_hash raises the 'Data not set' ValueError
    if np.isinf(data[:, _test_columns(X, Y, condition_set)]).any():
        raise ValueError(f"{name}: the tested columns contain infinite values")


def is_constant(x):
    """True when a tested variable takes a single value on the rows used.

    ``x`` is one column or a (samples, dim) block; a multivariate variable is
    constant only when every component is. The range is compared with zero,
    so a constant such as 0.1 is caught (its centred values or variance can
    leave round-off) and any represented variation counts. A constant is
    independent of everything: tests return p = 1 for it instead of feeding
    it to kernel or neighbour computations that crash or give noise.
    """
    x = np.asarray(x)
    x = x.reshape(len(x), -1)
    return x.size > 0 and bool((x.max(axis=0) == x.min(axis=0)).all())


class CIT_Base(object):
    """Unified CIT_Base (consolidated from former cit_test and cit_base).

    Backward compatibility:

    - data is now optional; call ``set_data(data)`` later if needed.
    - seed and random_state added (from legacy cit_base).
    - ``cit_base.py`` now re-exports this class and issues DeprecationWarning.

    ``order_independent`` (keyword, default False): the p-value cache, which is
    always on, treats ``(X, Y, Z)`` and ``(Y, X, Z)`` as one test, so by default
    the orientation queried first decides the value for both, and a test that
    draws from the instance generator depends on the tests run before it. With
    ``order_independent=True``, ``KCI``, ``LinSig``, ``GCMI`` and
    ``CMIknn`` / ``CMIknnMixed`` compute every query in one canonical
    order, and ``CMIknn`` draws each test's randomness from ``seed`` and the
    test itself, so a p-value depends on neither the call order nor the
    orientation. Other tests ignore it. Off by default so p-values match
    earlier releases.

    Attributes
    ----------
    data : np.ndarray
        Array of shape (n_samples, n_features) or None until set.
    method : str
        Name of the CI test method.
    cache_dir : str or None
        Directory for on-disk p-value cache.
    data_hash : str
        Hash identifying the current dataset.
    pvalue_cache : dict
        In-memory cache of computed p-values.
    pvalue_local : dict
        Session-local cache of computed p-values.
    random_state : np.random.Generator
        NumPy random number generator instance.
    """

    # Whether the test raises ValueError for an infinite value in a tested
    # column. Rank- and CDF-based tests accept one and leave this False;
    # StratifiedCIT follows its inner test.
    rejects_inf = False

    #: Options a subclass passes on in ``**kwargs`` and reads back itself after
    #: ``CIT_Base.__init__`` (e.g. KCI's bandwidths), so they are not unknown.
    _kwargs_read_by_subclass = frozenset()

    #: Options the factory and CLI pass to every test; tests that run only on
    #: the CPU take ``device`` as an intended no-op.
    _shared_noop_kwargs = frozenset({"device"})

    #: Strict mode: an untestable query raises :class:`CIUntestableError`
    #: instead of returning the legacy ``(1.0, 0.0)``. Set with
    #: :meth:`set_strict_untestable`.
    strict_untestable = False

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_be" not in state and _had_torch_only(type(self)):
            # Pickled before the NumPy backend existed (0.28 and earlier),
            # when these tests always ran on torch.
            from ._backend import get_backend

            self._be = get_backend("torch")
            self.backend_name = self._be.name
            self._backend_auto = False

    def set_strict_untestable(self, strict=True):
        """Switch strict mode (see :class:`CIUntestableError`) on or off.

        Clears the in-memory p-value cache, which may hold legacy ``(1.0,
        0.0)`` answers from the other mode. (An on-disk cache written in
        legacy mode can still return one.)
        """
        strict = bool(strict)
        if strict != self.strict_untestable:
            self.pvalue_cache = {}
            self.pvalue_local = {}
        self.strict_untestable = strict
        # any inner test with a strict mode, not only CIT_Base (a registered
        # non-CIT_Base test inside StratifiedCIT may have its own setter)
        inner = getattr(self, "inner_cit", None)
        setter = getattr(inner, "set_strict_untestable", None)
        if setter is not None:
            setter(strict)
        elif inner is not None and hasattr(inner, "strict_untestable"):
            inner.strict_untestable = strict

    def _check_clean_rows(self, condition_set):
        """Strict mode: hold NaN-free data (a short series, or a stratum passed
        in by :class:`StratifiedCIT`) to the same row rule as the NaN path,
        which checks the complete rows of each query."""
        if self.strict_untestable and not getattr(self, "_has_nan", True):
            data = getattr(self, "data", None)
            if getattr(data, "ndim", 0) == 2:
                self._check_rows(int(data.shape[0]), condition_set)

    def _raise_untestable(self, reason, detail="", n_rows=None):
        """In strict mode raise :class:`CIUntestableError`; otherwise no-op.

        Called just before a test's legacy ``(1.0, 0.0)`` answer, so legacy
        mode is unchanged.
        """
        if self.strict_untestable:
            raise CIUntestableError(
                reason, f"{type(self).__name__}: {detail}".rstrip(": "), n_rows
            )

    def _check_rows(self, n_rows, condition_set=None):
        """Strict mode: raise :class:`CIUntestableError` unless ``n_rows``
        passes :func:`sample_adequate`. Legacy mode: no-op (each test keeps
        its own ``min_samples`` check)."""
        if not self.strict_untestable:
            return
        if condition_set is None:
            k = 0
        elif isinstance(condition_set, (int, np.integer)):
            k = 1
        else:
            k = len(condition_set)
        if not sample_adequate(n_rows, self._min_samples, k):
            raise CIUntestableError(
                "insufficient_samples",
                f"{type(self).__name__}: {int(n_rows)} complete rows for a query "
                f"with {k} conditioning variable(s) (need "
                f"{max(int(self._min_samples), k + 4)})",
                int(n_rows),
            )

    @classmethod
    def _known_kwargs(cls):
        """Names this test accepts: its constructors' parameters and kwargs reads."""
        names = set(cls._kwargs_read_by_subclass) | {"min_samples", "order_independent"}
        for klass in cls.__mro__:
            init = klass.__dict__.get("__init__")
            if init is None:
                continue
            try:
                params = inspect.signature(init).parameters.values()
            except (TypeError, ValueError):
                continue
            names.update(
                p.name
                for p in params
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                and p.name not in ("self", "data")
            )
        return names

    def _warn_unknown_kwargs(self, kwargs):
        """Warn about keyword arguments no constructor in the hierarchy used.

        A warning rather than a TypeError keeps existing calls working; the
        message names each key and, where one is close, a valid spelling.
        """
        ignored = self._kwargs_read_by_subclass | self._shared_noop_kwargs
        unknown = [k for k in kwargs if k not in ignored]
        if not unknown:
            return
        known = sorted(self._known_kwargs())
        parts = []
        for key in unknown:
            close = difflib.get_close_matches(key, known, n=1)
            parts.append(
                f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key)
            )
        warnings.warn(
            f"{type(self).__name__} ignores unknown keyword argument(s) "
            f"{', '.join(parts)}; they have no effect.",
            UserWarning,
            stacklevel=self._caller_stacklevel(),
        )

    @staticmethod
    def _caller_stacklevel():
        """Stack level of the first frame outside the CI-test modules.

        Subclass constructors chain to CIT_Base.__init__ at varying depth,
        so the level is found by walking out of causalts.ci_tests.
        """
        level, frame = 2, sys._getframe(2)  # skip this helper and its caller
        while frame is not None and frame.f_globals.get("__name__", "").startswith(
            "causalts.ci_tests"
        ):
            level, frame = level + 1, frame.f_back
        return level

    def __init__(
        self,
        data=None,
        method="kcigpu",
        cache_dir=None,
        data_hash=None,
        seed=42,
        **kwargs,
    ):
        # allow delayed data assignment
        if data is not None:
            if not isinstance(data, np.ndarray):
                hint = (
                    " Pass df.to_numpy() (the test addresses columns by position)."
                    if hasattr(data, "to_numpy")
                    else ""
                )
                raise TypeError(
                    f"Input data must be a numpy array, got "
                    f"{type(data).__name__}.{hint}"
                )
        self.data = data
        self.method = method
        self.random_state = np.random.default_rng(seed)
        self._base_seed = seed
        # hash: if data absent create placeholder
        if data_hash is None:
            data_hash = _hash_array(data) if data is not None else f"nodata-{method}"
        self.data_hash = data_hash
        if data is not None:
            self.sample_size, self.num_features = data.shape
        else:
            self.sample_size, self.num_features = (0, 0)

        self._has_nan = bool(np.isnan(data).any()) if data is not None else False
        self._min_samples = kwargs.pop("min_samples", DEFAULT_MIN_SAMPLES)
        # Opt-in: one answer per test whatever the call order or orientation
        # (see _canonical_query / _test_seed). Off by default so p-values stay
        # those of earlier releases.
        self._order_independent = bool(kwargs.pop("order_independent", False))
        self._warn_unknown_kwargs(kwargs)

        self.cache_dir = cache_dir
        self.pvalue_cache = {}
        self.pvalue_local = {}
        self.n_actual_tests = 0
        self.n_tests = 0
        self._cache_buffer = []
        self._last_flush_time = time.time()
        self._flush_interval = 20  # seconds between disk writes

        if cache_dir is not None:
            self.cache_file = os.path.join(cache_dir, f"{self.data_hash}.csv")
            if os.path.exists(self.cache_file):
                self.pvalue_cache = (
                    _read_cache_csv(self.cache_file)
                    .drop_duplicates()
                    .set_index(["key", "param_hash"])
                    .apply(lambda row: row.values.tolist(), axis=1)
                    .filter(like=method, axis=0)
                    .to_dict()
                )
            else:
                os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
                if not os.path.exists(self.cache_file):
                    pd.DataFrame(
                        [], columns=["key", "param_hash", "pval", "stats"]
                    ).to_csv(self.cache_file, index=False)
        else:
            self.cache_file = None

    @property
    def _oi_tag(self):
        """``param_hash`` suffix for ``order_independent=True`` (empty when off)."""
        return "-oi" if getattr(self, "_order_independent", False) else ""

    def _canonical_query(self, X, Y, Z):
        """(X, Y, Z) in the order :meth:`_get_array_hash` treats as one test.

        Only with ``order_independent=True``; otherwise the query is returned
        unchanged. The cache key ignores an X/Y swap and the order within X, Y
        and Z, so for a test whose computation is not symmetric (a permuted X, a
        kernel on (X, Z) but not (Y, Z), jitter assigned by column position)
        whichever orientation runs first decides the cached answer for both.
        That is the default, kept so p-values match earlier releases; the
        opt-in runs every query in one canonical order instead.
        """
        if not getattr(self, "_order_independent", False):
            return X, Y, Z
        x = sorted(X) if isinstance(X, Iterable) else int(X)
        y = sorted(Y) if isinstance(Y, Iterable) else int(Y)
        z = sorted(Z) if Z is not None else []
        x_hash = sha1(np.ascontiguousarray(self.data[:, x])).hexdigest()
        y_hash = sha1(np.ascontiguousarray(self.data[:, y])).hexdigest()
        if y_hash < x_hash:
            x, y = y, x
        return x, y, z

    @property
    def _param_hash_untagged(self):
        """``param_hash`` without the device tag, for subclasses that build on it."""
        d = self.__dict__
        return d.get("_param_hash_base", d.get("param_hash"))  # pickles before 0.29

    @property
    def param_hash(self):
        """The cache's parameter key, with ``_cuda`` (or ``_mps``) appended
        off the CPU.

        CUDA runs some tests in float32 (e.g. CMIknn's statistic), so its
        p-values can differ slightly from CPU's; the suffix keeps the two apart
        in the in-memory and disk caches. It is read at call time, because a
        test built with ``device=None`` or ``"auto"`` chooses its device on the
        first query. The query hash, which also seeds per-test draws, carries
        no device tag, so a seed gives the same draws on either device.
        """
        d = self.__dict__
        base = self._param_hash_untagged
        if base is None:
            return None
        # Hot path (read on every query): reuse the tag while the device object
        # is the same; _move and resolve replace it when the device changes.
        dev = d.get("device")
        if dev is not None and d.get("_tag_device") is dev:
            return base + d["_tag"]
        tag = cache_device_tag(self)
        if dev is not None:
            d["_tag_device"], d["_tag"] = dev, tag
        return base + tag

    @param_hash.setter
    def param_hash(self, value):
        d = self.__dict__
        old = self._param_hash_untagged
        if isinstance(value, str) and isinstance(old, str):
            # ``param_hash += s`` reads the tagged value: store ``old + s``, so
            # the tag is added once, on read.
            tag = cache_device_tag(self)
            if tag and value.startswith(old + tag):
                value = old + value[len(old) + len(tag) :]
        d["_param_hash_base"] = value

    #: True when :meth:`statistic` skips the significance step (the test's
    #: ``__call__`` checks ``_statistic_only`` before its null).
    _supports_statistic_only = False

    def statistic(self, X, Y, condition_set=None):
        """The test statistic of one query, as ``self(X, Y, Z)[1]``.

        A test with ``_supports_statistic_only`` (``CMIknn``,
        ``CMIknnMixed``) computes the statistic alone: no permutation null,
        no p-value cache entry, its generator and test counters left as they
        were. Every other test runs in full; for an analytic test (ParCorr and
        most others) that costs little, for DFCIT, KCI and the other
        permutation tests it includes the null.
        """
        if not self._supports_statistic_only:
            return self(X, Y, condition_set)[1]
        d = self.__dict__
        import copy

        rs = d.get("random_state")
        saved = (copy.deepcopy(rs), self.n_tests, self.n_actual_tests)
        d["_statistic_only"] = True
        try:
            return self(X, Y, condition_set)[1]
        finally:
            d["_statistic_only"] = False
            if saved[0] is not None:
                d["random_state"] = saved[0]
            self.n_tests, self.n_actual_tests = saved[1], saved[2]

    def _test_seed(self, cache_key):
        """A 32-bit seed for one test, from ``seed`` and the test's cache key.

        Randomised tests (permutations, bootstrap draws, tie-breaking jitter)
        draw from a generator seeded with this, so a test's p-value depends on
        ``seed`` and the test alone: not on the call order, and the same in a
        fresh instance. ``seed=None`` keeps the draws unseeded.
        """
        base = getattr(self, "_base_seed", None)
        if base is None:
            return None
        if isinstance(base, (int, np.integer)):
            base = int(base)  # repr(np.int64(3)) is 'np.int64(3)' on NumPy 2
        return stable_seed(base, cache_key)

    def refresh_cache(self):
        """
        Refreshes the p-value cache by loading data from the specified cache file.
        """
        if self.cache_file is not None:
            self.pvalue_cache = (
                _read_cache_csv(self.cache_file)
                .set_index(["key", "param_hash"])
                .apply(lambda row: row.values.tolist(), axis=1)
                .to_dict()
            )

    def check_cache_method_consistent(self, method_name, parameters_hash):
        """
        Ensures consistency between the cached method name and parameters hash
        with the provided values. Updates the cache if it is newly created.

        Args:
            method_name (str): The name of the CI test method.
            parameters_hash (str): The hash of the method's parameters.

        Raises:
            AssertionError: If the cached method name or parameters hash
                            does not match the provided values.
        """
        self.method = method_name
        if method_name not in self.pvalue_cache:
            self.pvalue_cache["method_name"] = method_name  # a newly created cache
            self.pvalue_cache["parameters_hash"] = parameters_hash
        else:
            assert (
                self.pvalue_cache["method_name"] == method_name
            ), "CI test method name mismatch."  # a loaded cache
            assert (
                self.pvalue_cache["parameters_hash"] == parameters_hash
            ), "CI test method parameters mismatch."

    def assert_input_data_is_valid(self, allow_nan=False, allow_inf=False):
        """
        Validates the input data by checking for NaN and Inf values.

        Parameters:
            allow_nan (bool): If True, allows NaN values in the data. Default is False.
            allow_inf (bool): If True, allows Inf values in the data. Default is False.

        Raises:
            AssertionError: If NaN or Inf values are found and not allowed.
        """
        assert (
            allow_nan or not np.isnan(self.data).any()
        ), "Input data contains NaN. Please check."
        assert allow_inf or not np.isinf(self.data).any(), (
            f"Input data contains Inf in column(s) "
            f"{np.flatnonzero(np.isinf(self.data).any(axis=0)).tolist()}. "
            f"{type(self).__name__} checks every column when it is built, "
            f"including columns no test will read; drop or fix those columns "
            f"(most other CI tests reject Inf only in the tested columns)."
        )

    def save_incremental_cache(self, key, param_hash, pval, stat):
        """
        Buffers cache data and flushes to disk periodically.

        Rows are accumulated in memory and written to the CSV file every
        ``_flush_interval`` seconds (default 20s) to avoid the overhead of
        opening/closing the file after every single CI test.

        Args:
            key (str): The unique identifier for the cache entry.
            param_hash (str): The hash of the parameters associated with the entry.
            pval (float): The p-value to be cached.
            stat (float): The statistical value to be cached.
        """
        if self.cache_file is not None:
            self._cache_buffer.append([key, param_hash, pval, stat])
            if time.time() - self._last_flush_time >= self._flush_interval:
                self.flush_cache()

    def flush_cache(self):
        """Flush any buffered cache rows to disk."""
        if self.cache_file is not None and self._cache_buffer:
            with open(self.cache_file, "a", newline="") as fout:
                csv_writer = csv.writer(fout)
                csv_writer.writerows(self._cache_buffer)
            self._cache_buffer.clear()
            self._last_flush_time = time.time()

    def __del__(self):
        """Flush remaining buffered cache entries on garbage collection."""
        try:
            self.flush_cache()
        except Exception:
            pass

    def set_data(self, data, data_hash=None):
        """Assign data after construction (for backward compatibility).

        Invalidates the in-memory cache and updates the data hash so that
        stale results from previous data are never returned.
        """
        if not isinstance(data, np.ndarray):
            raise TypeError("data must be a numpy array.")
        # Buffered rows belong to the old data's cache file; write them there first.
        self.flush_cache()
        self.data = data
        self.sample_size, self.num_features = data.shape
        self._has_nan = bool(np.isnan(data).any())
        if data_hash is not None:
            self.data_hash = data_hash
        else:
            self.data_hash = _hash_array(data)
        # Invalidate in-memory cache — it was keyed on the old data
        self.pvalue_cache = {}
        self.pvalue_local = {}
        # Re-point cache file to the new data hash
        if self.cache_dir is not None:
            self.cache_file = os.path.join(self.cache_dir, f"{self.data_hash}.csv")
            if os.path.exists(self.cache_file):
                self.pvalue_cache = (
                    _read_cache_csv(self.cache_file)
                    .drop_duplicates()
                    .set_index(["key", "param_hash"])
                    .apply(lambda row: row.values.tolist(), axis=1)
                    .filter(like=self.method, axis=0)
                    .to_dict()
                )
            else:
                os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
                pd.DataFrame([], columns=["key", "param_hash", "pval", "stats"]).to_csv(
                    self.cache_file, index=False
                )

    def _pairwise_complete(self, X, Y, condition_set):
        """Return boolean row mask where all relevant columns are non-NaN."""
        cols = _test_columns(X, Y, condition_set)
        return ~np.isnan(self.data[:, cols]).any(axis=1)

    def _reject_inf(self, X, Y, condition_set):
        """Raise ``ValueError`` if a tested column holds +/-inf (see reject_inf)."""
        reject_inf(self.data, X, Y, condition_set, type(self).__name__)

    def _get_array_hash(self, X, Y, Z):
        """Helper function to get hash of array.

        For a CI test X _|_ Y | Z the order of variables within X or Y or Z
        does not matter and also the order X and Y can be swapped.
        Hence, to compare hashes of the whole array, we order accordingly
        to create a unique, order-independent hash."""

        if self.data is None:
            raise ValueError("Data not set. Call set_data() before hashing.")
        if Z is None:
            Z = []

        x_ordered = sorted(X) if isinstance(X, Iterable) else int(X)
        y_ordered = sorted(Y) if isinstance(Y, Iterable) else int(Y)
        z_ordered = sorted(Z) if isinstance(Z, Iterable) else int(Z)

        x_hash = sha1(np.ascontiguousarray(self.data[:, x_ordered])).hexdigest()
        y_hash = sha1(np.ascontiguousarray(self.data[:, y_ordered])).hexdigest()
        z_hash = sha1(np.ascontiguousarray(self.data[:, z_ordered])).hexdigest()

        sorted_xy = sorted([x_hash, y_hash])
        combined_hash = "_".join((sorted_xy[0], sorted_xy[1], z_hash))
        # A device still to be chosen (device=None or "auto") is chosen before
        # the key is used: ``param_hash`` names the device (see below), so a
        # value is never stored under the other device's key.
        resolve_pending_device(self, X, Y, Z)
        return combined_hash
