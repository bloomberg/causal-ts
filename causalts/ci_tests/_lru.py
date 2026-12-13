# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Byte-bounded LRU cache and content keys shared by the CI tests' internal caches."""

import hashlib
from collections import OrderedDict

import numpy as np


def _content_key(A):
    """Hashable key for an array's shape, dtype and bytes."""
    A = np.ascontiguousarray(A)
    return A.shape, A.dtype.str, hashlib.sha1(A.tobytes()).hexdigest()


def _budget_mb(value, name, positive):
    """A cache budget in MB as a Python float, checked after the conversion (a
    finite ``np.longdouble`` can still overflow to ``inf``). ``positive``: must be
    > 0, else >= 0."""
    ok = not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    )
    mb = float(value) if ok else float("nan")
    if not (np.isfinite(mb) and (mb > 0 if positive else mb >= 0)):
        kind = "a positive number" if positive else "a number >= 0"
        raise ValueError(f"{name} must be {kind}, got {value!r}")
    return mb


class _LRU:
    """Least-recently-used cache bounded by entry count and total bytes.

    By default the bound is soft: the latest entry is always kept, even when it
    alone exceeds the byte bound (a discovery run reuses one large item, e.g. the
    multipliers of its single sample size). ``hard=True`` makes it a hard bound:
    an entry larger than ``max_bytes`` is not stored (nor evicts anything)."""

    def __init__(self, max_items, max_bytes, hard=False):
        self.max_items, self.max_bytes = max_items, max_bytes
        self.hard = hard
        self._d = OrderedDict()
        self._bytes = 0

    def get(self, key):
        """``(True, value)`` on a hit (refreshing its recency), else ``(False, None)``."""
        if key not in self._d:
            return False, None
        self._d.move_to_end(key)
        return True, self._d[key][0]

    def put(self, key, value, nbytes):
        if key in self._d or (self.hard and nbytes > self.max_bytes):
            return
        while self._d and (
            len(self._d) >= self.max_items or self._bytes + nbytes > self.max_bytes
        ):
            self._bytes -= self._d.popitem(last=False)[1][1]
        self._d[key] = (value, nbytes)
        self._bytes += nbytes

    def resize(self, max_bytes):
        """Set the byte bound and evict least-recently-used entries at once until
        the held bytes are within it (the one-entry exception of ``put`` does
        not apply)."""
        self.max_bytes = max_bytes
        while self._d and self._bytes > max_bytes:
            self._bytes -= self._d.popitem(last=False)[1][1]
