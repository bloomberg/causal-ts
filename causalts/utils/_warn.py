# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Re-emitting warnings recorded with ``catch_warnings(record=True)``."""

import os
import sys
import warnings


def _module_of(filename):
    """The loaded module defined in ``filename``, or None (frozen, REPL, aliases...)."""
    if not filename or filename.startswith("<"):
        return None
    path = os.path.abspath(filename)
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and os.path.abspath(f) == path:
            return mod
    return None


def reemit(caught, skip=(), deduplicate=False, key=None, swallow_errors=False):
    """Re-emit recorded warnings through the normal filters.

    ``catch_warnings(record=True)`` captures every warning, not only the ones a caller
    inspects; categories in ``skip`` are the ones the caller handles itself. When the
    emitting module can be found, the warning keeps its module name (so
    ``filterwarnings(..., module=...)`` applies) and uses that module's
    ``__warningregistry__``, as a direct warning would; ``catch_warnings`` resets those
    registries, so "once per location" holds within a batch, not across fits.
    ``deduplicate=True`` replays identical (message, category, file, line) records once,
    for loops that record the same warning many times. ``key`` (a callable on a
    recorded warning) replaces that identity and implies deduplication; the first
    record per key is replayed. ``swallow_errors=True`` drops a warning that a
    caller's ``"error"`` filter turns into an exception, one warning at a time, so
    replaying while another exception propagates cannot replace it; every other
    filter still applies.
    """
    seen = set()
    for w in caught:
        if issubclass(w.category, tuple(skip)):
            continue
        filename = w.filename or "<unknown>"
        if key is not None or deduplicate:
            k = (
                key(w)
                if key is not None
                else (str(w.message), w.category, filename, w.lineno)
            )
            if k in seen:
                continue
            seen.add(k)
        mod = _module_of(filename)
        kw = {"source": getattr(w, "source", None)}
        if mod is not None:
            kw["module"] = mod.__name__
            kw["registry"] = mod.__dict__.setdefault("__warningregistry__", {})
        # ``module`` is omitted, not None, when unknown: an explicit None makes
        # warn_explicit drop the warning (seen on 3.14 for notebook cells).
        try:
            warnings.warn_explicit(w.message, w.category, filename, w.lineno, **kw)
        except Warning:
            if not swallow_errors:
                raise
