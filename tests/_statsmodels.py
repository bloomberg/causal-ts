# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""``sm``: statsmodels.api for tests that use it as a reference, imported on
first use so only those tests skip when the optional statsmodels is missing
(the rest of the module still runs on a core install)."""

import pytest


class _LazyModule:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        # pytest's collection probes module globals for dunder attributes
        # (``__bases__``, ``__code__``, ...); answering those must not import,
        # or the skip would hit the whole module at collection time.
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return getattr(pytest.importorskip(self._name), attr)


sm = _LazyModule("statsmodels.api")
