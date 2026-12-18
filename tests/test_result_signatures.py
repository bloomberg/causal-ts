# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Result classes show their real constructor signatures."""

import inspect

from causalts.cdnots.result import CdnotsResult
from causalts.cedar.result import CedarResult
from causalts.result import CausalResult


def test_result_classes_show_their_constructor_signature():
    for cls, first in ((CedarResult, "graph"), (CdnotsResult, "graph")):
        params = list(inspect.signature(cls).parameters)
        assert params[0] == first
        assert "args" not in params and "kw" not in params


def test_patched_init_still_adds_scm_cache():
    class _Bare(CausalResult):
        def __init__(self, x, *, y=1):
            """Docstring of the bare result."""
            self.x = x

    assert str(inspect.signature(_Bare)) == "(x, *, y=1)"
    assert _Bare.__init__.__doc__ == "Docstring of the bare result."
    obj = _Bare(3)
    assert obj.x == 3 and obj._scm_cache == {}
