"""
Copied from causal-learn 0.1.4.9 (``causallearn/graph/Endpoint.py``) so CDNOTS does
not need causal-learn installed; trimmed to what causalts uses.
Original License: MIT License (see NOTICE).
"""

# SPDX-License-Identifier: MIT

#!/usr/bin/env python3
from enum import Enum


# A typesafe enumeration of the types of endpoints that are permitted in
# Tetrad-style graphs: tail (--) null (-), arrow (->), circle (-o) and star (-*).
# 'TAIL_AND_ARROW' and 'ARROW_AND_ARROW' means there are two types of edges (<-> and -->)
# between two nodes
class Endpoint(Enum):
    TAIL = -1
    NULL = 0
    ARROW = 1
    CIRCLE = 2
    STAR = 3
    TAIL_AND_ARROW = 4
    ARROW_AND_ARROW = 5

    # Prints out the name of the type
    def __str__(self):
        return self.name

    def __eq__(self, other):
        if isinstance(other, Endpoint):
            return self.value == other.value
        # causal-learn's own Endpoint is a distinct class: equal by member, so
        # causal-learn code that compares a graph's endpoint with its enum on
        # the right (`edge.get_endpoint1() == Endpoint.ARROW`, as pdag2dag and
        # dag2cpdag do) works on graphs from this copy. One-sided: causal-learn's
        # __eq__ returns False for our members, so the reverse order, `is`,
        # isinstance and mixed sets do not interoperate (its enum is unhashable
        # anyway). Convert with GeneralGraph.to_causallearn() for those.
        return _is_causallearn(other, "Endpoint") and self.name == other.name

    __hash__ = Enum.__hash__


def _is_causallearn(obj, name):
    cls = type(obj)
    return cls.__name__ == name and cls.__module__ == f"causallearn.graph.{name}"
