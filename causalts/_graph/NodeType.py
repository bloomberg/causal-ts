"""
Copied from causal-learn 0.1.4.9 (``causallearn/graph/NodeType.py``) so CDNOTS does
not need causal-learn installed; trimmed to what causalts uses.
Original License: MIT License (see NOTICE).
"""

# SPDX-License-Identifier: MIT

#!/usr/bin/env python3

from enum import Enum


class NodeType(Enum):
    MEASURED = 1
    LATENT = 2
    ERROR = 3
    SESSION = 4
    RANDOMIZE = 5
    LOCK = 6
    NO_TYPE = 7

    def __str__(self):
        return self.name

    # causal-learn's own NodeType is a distinct class: equal by member (see
    # Endpoint.__eq__).
    def __eq__(self, other):
        if isinstance(other, NodeType):
            return self is other
        cls = type(other)
        return (
            cls.__name__ == "NodeType"
            and cls.__module__ == "causallearn.graph.NodeType"
            and self.name == other.name
        )

    __hash__ = Enum.__hash__
