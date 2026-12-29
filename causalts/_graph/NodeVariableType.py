"""
Copied from causal-learn 0.1.4.9 (``causallearn/graph/NodeVariableType.py``) so CDNOTS does
not need causal-learn installed; trimmed to what causalts uses.
Original License: MIT License (see NOTICE).
"""

# SPDX-License-Identifier: MIT

#!/usr/bin/env python3

from enum import Enum


class NodeVariableType(Enum):
    DOMAIN = 1
    INTERVENTION_STATUS = 2
    INTERVENTION_VALUE = 3
