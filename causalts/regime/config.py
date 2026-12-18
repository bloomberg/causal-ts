# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Configuration dataclasses for regime-conditional discovery."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

_AGGREGATIONS = ("or", "majority", "weighted", "intersection")


@dataclass
class RegimeParams:
    """Parameters for causal discovery within a single regime."""

    max_lag: int = 5
    alpha: float = 0.01
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RegimeConfig:
    """Full configuration for regime-conditional discovery.

    ``segment_threshold`` is the share of a regime's segments that must find
    an edge for the regime graph to keep it. ``threshold_rounding`` sets how
    that share becomes a vote count over ``n`` segments:

    - ``"floor"`` (default): ``max(1, int(segment_threshold * n))``, so at 0.5
      one segment of three suffices.
    - ``"ceil"``: the fewest votes ``k`` with ``k / n >= segment_threshold``,
      a share of at least ``segment_threshold`` (two of three at 0.5; a tie
      such as two of four still passes).

    ``buffer`` adds that many rows before each segment as lag context. It is
    applied only to segments cut from labels; a detector that returns its own
    segments (``detect_segments``, e.g. ``PeltRegimeDetector``) ignores it, and
    :func:`~causalts.regime.discovery.run_regime_discovery` warns.

    ``aggregation`` is one of ``"or"``, ``"majority"``, ``"weighted"`` or
    ``"intersection"``; ``regime_names``, if given, has one name per regime
    (``n_regimes`` entries). Other values warn at construction.
    """

    n_regimes: int = 3
    regime_params: list[RegimeParams] | None = None
    min_segment_length: int | None = None
    buffer: int = 0
    aggregation: str = "or"
    segment_threshold: float = 0.5
    regime_names: list[str] | None = None
    threshold_rounding: str = "floor"

    def __post_init__(self):
        if self.threshold_rounding not in ("floor", "ceil"):
            raise ValueError(
                "threshold_rounding must be 'floor' or 'ceil', got "
                f"{self.threshold_rounding!r}"
            )
        # Warn rather than raise: these configs construct without error today.
        # An unknown aggregation fails only later, once a regime has a graph.
        if self.aggregation not in _AGGREGATIONS:
            warnings.warn(
                f"Unknown aggregation {self.aggregation!r}; expected one of "
                f"{', '.join(repr(a) for a in _AGGREGATIONS)}. "
                "run_regime_discovery will raise ValueError once a regime "
                "produces a graph.",
                UserWarning,
                stacklevel=3,
            )
        if self.regime_names is not None and len(self.regime_names) != (self.n_regimes):
            warnings.warn(
                f"regime_names has {len(self.regime_names)} entries but "
                f"n_regimes is {self.n_regimes}; give one name per regime.",
                UserWarning,
                stacklevel=3,
            )
