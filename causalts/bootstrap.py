# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Temporal bootstrap for causal discovery on time series.

The key function is :func:`temporal_bootstrap`, which runs any discovery
callable repeatedly on random contiguous windows of a time series and
aggregates the results into a link-persistence matrix.

Unlike random-index subsampling (as in ``run_stability_selection``), contiguous
windows preserve the temporal autocorrelation structure of the process —
essential for time-series causal discovery.  The pattern mirrors ``boot.strength``
in the bnlearn R package and the bootstrap used in the elbe_river example.
"""

from __future__ import annotations

import traceback
import warnings
from typing import Callable

import numpy as np
import pandas as pd

from ._warnings import external_stacklevel


def _describe_output(arr):
    """``discovery_fn``'s output as stored, for an error message."""
    if arr.dtype == object and arr.size:
        return f"it returned {type(arr.flat[0]).__name__}"
    return f"it returned an array of dtype {arr.dtype}"


def temporal_bootstrap(
    df: pd.DataFrame,
    discovery_fn: Callable[[pd.DataFrame], np.ndarray],
    n_bootstrap: int = 20,
    window_frac: float = 0.6,
    seed: int = 42,
    show_progress: bool = True,
    retain_graphs: bool = True,
) -> dict:
    """Contiguous-window temporal bootstrap for causal discovery.

    Draws ``n_bootstrap`` random contiguous windows from ``df``, runs
    ``discovery_fn`` on each window, and returns the per-edge mean
    (persistence / frequency) alongside the raw per-run outputs.

    The callable ``discovery_fn`` receives a *reset-index* DataFrame of
    length ``window_size`` and must return a numpy array of shape
    ``(d, d, max_lag+1)`` — binary (e.g. CDNOTS's ``cg_tig``, or GRACE's
    ``cg_tig != 0``) or continuous scores.  The mean is meaningful in both cases.

    Parameters
    ----------
    df : DataFrame of shape (T, d)
        Full time series. Any index is acceptable; windows are extracted
        by integer position.
    discovery_fn : callable (DataFrame) -> ndarray (d, d, L)
        Discovery algorithm to run on each window.  Must return an array
        whose mean across runs gives the desired persistence measure.
        Example wrappers::

            # CDNOTS
            import numpy as np
            from causalts import run_cdnots, run_grace
            from causalts.ci_tests import ParCorr
            ci = ParCorr(np.zeros((2, 2)))
            def my_discovery(sub):
                res = run_cdnots(sub, ci, num_lags=2, include_C=False, alpha=0.05)
                return res.cg_tig

            # GRACE (final graph: the AR head's F-tested self-loops have no
            # gate value, and the effect floor's pruned edges keep theirs)
            def grace_discovery(sub):
                res = run_grace(sub, max_lag=2, model_seed=0, verbose=False)
                return (np.asarray(res.cg_tig) != 0).astype(float)

    n_bootstrap : int, default 20
        Number of bootstrap windows to draw.
    window_frac : float, default 0.6
        Fraction of T to use as window size.  Must satisfy
        ``window_frac * T >= 10`` (a practical minimum).
    seed : int, default 42
        Seed for the window-start RNG.  Each run's ``discovery_fn`` is
        called with its own internal state; set ``model_seed`` inside the
        closure for full reproducibility of GRACE runs.
    show_progress : bool, default True
        Show a tqdm progress bar.
    retain_graphs : bool, default True
        Keep every run's output and return them as ``graphs``.  Set to
        ``False`` to keep only a float64 running sum instead, so memory no
        longer grows with ``n_bootstrap``; ``graphs`` is then ``None``.

    Returns
    -------
    dict with keys:

    ``persistence`` : ndarray (d, d, L)
        Element-wise mean of all successful run outputs.  For binary
        ``discovery_fn`` outputs, values ∈ [0, 1] represent the fraction
        of windows in which each edge was discovered.  Apply any threshold
        to obtain a final graph::

            G = (result["persistence"] >= 0.6).astype(int)

    ``graphs`` : list of ndarray or None
        Raw output of ``discovery_fn`` for each successful run, in order.
        ``None`` when ``retain_graphs=False``.

    ``n_success`` : int
        Number of runs that completed without error.

    ``n_errors`` : int
        Number of runs that raised an exception (see ``errors``).

    ``window_size`` : int
        Number of rows per window (``floor(T * window_frac)``).

    ``errors`` : list of (run_index, error_message)
        Diagnostic information for failed runs.

    Raises
    ------
    ValueError
        If ``n_bootstrap`` is not a positive integer, if ``window_frac`` is
        not a finite value in the open interval ``(0, 1)``, if the window
        size is too small (< 10 rows), if the dataset is too short to draw
        even one window, or if ``discovery_fn`` returns inconsistent output
        shapes across runs.
    RuntimeError
        If every run raised.
    TypeError
        With ``retain_graphs=True``, if the outputs cannot be averaged, e.g.
        ``discovery_fn`` returned the result object or ``None`` rather than an
        array. With ``retain_graphs=False`` each output is converted to float
        as it arrives: a result object fails that conversion on every run (the
        ``RuntimeError`` above, with a hint), and ``None`` becomes NaN (see
        Warns).

    Warns
    -----
    UserWarning
        If some runs raised but not all, with the count and the first error;
        ``persistence`` is then the mean over the successful runs.
    UserWarning
        If ``discovery_fn``'s first successful output is a scalar (0-d), such
        as ``None``, which ``retain_graphs=False`` turns into NaN; it should be
        an array of shape ``(d, d, L)``. The result is computed as before.

    Examples
    --------
    >>> from causalts import run_cdnots, temporal_bootstrap
    >>> from causalts.ci_tests import ParCorr
    >>> import numpy as np
    >>> import pandas as pd
    >>>
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((300, 3))
    >>> for t in range(1, 300):
    ...     x[t, 1] += 0.6 * x[t - 1, 0]
    ...     x[t, 2] += 0.5 * x[t - 1, 1]
    >>> df = pd.DataFrame(x, columns=["X0", "X1", "X2"])
    >>>
    >>> ci = ParCorr(np.zeros((2, 2)))
    >>> def my_discovery(sub):
    ...     res = run_cdnots(sub, ci, num_lags=2, include_C=False, alpha=0.05)
    ...     return res.cg_tig
    >>>
    >>> result = temporal_bootstrap(df, my_discovery, n_bootstrap=20,
    ...                             window_frac=0.6, seed=42, show_progress=False)
    >>> result["n_success"], result["persistence"].shape
    (20, (3, 3, 3))
    >>> G_stable = (result["persistence"] >= 0.6).astype(int)
    >>> int(G_stable[0, 1, 1]), int(G_stable[1, 2, 1])  # X0 -> X1 -> X2 at lag 1
    (1, 1)
    """
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 1
    ):
        raise ValueError(
            f"n_bootstrap must be a positive integer, got {n_bootstrap!r}."
        )

    try:
        valid_frac = bool(np.isfinite(window_frac)) and 0.0 < window_frac < 1.0
    except TypeError:
        valid_frac = False
    if not valid_frac:
        raise ValueError(
            "window_frac must be a finite float in the open interval (0, 1), "
            f"got {window_frac!r}."
        )

    T = len(df)
    W = int(T * window_frac)

    if W < 10:
        raise ValueError(
            f"window_size = int({T} * {window_frac}) = {W} is too small "
            f"(minimum 10 rows). Increase window_frac or use a larger dataset."
        )
    if W >= T:
        raise ValueError(f"window_size {W} >= T {T}. Use window_frac < 1.0.")

    rng = np.random.default_rng(seed)

    try:
        from tqdm.auto import tqdm as _tqdm

        _has_tqdm = True
    except ImportError:
        _has_tqdm = False

    graphs: list[np.ndarray] = []
    total: np.ndarray | None = None
    n_success = 0
    errors: list[tuple[int, str]] = []
    expected_shape: tuple | None = None
    first_error_is_conversion = False

    iterator = range(n_bootstrap)
    if show_progress and _has_tqdm:
        iterator = _tqdm(iterator, desc="temporal_bootstrap", unit="run")

    for i in iterator:
        start = int(rng.integers(0, T - W + 1))
        window = df.iloc[start : start + W].reset_index(drop=True)
        try:
            result = discovery_fn(window)
        except Exception:
            errors.append((i, traceback.format_exc()))
            continue
        try:
            if retain_graphs:
                # Copy: discovery_fn may reuse one output buffer across runs.
                arr = np.array(result, copy=True)
            else:
                arr = np.asarray(result, dtype=np.float64)
        except Exception:
            # Recorded like a discovery_fn error; remembered so the
            # all-runs-failed message can point at the output type.
            if not errors:
                first_error_is_conversion = True
            errors.append((i, traceback.format_exc()))
            continue
        if expected_shape is None:
            expected_shape = arr.shape
            # Object scalars with retain_graphs=True (None, a result object)
            # fail to average below with a TypeError, so no warning first.
            if arr.ndim == 0 and (not retain_graphs or arr.dtype != object):
                # Warn only: a scalar output still averages (None to NaN with
                # retain_graphs=False), and that call succeeds today.
                warnings.warn(
                    f"temporal_bootstrap: discovery_fn returned a scalar "
                    f"({type(result).__name__}), not an array of shape (d, d, L) "
                    "such as result.cg_tig"
                    + (
                        "; None is read as NaN, so persistence will be NaN."
                        if result is None and not retain_graphs
                        else "."
                    ),
                    UserWarning,
                    stacklevel=external_stacklevel(),
                )
        elif arr.shape != expected_shape:
            raise ValueError(
                f"discovery_fn returned an inconsistent output shape on run {i}: "
                f"got {arr.shape}, expected {expected_shape} (the shape from the "
                "first successful run). All runs must return the same shape."
            )
        n_success += 1
        if retain_graphs:
            graphs.append(arr)
        elif total is None:
            total = arr.copy()
        else:
            total += arr

    if n_success == 0:
        hint = (
            "discovery_fn's output could not be converted to an array: it must "
            "return an array of shape (d, d, L), e.g. result.cg_tig rather than "
            "the result object. "
            if first_error_is_conversion
            else ""
        )
        raise RuntimeError(
            f"All {n_bootstrap} bootstrap runs failed. {hint}"
            f"First error:\n{errors[0][1] if errors else 'unknown'}"
        )
    if errors:
        warnings.warn(
            f"temporal_bootstrap: {len(errors)} of {n_bootstrap} runs failed; "
            f"persistence is the mean over the {n_success} that succeeded. See "
            "the result's 'errors' for the tracebacks. First error: "
            f"{errors[0][1].strip().splitlines()[-1]}",
            UserWarning,
            stacklevel=external_stacklevel(),
        )

    if retain_graphs:
        try:
            persistence = np.mean(graphs, axis=0)
        except TypeError as exc:
            raise TypeError(
                "temporal_bootstrap: could not average discovery_fn's outputs ("
                f"{_describe_output(graphs[0])}). "
                "discovery_fn must return a numeric array of shape (d, d, L), "
                "e.g. result.cg_tig rather than the result object."
            ) from exc
    else:
        persistence = total / n_success

    return {
        "persistence": persistence,
        "graphs": graphs if retain_graphs else None,
        "n_success": n_success,
        "n_errors": len(errors),
        "window_size": W,
        "errors": errors,
    }
