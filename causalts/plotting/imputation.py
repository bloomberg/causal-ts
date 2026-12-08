# Copyright 2026 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Imputation plot: observed values, imputed mean and band over the gaps."""

import matplotlib.pyplot as plt
import numpy as np

from ..imputation import mi_bands
from ._theme import theme_color, tweak

# Colours from the theme: observed values in the foreground (black in the light
# theme), the imputed mean and band in pos_number and the true values in
# neg_number (Okabe-Ito blue / vermilion in the light theme, as in pairs_panel).


def plot_imputation(df, copies, true_values=None, cols=None, q=(0.05, 0.95), ax=None):
    """Plot imputed copies against the observed series, one panel per column.

    Each panel shows the observed values (dots in the theme foreground, black
    by default, joined by a thin line),
    the imputed mean over the copies at the missing cells, and the shaded
    pointwise MI range between the ``q`` quantiles of the copies (from
    :func:`~causalts.imputation.mi_bands`). With ``true_values`` the true
    values at the missing cells are overlaid as crosses.

    Parameters
    ----------
    df : pandas.DataFrame
        The observed frame, NaN marking a missing value.
    copies : list of pandas.DataFrame
        Completed copies of ``df`` (e.g. from
        :func:`~causalts.imputation.mi_impute`); same index and columns.
    true_values : pandas.DataFrame, optional
        The complete series (for synthetic data), same index and columns.
    cols : list of str, optional
        Columns to plot; default every column with a missing value, or every
        column if there is none.
    q : tuple of two floats, default (0.05, 0.95)
        Quantiles of the band.
    ax : matplotlib Axes or array of Axes, optional
        One axis per plotted column; a new figure is created if omitted.

    Returns
    -------
    (matplotlib.figure.Figure, numpy.ndarray of Axes)
    """
    if cols is None:
        cols = [c for c in df.columns if df[c].isna().any()] or list(df.columns)
    cols = list(cols)
    if not cols:
        raise ValueError("plot_imputation: cols is empty")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"plot_imputation: unknown column(s) {missing}")
    for name, other in (
        ("copies", copies[0] if copies else None),
        ("true_values", true_values),
    ):
        if other is not None and not (
            other.index.equals(df.index) and other.columns.equals(df.columns)
        ):
            raise ValueError(
                f"plot_imputation: {name} must share df's index and columns"
            )
    fill, lower, upper = mi_bands(copies, q=q, observed=df)
    if ax is None:
        fig, axes = plt.subplots(
            len(cols), 1, figsize=(9, 2.2 * len(cols)), sharex=True, squeeze=False
        )
        axes = axes[:, 0]
    else:
        axes = np.atleast_1d(np.asarray(ax, dtype=object)).ravel()
        if len(axes) != len(cols):
            raise ValueError(
                f"plot_imputation: got {len(axes)} axes for {len(cols)} column(s)"
            )
        fig = axes[0].figure
    obs_color = theme_color(None, "foreground")
    fill_color = theme_color(None, "pos_number")
    true_color = theme_color(None, "neg_number")
    band_color, band_alpha, band_edge = fill_color, 0.25, None
    mean_color, mean_lw, obs_alpha = fill_color, 1.0, 0.5
    style = tweak("imputation")
    if style:  # dark theme: a denser band with a rim, lighter observations
        band_alpha = style["band_alpha"]
        band_edge = (theme_color(None, "line"), style["band_edge_width"])
        mean_lw = style["mean_width"]
        obs_alpha = style["observed_alpha"]
    x = np.asarray(df.index)
    pct = f"{q[0]:.0%}-{q[1]:.0%}"
    for a, c in zip(axes, cols):
        gap = df[c].isna().to_numpy()
        obs = df[c].to_numpy(dtype=float, na_value=np.nan)  # nullable dtypes too
        a.plot(x, obs, color=obs_color, lw=0.6, alpha=obs_alpha)
        a.plot(x[~gap], obs[~gap], ".", color=obs_color, ms=2.5, label="observed")
        if gap.any():
            # widen each gap run by its observed neighbours so the band joins
            # the observed line instead of floating between points
            span = gap | np.r_[gap[1:], False] | np.r_[False, gap[:-1]]
            a.fill_between(
                x,
                lower[c].to_numpy(),
                upper[c].to_numpy(),
                where=span,
                color=band_color,
                alpha=band_alpha,
                lw=0,
                label=f"pointwise MI range ({pct})",
            )
            if band_edge is not None:  # rim of the band
                for bound in (lower[c], upper[c]):
                    a.plot(
                        x,
                        np.where(span, bound.to_numpy(), np.nan),
                        color=band_edge[0],
                        lw=band_edge[1],
                    )
            f = np.where(span, fill[c].to_numpy(), np.nan)
            a.plot(x, f, color=mean_color, lw=mean_lw, label="imputed mean")
            if true_values is not None:
                a.plot(
                    x[gap],
                    true_values[c].to_numpy(dtype=float)[gap],
                    "x",
                    color=true_color,
                    ms=3,
                    label="true value",
                )
        a.set_ylabel(str(c))
    axes[0].legend(loc="upper right", fontsize=7, ncol=4, frameon=False)
    return fig, axes
