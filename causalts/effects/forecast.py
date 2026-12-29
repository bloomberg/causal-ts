# Copyright 2025 Bloomberg Finance L.P.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Graph-informed forecasting using discovered causal structure."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def get_causal_parents(
    graph: np.ndarray,
    target: int | str,
    var_names: list[str] | None = None,
) -> list[tuple[str, int]]:
    """Extract causal parents of a target variable from the graph.

    Parameters
    ----------
    graph : np.ndarray
        Shape (d, d, max_lag+1). graph[i, j, lag]=1 means
        variable i at time t-lag causes variable j at time t.
    target : int or str
        Target variable index (int) or name (str).
    var_names : list[str] or None
        Variable names. Required if target is a string.

    Returns
    -------
    list[tuple[str, int]]
        List of (variable_name, lag) tuples for each parent edge.
    """
    d = graph.shape[0]
    max_lag = graph.shape[2] - 1

    if var_names is None:
        var_names = [f"X{i}" for i in range(d)]

    if isinstance(target, str):
        j = var_names.index(target)
    else:
        j = target

    parents = []
    for i in range(d):
        for lag in range(max_lag + 1):
            if graph[i, j, lag] == 1:
                if lag == 0 and i == j:
                    continue
                parents.append((var_names[i], lag))
    return parents


class _ARWrapper:
    """Wraps an AR fit to match the ETS interface (fittedvalues, forecast)."""

    def __init__(self, result, T: int):
        self._result = result
        self._T = T

    @property
    def fittedvalues(self) -> np.ndarray:
        fitted = np.asarray(self._result.fittedvalues)
        out = np.full(self._T, np.nan)
        out[self._T - len(fitted) :] = fitted
        return out

    def forecast(self, steps: int) -> np.ndarray:
        from ..utils._ets import check_steps

        return np.asarray(self._result.forecast(check_steps(steps)))

    @property
    def aic(self) -> float:
        return self._result.aic


def _feature_frame(
    data: pd.DataFrame,
    parents: list[tuple[str, int]],
    exog_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Lagged-parent and exogenous features, one row per row of ``data``."""
    frames = {}
    for var, lag in parents:
        col_name = f"{var}_lag{lag}" if lag > 0 else var
        frames[col_name] = data[var].shift(lag)

    if exog_cols:
        for col in exog_cols:
            frames[f"exog_{col}"] = data[col]

    return pd.DataFrame(frames, index=data.index)


def _future_index(index: pd.Index, horizon: int) -> pd.Index:
    """Index for ``horizon`` steps after the last entry of ``index``."""
    # A DatetimeIndex read from a file has no freq even when regular; infer it.
    freq = None
    if isinstance(index, pd.DatetimeIndex) and len(index):
        freq = index.freq or index.inferred_freq
    if freq is not None:
        out = pd.date_range(start=index[-1], periods=horizon + 1, freq=freq)[1:]
    elif isinstance(index, pd.PeriodIndex) and len(index):
        out = pd.period_range(index[-1] + 1, periods=horizon, freq=index.freq)
    elif isinstance(index, pd.RangeIndex):
        # stop need not be the next value (e.g. after df.iloc[::3]).
        start = index[-1] + index.step if len(index) else index.start
        out = pd.RangeIndex(start, start + index.step * horizon, index.step)
    else:
        if isinstance(index, pd.DatetimeIndex) and len(index):
            # e.g. trading days with holidays: no regular spacing to continue.
            warnings.warn(
                "forecast_horizon: data.index is a DatetimeIndex with no set or "
                "inferable frequency, so the forecast is indexed 0..horizon-1. "
                "Set data.index.freq to get dates.",
                UserWarning,
                stacklevel=3,
            )
        out = pd.RangeIndex(horizon)
    return out.rename(index.name)


def _build_feature_matrix(
    data: pd.DataFrame,
    parents: list[tuple[str, int]],
    target: str,
    exog_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build X, y matrices from parent lags and optional exogenous columns.

    Exogenous columns are included at lag 0 (contemporaneous — known at
    prediction time). Returns (X, y) with leading NaN rows dropped.
    """
    if not parents and not exog_cols:
        raise ValueError(
            f"No causal parents found for '{target}'. "
            "Cannot build a forecasting model without predictors."
        )

    X = _feature_frame(data, parents, exog_cols)
    y = data[target].copy()

    valid = X.notna().all(axis=1) & y.notna()
    return X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)


def _detect_seasonal_period(
    y: np.ndarray, max_period: int = 200, threshold: float = 0.2
) -> int | None:
    """Detect seasonality period from ACF on differenced series.

    The peak is the lag in ``2 .. min(T // 2, max_period)`` with the largest
    autocorrelation of the differenced series. It is the period if its
    autocorrelation is at least ``threshold`` and ``4 <= peak <= T // 3``;
    otherwise there is no season (``None``). Lags within a relative ``1e-12``
    of the largest autocorrelation count as numerically tied, and the smallest
    tied lag in ``4 .. T // 3`` is the period (if its own autocorrelation
    reaches ``threshold``), so rounding differences between ACF
    implementations (direct sums vs FFT) cannot swap a period for a tied lag
    outside that range (its multiple, or a lag below 4) in either direction.
    With a single largest autocorrelation this is the rule above.
    """
    from ..utils._tsa import acf

    T = len(y)
    if T < 10:
        return None

    diff = np.diff(y)
    nlags = min(T // 2, max_period)
    ac = acf(diff, nlags=nlags)[2:]
    if ac.size == 0:  # max_period < 2: no candidate lag
        return None
    best = float(np.max(ac))
    if not np.isfinite(best):  # e.g. constant differences: the ACF is NaN
        return None
    tied = 2 + np.flatnonzero(ac >= best - 1e-12 * abs(best))
    valid = tied[(tied >= 4) & (tied <= T // 3)]
    # The returned lag's own autocorrelation must reach the threshold.
    if valid.size and ac[valid[0] - 2] >= threshold:
        return int(valid[0])
    return None


def _ets_label(cfg: dict) -> str:
    """Short name of an ETS candidate configuration, for warnings."""
    parts = (
        ["damped trend" if cfg.get("damped") else "trend"] if cfg.get("trend") else []
    )
    if cfg.get("seasonal_period"):
        parts.append(f"season {cfg['seasonal_period']}")
    return ", ".join(parts) or "level"


def _log_rms_error(y_val: np.ndarray, pred) -> float:
    """``log`` of the root-mean-square held-out error, the candidates' score.

    Ranks like the mean squared error, but without overflow or underflow at any
    scale: each candidate's errors are scaled by ``s = max(|y_val|, |pred|)``
    (each operand before subtracting, so opposite-sign values near the float
    limit do not overflow) and by their own largest value, and the logs added.
    An exact forecast scores ``-inf``. Raises ``FloatingPointError`` for a
    non-finite forecast (a candidate failure).
    """
    pred = np.asarray(pred, dtype=float)
    if pred.shape != y_val.shape or not np.isfinite(pred).all():
        raise FloatingPointError("held-out forecasts are not finite")
    s = max(float(np.max(np.abs(y_val))), float(np.max(np.abs(pred))))
    if s == 0.0:
        return -np.inf
    r = y_val / s - pred / s
    rmax = float(np.max(np.abs(r)))
    if rmax == 0.0:
        return -np.inf
    return float(np.log(s) + np.log(rmax) + 0.5 * np.log(np.mean((r / rmax) ** 2)))


def _rms_from_log(log_rms: float) -> float:
    """The RMS error for a score of :func:`_log_rms_error` (inf past the float
    range), for messages."""
    with np.errstate(over="ignore"):
        return float(np.exp(log_rms))


def _fit_auto_ets(y: np.ndarray, seasonal_period: int | None = None):
    """Fit the best model from AR and ETS candidates.

    Model selection uses held-out multi-step MSE on the last
    ``min(30, max(5, T // 6))`` observations so that AR and ETS candidates are
    compared on the same metric (their likelihoods are not on a comparable
    scale, so AIC is not used).

    AR(1-3) candidates are included so that stationary autocorrelated
    series (e.g. pure AR processes) are not forced into SES, which would
    forecast a flat line for all multi-step horizons. The ETS candidates are
    additive Holt-Winters models (simple, additive trend, additive damped
    trend and, when ``seasonal_period`` is given, additive trend plus additive
    season) from :func:`causalts.utils._ets.fit_holt_winters`.
    """
    from ..utils import _ets
    from ..utils._tsa import ar_fit

    y = np.asarray(y, dtype=float)
    T = len(y)
    val_size = min(30, max(5, T // 6))
    y_train = y[:-val_size]
    y_val = y[-val_size:]

    def score(pred) -> float:
        return _log_rms_error(y_val, pred)

    # (score, order, label, refit on the full series); the winner is refitted
    # after every candidate is scored, so a failed refit falls back to the
    # runner-up with a warning instead of silently keeping an earlier best.
    scored: list[tuple[float, int, str, object]] = []
    ar_attempted = 0
    ar_errors: list[Exception] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for p in [1, 2, 3]:
            if len(y_train) <= p + 5:
                continue
            ar_attempted += 1
            try:
                res = ar_fit(y_train, p)
                mse = score(res.forecast(val_size))
            except Exception as exc:
                ar_errors.append(exc)
                continue
            scored.append(
                (
                    mse,
                    len(scored),
                    f"AR({p})",
                    lambda p=p: _ARWrapper(ar_fit(y, p), T),
                )
            )

        configs: list[dict] = [
            {},
            {"trend": True},
            {"trend": True, "damped": True},
        ]
        if seasonal_period is not None:
            configs.append({"trend": True, "seasonal_period": seasonal_period})

        ets_attempted = 0
        ets_errors: list[Exception] = []
        for cfg in configs:
            try:
                m = _ets.fit_holt_winters(y_train, **cfg)
            except _ets.SeriesTooShortError:
                continue  # series too short for this config: expected
            except Exception as exc:
                ets_attempted += 1
                ets_errors.append(exc)
                continue
            ets_attempted += 1
            try:
                mse = score(m.forecast(val_size))
            except Exception as exc:
                ets_errors.append(exc)
                continue
            scored.append(
                (
                    mse,
                    len(scored),
                    f"ETS({_ets_label(cfg)})",
                    lambda cfg=cfg: _ets.fit_holt_winters(y, **cfg),
                )
            )

        # Stable order on ties: the earlier candidate wins, as before.
        scored.sort(key=lambda c: (c[0], c[1]))
        best_model = None
        best_label = None
        refit_errors: list[tuple[str, float, Exception]] = []
        for log_rms, _, label, refit in scored:
            try:
                best_model = refit()
            except Exception as exc:
                refit_errors.append((label, log_rms, exc))
                continue
            best_label = label
            break

    if refit_errors:
        failed = "; ".join(
            f"{label} (held-out RMSE {_rms_from_log(log_rms):.4g}): {exc!r}"
            for label, log_rms, exc in refit_errors
        )
        n = len(refit_errors)
        which = (
            "best univariate candidate" if n == 1 else f"{n} best univariate candidates"
        )
        used = best_label
        if best_model is None:
            # Fit the fallback before announcing it: it may fail too (e.g. when
            # AR(1) was one of the candidates whose refit just failed).
            try:
                best_model = _fit_ar1_fallback(ar_fit, y, T)
            except Exception as exc:
                raise RuntimeError(
                    f"every univariate candidate failed to refit on the full "
                    f"series ({failed}), and so did the AR(1) fallback ({exc!r})"
                ) from exc
            used = "the univariate AR(1) fallback"
        warnings.warn(
            f"the {which}, {failed}, failed to refit on the full series; using "
            f"{used} instead",
            RuntimeWarning,
            stacklevel=3,
        )

    if ar_attempted and len(ar_errors) == ar_attempted:
        # Outside the suppressed block: a statsmodels API change once made every
        # AR candidate fail silently, leaving only exponential smoothing.
        warnings.warn(
            f"every AR candidate failed to fit; last error: {ar_errors[-1]!r}",
            RuntimeWarning,
            stacklevel=3,
        )

    if ets_attempted and len(ets_errors) == ets_attempted:
        # Outside the suppressed block: a broken ETS fit would otherwise turn the
        # fallback into AR-only without notice.
        warnings.warn(
            f"every ETS candidate failed to fit; last error: {ets_errors[-1]!r}",
            RuntimeWarning,
            stacklevel=3,
        )

    if best_model is None:
        best_model = _fit_ar1_fallback(ar_fit, y, T)

    return best_model


def _fit_ar1_fallback(ar_fit, y: np.ndarray, T: int) -> _ARWrapper:
    """AR(1) on the full series: the fallback when no candidate could be used."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _ARWrapper(ar_fit(y, 1), T)


def _is_c_name(name):
    """A time-index node name: CDNOTS's ``"C"`` or a preset label like ``"C_lin"``."""
    return str(name) == "C" or str(name).startswith("C_")


class CausalForecaster:
    """Forecast time series using graph-informed feature selection.

    Uses the discovered causal graph to select relevant lagged predictors
    for each target variable, then fits an sklearn-compatible model.

    Exogenous variables (known future values of external regressors) are
    supported via the ``exog`` parameter. They are added as contemporaneous
    (lag-0) features to every causal model and must be supplied at predict /
    forecast time.

    Variables with no causal parents fall back to a univariate model chosen
    among AR(1)-AR(3) and ETS candidates (simple, additive-trend, damped-trend,
    and additive-seasonal when a seasonal period is detected) by multistep MSE
    on a held-out tail of the series; AIC is not used because the AR and ETS
    likelihoods are not on a comparable scale. The ETS candidates are additive
    Holt-Winters models fitted in-house (no statsmodels needed). This fallback
    is skipped when ``exog`` is provided -- all variables then receive a
    regression model with the exog features.

    Parameters
    ----------
    graph : np.ndarray
        Shape (d, d, max_lag+1) discovered causal graph.
    var_names : list[str] or None
        Variable names corresponding to graph dimensions.
    model : object or None
        sklearn-compatible regressor (cloned per target).
        Defaults to LinearRegression.
    include_contemp : bool
        Whether to include contemporaneous parents (lag=0)
        as features. Default True. Set False for pure forecasting
        (no access to other variables at prediction time).
    exog_fallback : bool
        If True (default), fit auto AR/ETS models for
        exogenous variables (no causal parents) so that multi-step
        forecasting does not break on missing root-node predictions.
        Ignored when exog columns are provided.
    exclude_C : bool
        If True, drop the last graph row/column (the time-index node C
        appended by discovery engines with ``include_C=True``) and a
        trailing ``"C"`` name. Handles a single time node only; engines
        that append several C basis columns need manual slicing.
        Default False.

    Examples
    --------
    ::

        from causalts.effects.forecast import CausalForecaster

        # forecast_horizon() needs models without lag-0 parents
        forecaster = CausalForecaster(
            G_hat, var_names=df.columns, include_contemp=False
        )
        forecaster.fit(df_train, exog=exog_train)
        preds = forecaster.predict(df_test, exog=exog_test)
        scores = forecaster.score(df_train, exog=exog_train)
        fcast = forecaster.forecast_horizon(
            df_train, horizon=30, exog_future=exog_future
        )
    """

    def __init__(
        self,
        graph: np.ndarray,
        var_names: list[str] | None = None,
        model=None,
        include_contemp: bool = True,
        exog_fallback: bool = True,
        *,
        exclude_C: bool = False,
    ):
        graph = np.asarray(graph)
        if exclude_C:
            # Discovery engines with include_C=True append one time-index
            # node as the last row/column; drop exactly that node. Engines
            # that append several C basis columns are not handled here.
            if graph.ndim != 3:
                raise ValueError(
                    f"exclude_C=True needs a 3-D graph, got shape {graph.shape}."
                )
            graph = graph[:-1, :-1, :]
        if graph.ndim != 3 or graph.shape[0] != graph.shape[1]:
            raise ValueError(
                f"graph must be a square 3-D array, got shape {graph.shape}."
            )
        d = graph.shape[0]
        if var_names is None:
            self.var_names = [f"X{i}" for i in range(d)]
        else:
            names = list(var_names)
            if exclude_C and len(names) == d + 1 and _is_c_name(names[-1]):
                names = names[:-1]
            if len(names) != d:
                hint = ""
                if d > len(names):
                    hint = (
                        f" The graph has {d - len(names)} more node(s) than "
                        "names; if they are trailing time-index C nodes from "
                        "a discovery engine, drop them with "
                        f"graph[:{len(names)}, :{len(names)}, :]"
                        + (
                            " or pass exclude_C=True."
                            if d == len(names) + 1 and not exclude_C
                            else "."
                        )
                    )
                raise ValueError(
                    f"len(var_names) ({len(names)}) does not match the "
                    f"number of graph nodes ({d}).{hint}"
                )
            self.var_names = names
        self.graph = graph
        if model is None:
            from sklearn.linear_model import LinearRegression

            model = LinearRegression()
        self.model_template = model
        self.include_contemp = include_contemp
        self.exog_fallback = exog_fallback
        self.models_: dict[str, object] = {}
        self.parents_: dict[str, list[tuple[str, int]]] = {}
        self.exog_models_: dict[str, object] = {}
        self.exog_cols_: list[str] = []

    def _merge_exog(
        self, data: pd.DataFrame, exog: pd.DataFrame | None
    ) -> pd.DataFrame:
        """Return a copy of data with exog columns appended."""
        if exog is None or not self.exog_cols_:
            return data
        data = data.copy()
        for col in self.exog_cols_:
            data[col] = exog[col].values
        return data

    def fit(
        self,
        data: pd.DataFrame,
        targets: list[str] | None = None,
        exog: pd.DataFrame | None = None,
    ) -> "CausalForecaster":
        """Fit forecasting models for each target variable.

        Parameters
        ----------
        data : pd.DataFrame
            Time series DataFrame (T, d).
        targets : list[str] or None
            Variables to forecast. Defaults to all variables
            that have at least one causal parent. When ``exog`` is
            provided, defaults to all variables (parentless variables
            use exog as their only features).
        exog : pd.DataFrame or None
            Optional DataFrame (T, k) of exogenous variables.
            Columns are added as contemporaneous (lag-0) features to
            all regression models. Future values must be supplied to
            ``predict()`` and ``forecast_horizon()``.

        Returns
        -------
        CausalForecaster
            self (fitted).
        """
        self.exog_cols_ = list(exog.columns) if exog is not None else []
        missing = [n for n in self.var_names if n not in data.columns]
        if missing:
            hint = ""
            if any(_is_c_name(n) for n in missing):
                hint = (
                    " The graph likely carries the time-index (C) node: drop "
                    "it with graph[:d, :d, :] or pass exclude_C=True."
                )
            raise ValueError(
                f"data is missing columns {missing} named by the graph.{hint}"
            )
        data_ext = self._merge_exog(data, exog)

        if targets is None:
            targets = []
            for j, name in enumerate(self.var_names):
                parents = get_causal_parents(self.graph, j, self.var_names)
                if parents or self.exog_cols_:
                    targets.append(name)

        for target in targets:
            j = self.var_names.index(target)
            parents = get_causal_parents(self.graph, j, self.var_names)

            if not self.include_contemp:
                parents = [(v, lag) for v, lag in parents if lag > 0]

            if not parents and not self.exog_cols_:
                continue

            self.parents_[target] = parents
            X, y = _build_feature_matrix(data_ext, parents, target, self.exog_cols_)
            from sklearn.base import clone

            m = clone(self.model_template)
            m.fit(X, y)
            self.models_[target] = m

        # AR/ETS fallback for parentless variables — only when no exog provided
        if self.exog_fallback and not self.exog_cols_:
            fitted_vars = set(self.models_.keys())
            for name in self.var_names:
                if name not in fitted_vars:
                    series = data[name].dropna().values
                    if len(series) < 4:
                        continue
                    period = _detect_seasonal_period(series)
                    self.exog_models_[name] = _fit_auto_ets(series, period)

        return self

    def predict(
        self,
        data: pd.DataFrame,
        targets: list[str] | None = None,
        exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Generate in-sample predictions for target variables.

        Parameters
        ----------
        data : pd.DataFrame
            Time series DataFrame (T, d).
        targets : list[str] or None
            Variables to predict. Defaults to all fitted targets.
        exog : pd.DataFrame or None
            Exogenous variables aligned with data. Required if the
            model was fitted with exog.

        Returns
        -------
        pd.DataFrame
            DataFrame with predictions (NaN where insufficient lag data).
        """
        if self.exog_cols_ and exog is None:
            raise ValueError(
                f"Model fitted with exogenous columns {self.exog_cols_}; "
                "provide exog= to predict()."
            )
        data_ext = self._merge_exog(data, exog)

        if targets is None:
            targets = sorted(set(self.models_) | set(self.exog_models_))

        results = {}
        for target in targets:
            if target in self.models_:
                parents = self.parents_[target]
                # Predict row by row where every feature is available, so rows
                # after an interior gap stay aligned with their timestamps.
                X = _feature_frame(data_ext, parents, self.exog_cols_)
                valid = X.notna().all(axis=1).to_numpy()
                preds = np.full(len(data), np.nan)
                if valid.any():
                    preds[valid] = self.models_[target].predict(X.loc[valid])
                results[target] = preds
            elif target in self.exog_models_:
                fitted = np.asarray(self.exog_models_[target].fittedvalues)
                preds = np.full(len(data), np.nan)
                n = min(len(data), len(fitted))
                preds[:n] = fitted[:n]
                results[target] = preds
            else:
                raise ValueError(
                    f"No model fitted for '{target}'. "
                    f"Available: {sorted(set(self.models_) | set(self.exog_models_))}"
                )

        return pd.DataFrame(results, index=data.index)

    def score(
        self,
        data: pd.DataFrame,
        targets: list[str] | None = None,
        exog: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """Compute R-squared for each target on given data.

        Parameters
        ----------
        data : pd.DataFrame
            Time series DataFrame (T, d).
        targets : list[str] or None
            Variables to score. Defaults to all fitted targets.
        exog : pd.DataFrame or None
            Exogenous variables aligned with data. Required if the
            model was fitted with exog.

        Returns
        -------
        dict[str, float]
            Dict mapping variable name to R-squared.
        """
        if self.exog_cols_ and exog is None:
            raise ValueError(
                f"Model fitted with exogenous columns {self.exog_cols_}; "
                "provide exog= to score()."
            )
        data_ext = self._merge_exog(data, exog)

        if targets is None:
            targets = sorted(set(self.models_) | set(self.exog_models_))

        scores = {}
        for target in targets:
            if target in self.models_:
                parents = self.parents_[target]
                X, y = _build_feature_matrix(data_ext, parents, target, self.exog_cols_)
                scores[target] = self.models_[target].score(X, y)
            elif target in self.exog_models_:
                m = self.exog_models_[target]
                y = data[target].dropna().values
                fitted = np.asarray(m.fittedvalues)
                n = min(len(y), len(fitted))
                y_a, f_a = y[:n], fitted[:n]
                valid = ~np.isnan(f_a)
                y_v, f_v = y_a[valid], f_a[valid]
                if len(y_v) == 0:
                    scores[target] = 0.0
                    continue
                ss_res = np.sum((y_v - f_v) ** 2)
                ss_tot = np.sum((y_v - y_v.mean()) ** 2)
                scores[target] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return scores

    def feature_importance(self, target: str) -> pd.DataFrame:
        """Get feature importance for a fitted target model.

        For linear models, returns coefficients. For tree-based models,
        returns ``feature_importances_``. Falls back to None if unavailable.

        Parameters
        ----------
        target : str
            Variable name.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns [parent, lag, importance].
        """
        if target not in self.models_:
            raise ValueError(f"No model fitted for '{target}'.")

        model = self.models_[target]
        parents = self.parents_[target]

        feature_names: list[tuple[str, int]] = [(v, l) for v, l in parents]
        for col in self.exog_cols_:
            feature_names.append((f"exog_{col}", 0))

        if hasattr(model, "coef_"):
            importances = np.abs(model.coef_)
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            importances = [None] * len(feature_names)

        rows = []
        for (var, lag), imp in zip(feature_names, importances):
            rows.append({"parent": var, "lag": lag, "importance": imp})
        return pd.DataFrame(rows).sort_values("importance", ascending=False)

    def forecast_horizon(
        self,
        data: pd.DataFrame,
        horizon: int = 1,
        targets: list[str] | None = None,
        exog_future: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Multi-step ahead forecasting via iterative prediction.

        Uses fitted models to predict forward one step at a time,
        feeding predictions back as inputs for subsequent steps.
        Only works when no fitted model uses a lag-0 parent (always
        the case with ``include_contemp=False``). Exogenous columns
        enter at lag 0 through ``exog_future`` and are allowed.

        Parameters
        ----------
        data : pd.DataFrame
            Historical time series DataFrame (T, d).
        horizon : int
            Number of steps ahead to forecast.
        targets : list[str] or None
            Variables to forecast. Defaults to all fitted targets.
        exog_future : pd.DataFrame or None
            DataFrame of shape (horizon, k) with future values
            of exogenous variables, in the same column order as the
            ``exog`` passed to ``fit()``. Required when the model was
            fitted with exog.

        Returns
        -------
        pd.DataFrame
            DataFrame of shape (horizon, len(targets)) with forecasted
            values. Its index continues ``data.index``: the next dates of
            a ``DatetimeIndex`` whose frequency is set or can be inferred,
            the next periods of a ``PeriodIndex``, the next integers of a
            ``RangeIndex`` (same step), otherwise positions
            ``0..horizon-1`` (with a warning for a ``DatetimeIndex``). The
            index name is kept.

        Raises
        ------
        TypeError, ValueError
            If ``horizon`` is not an integer of at least 1.
        """
        from ..utils._ets import check_steps

        horizon = check_steps(horizon, "horizon")
        contemp = sorted(
            f"{var} -> {target}"
            for target, parents in self.parents_.items()
            for var, lag in parents
            if lag == 0
        )
        if contemp:
            raise ValueError(
                "Multi-step forecasting requires models without lag-0 parents "
                f"(fitted with {', '.join(contemp)}); fit a new CausalForecaster "
                "with include_contemp=False. Contemporaneous parents are unavailable "
                "at forecast time."
            )
        if self.exog_cols_ and exog_future is None:
            raise ValueError(
                f"Model fitted with exogenous columns {self.exog_cols_}; "
                "provide exog_future= (DataFrame of shape (horizon, k))."
            )
        if exog_future is not None and len(exog_future) < horizon:
            raise ValueError(
                f"exog_future must have at least {horizon} rows, "
                f"got {len(exog_future)}."
            )

        fitted = sorted(set(self.models_) | set(self.exog_models_))
        if targets is None:
            targets = fitted
        # Every fitted variable is forecast so later steps can read the
        # predicted parents; only ``targets`` are returned.
        step_vars = fitted + [t for t in targets if t not in fitted]

        exog_forecasts = {
            var: np.asarray(model.forecast(horizon))
            for var, model in self.exog_models_.items()
        }

        extended = data.copy()
        forecasts = []

        for step in range(horizon):
            row = {}
            for target in step_vars:
                if target in exog_forecasts:
                    row[target] = exog_forecasts[target][step]
                elif target in self.models_:
                    parents = self.parents_[target]
                    feat = {}
                    for var, lag in parents:
                        col_name = f"{var}_lag{lag}" if lag > 0 else var
                        idx = len(extended) - lag
                        if idx < 0:
                            feat[col_name] = np.nan
                        else:
                            feat[col_name] = extended[var].iloc[idx]

                    if exog_future is not None:
                        for col in self.exog_cols_:
                            feat[f"exog_{col}"] = exog_future.iloc[step][col]

                    X_row = pd.DataFrame([feat])
                    if X_row.isna().any(axis=1).iloc[0]:
                        row[target] = np.nan
                    else:
                        row[target] = self.models_[target].predict(X_row)[0]
                else:
                    row[target] = np.nan

            forecasts.append(row)

            new_row = {}
            for col in extended.columns:
                new_row[col] = row.get(col, np.nan)
            extended = pd.concat([extended, pd.DataFrame([new_row])], ignore_index=True)

        out = pd.DataFrame(forecasts, columns=step_vars)[list(targets)]
        out.index = _future_index(data.index, horizon)
        return out

    def __repr__(self):
        n_causal = len(self.models_)
        n_exog = len(self.exog_models_)
        n_ext = len(self.exog_cols_)
        exog_str = f", exog_features={n_ext}" if n_ext else ""
        return (
            f"CausalForecaster(causal={n_causal}, exog_ets={n_exog}, "
            f"model={type(self.model_template).__name__}{exog_str})"
        )
