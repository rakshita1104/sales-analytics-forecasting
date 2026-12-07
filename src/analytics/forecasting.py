"""Statistical time-series forecasting with backtest comparison (MAE, RMSE, MAPE)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


@dataclass
class ModelMetrics:
    """Out-of-sample evaluation metrics on the holdout backtest window."""

    model_name: str
    mae: float
    rmse: float
    mape: float
    is_best: bool = False


@dataclass
class ForecastOutput:
    """Combined history, backtest comparison, and future predictions."""

    freq: str
    horizon_days: int
    horizon_steps: int
    best_model: str
    history: pd.DataFrame
    backtest: pd.DataFrame
    forecasts: pd.DataFrame
    metrics: list[ModelMetrics]


def _prepare_series(df: pd.DataFrame, freq: str = "W") -> pd.Series:
    """Resample transactional orders into a continuous, regularly spaced sales series."""
    if df.empty:
        return pd.Series(dtype=float)

    rule = "W-SUN" if freq == "W" else "D"
    ts = (
        df.set_index("order_date")["sales"]
        .resample(rule)
        .sum()
        .asfreq(rule, fill_value=0.0)
        .astype(float)
    )
    return ts


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    """Compute MAE, RMSE, and safe MAPE (excluding near-zero actuals)."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    err = actual - predicted
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))

    non_zero = np.abs(actual) > 1e-6
    if np.any(non_zero):
        mape = float(np.mean(np.abs(err[non_zero] / actual[non_zero])) * 100.0)
    else:
        mape = 0.0
    return round(mae, 2), round(rmse, 2), round(mape, 2)


def _forecast_moving_average(
    series: pd.Series, steps: int, seasonal_period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seasonal-aware Moving Average forecast with empirical residual CI."""
    window = min(max(4, seasonal_period // 4 if seasonal_period >= 12 else 4), len(series))
    recent_level = float(series.iloc[-window:].mean())

    if len(series) >= seasonal_period * 2:
        # Multiplicative seasonal indices from full history
        overall_mean = float(series.mean()) or 1.0
        idx_mod = np.arange(len(series)) % seasonal_period
        seasonal_factors = (
            pd.Series(series.values).groupby(idx_mod).mean() / overall_mean
        ).to_dict()
        start_mod = len(series) % seasonal_period
        preds = np.array(
            [recent_level * seasonal_factors.get((start_mod + i) % seasonal_period, 1.0) for i in range(steps)],
            dtype=float,
        )
    else:
        preds = np.full(steps, recent_level, dtype=float)

    rolling_std = float(series.diff().dropna().std()) if len(series) > 2 else float(series.std())
    if np.isnan(rolling_std) or rolling_std == 0:
        rolling_std = max(recent_level * 0.1, 1.0)

    margin = 1.96 * rolling_std * np.sqrt(np.arange(1, steps + 1) / max(window, 1))
    preds = np.clip(preds, 0.0, None)
    lower = np.clip(preds - margin, 0.0, None)
    upper = preds + margin
    return preds, lower, upper


def _forecast_holt_winters(
    series: pd.Series, steps: int, seasonal_period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Holt-Winters Exponential Smoothing with automatic seasonal fallback."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        use_seasonal = len(series) >= seasonal_period * 2 and seasonal_period >= 2
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add" if use_seasonal else None,
            seasonal_periods=seasonal_period if use_seasonal else None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)
        preds = np.asarray(fit.forecast(steps), dtype=float)
        resid_std = float(np.std(fit.resid)) if len(fit.resid) > 1 else float(series.std())

    margin = 1.96 * resid_std * np.sqrt(np.linspace(1.0, 2.0, steps))
    preds = np.clip(preds, 0.0, None)
    lower = np.clip(preds - margin, 0.0, None)
    upper = preds + margin
    return preds, lower, upper


def _forecast_sarima(
    series: pd.Series, steps: int, seasonal_period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SARIMA (or ARIMA fallback for short series) with 95% prediction intervals."""
    # For weekly data (52), quarterly seasonal order (13) avoids a huge 52-lag state space
    # and keeps dashboard forecasting sub-2-second while capturing retail quarter cycles.
    sarima_period = 13 if seasonal_period == 52 else seasonal_period
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        use_seasonal = len(series) >= sarima_period * 2 and sarima_period >= 2
        seasonal_order = (1, 0, 1, sarima_period) if use_seasonal else (0, 0, 0, 0)
        try:
            model = SARIMAX(
                series,
                order=(1, 1, 1),
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
                simple_differencing=True,
            )
            fit = model.fit(disp=False, maxiter=50)
        except Exception:
            model = SARIMAX(
                series,
                order=(1, 1, 0),
                seasonal_order=(0, 0, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = model.fit(disp=False, maxiter=50)

        fc = fit.get_forecast(steps=steps)
        preds = np.asarray(fc.predicted_mean, dtype=float)
        conf = fc.conf_int(alpha=0.05)
        lower = np.asarray(conf.iloc[:, 0], dtype=float)
        upper = np.asarray(conf.iloc[:, 1], dtype=float)

    preds = np.clip(preds, 0.0, None)
    lower = np.clip(lower, 0.0, None)
    upper = np.maximum(upper, preds)
    return preds, lower, upper


def generate_sales_forecast(
    df: pd.DataFrame,
    horizon_days: int = 90,
    freq: str = "W",
) -> ForecastOutput:
    """
    Backtest Moving Average, Holt-Winters, and SARIMA, pick the most accurate
    model, and forecast the next `horizon_days` of sales.
    """
    series = _prepare_series(df, freq=freq)
    if len(series) < 8:
        raise ValueError("Not enough historical data points to run forecasting (need at least 8 periods).")

    seasonal_period = 52 if freq == "W" else 7
    steps = math.ceil(horizon_days / 7) if freq == "W" else horizon_days
    test_size = min(12 if freq == "W" else 30, max(4, len(series) // 5))

    train_series = series.iloc[:-test_size]
    test_series = series.iloc[-test_size:]

    model_runners = {
        "Moving Average": _forecast_moving_average,
        "Holt-Winters": _forecast_holt_winters,
        "SARIMA": _forecast_sarima,
    }

    # 1. Backtest on holdout window
    backtest_df = pd.DataFrame({"date": test_series.index, "actual": test_series.values})
    metrics_list: list[ModelMetrics] = []

    for name, fn in model_runners.items():
        try:
            bt_pred, _, _ = fn(train_series, test_size, seasonal_period)
        except Exception:
            bt_pred = np.full(test_size, float(train_series.mean()), dtype=float)

        backtest_df[name] = np.round(bt_pred, 2)
        mae, rmse, mape = _compute_metrics(test_series.values, bt_pred)
        metrics_list.append(ModelMetrics(model_name=name, mae=mae, rmse=rmse, mape=mape))

    # Pick lowest RMSE (tie-break by MAE)
    best_metric = min(metrics_list, key=lambda m: (m.rmse, m.mae))
    for m in metrics_list:
        if m.model_name == best_metric.model_name:
            m.is_best = True

    # 2. Fit on full history and forecast future horizon
    step_delta = pd.Timedelta(weeks=1) if freq == "W" else pd.Timedelta(days=1)
    future_dates = pd.date_range(start=series.index[-1] + step_delta, periods=steps, freq="W-SUN" if freq == "W" else "D")

    forecast_rows: dict[str, Any] = {"date": future_dates}
    for name, fn in model_runners.items():
        try:
            preds, lower, upper = fn(series, steps, seasonal_period)
        except Exception:
            fallback = float(series.iloc[-4:].mean())
            preds = np.full(steps, fallback)
            lower = np.clip(preds * 0.8, 0.0, None)
            upper = preds * 1.2
        forecast_rows[name] = np.round(preds, 2)
        if name == best_metric.model_name:
            forecast_rows["best_forecast"] = np.round(preds, 2)
            forecast_rows["lower_ci"] = np.round(lower, 2)
            forecast_rows["upper_ci"] = np.round(upper, 2)

    history_df = pd.DataFrame({"date": series.index, "actual": np.round(series.values, 2)})
    forecasts_df = pd.DataFrame(forecast_rows)

    return ForecastOutput(
        freq=freq,
        horizon_days=horizon_days,
        horizon_steps=steps,
        best_model=best_metric.model_name,
        history=history_df,
        backtest=backtest_df,
        forecasts=forecasts_df,
        metrics=metrics_list,
    )
