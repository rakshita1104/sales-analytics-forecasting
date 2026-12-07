"""Tests for Person 2's KPI calculations, seasonality, and statistical forecasting."""

import numpy as np
import pandas as pd

from src.analytics.forecasting import generate_sales_forecast
from src.analytics.kpis import compute_kpis, get_dimension_breakdown, get_seasonality_profile, get_top_products


def _make_sample_orders(weeks: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2020-01-05", periods=weeks, freq="W-SUN")
    rng = np.random.default_rng(42)
    seasonal = 1000 + 250 * np.sin(2 * np.pi * np.arange(weeks) / 52.0)
    sales = seasonal + rng.normal(0, 50, size=weeks)
    return pd.DataFrame(
        {
            "order_id": [f"ORD-{i:04d}" for i in range(weeks)],
            "order_date": dates,
            "region": np.where(np.arange(weeks) % 2 == 0, "West", "East"),
            "category": np.where(np.arange(weeks) % 3 == 0, "Technology", "Furniture"),
            "sub_category": "Phones",
            "product_name": [f"Product {i % 5}" for i in range(weeks)],
            "sales": np.round(sales, 2),
            "profit": np.round(sales * 0.15, 2),
            "quantity": 3,
            "discount": 0.1,
            "day_of_week": dates.day_name(),
            "is_returned": 0,
        }
    )


def test_kpis_and_breakdowns() -> None:
    df = _make_sample_orders(60)
    kpis = compute_kpis(df)
    assert kpis.total_orders == 60
    assert kpis.total_revenue > 0
    assert abs(kpis.profit_margin_pct - 15.0) < 0.1

    reg = get_dimension_breakdown(df, "region")
    assert set(reg["region"]) == {"West", "East"}

    top_p = get_top_products(df, top_n=3)
    assert len(top_p) == 3

    seas = get_seasonality_profile(df)
    assert not seas["monthly_avg"].empty


def test_statistical_forecast_models_and_metrics() -> None:
    df = _make_sample_orders(120)
    fc = generate_sales_forecast(df, horizon_days=90, freq="W")

    assert fc.horizon_steps == 13
    assert len(fc.forecasts) == 13
    assert len(fc.metrics) == 3
    assert sum(1 for m in fc.metrics if m.is_best) == 1
    assert fc.best_model in {"Moving Average", "Holt-Winters", "SARIMA"}
    assert (fc.forecasts["best_forecast"] >= 0).all()
    assert (fc.forecasts["upper_ci"] >= fc.forecasts["lower_ci"]).all()
