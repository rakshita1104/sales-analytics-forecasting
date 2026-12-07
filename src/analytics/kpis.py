"""Executive KPI calculations, trend breakdowns, and seasonal decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


@dataclass
class KPISummary:
    """Top-level business performance indicators."""

    total_revenue: float
    total_profit: float
    profit_margin_pct: float
    total_orders: int
    total_units: int
    avg_order_value: float
    avg_discount_pct: float
    return_rate_pct: float
    revenue_mom_pct: float | None
    profit_mom_pct: float | None
    revenue_yoy_pct: float | None


def compute_kpis(df: pd.DataFrame) -> KPISummary:
    """Compute core revenue, profit, order, and growth KPIs from filtered orders."""
    if df.empty:
        return KPISummary(0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, None, None, None)

    total_revenue = float(df["sales"].sum())
    total_profit = float(df["profit"].sum())
    profit_margin_pct = (total_profit / total_revenue * 100.0) if total_revenue else 0.0
    total_orders = int(df["order_id"].nunique())
    total_units = int(df["quantity"].sum())
    avg_order_value = (total_revenue / total_orders) if total_orders else 0.0
    avg_discount_pct = float(df["discount"].mean() * 100.0)
    return_rate_pct = float(df["is_returned"].mean() * 100.0) if "is_returned" in df.columns else 0.0

    # Month-over-Month (latest complete/available month vs prior month) and YoY
    monthly = (
        df.assign(month=df["order_date"].dt.to_period("M"))
        .groupby("month", as_index=True)[["sales", "profit"]]
        .sum()
        .sort_index()
    )

    rev_mom = None
    prof_mom = None
    rev_yoy = None

    if len(monthly) >= 2:
        curr_rev, prev_rev = float(monthly["sales"].iloc[-1]), float(monthly["sales"].iloc[-2])
        curr_prof, prev_prof = float(monthly["profit"].iloc[-1]), float(monthly["profit"].iloc[-2])
        if prev_rev != 0:
            rev_mom = ((curr_rev - prev_rev) / abs(prev_rev)) * 100.0
        if prev_prof != 0:
            prof_mom = ((curr_prof - prev_prof) / abs(prev_prof)) * 100.0

    if len(monthly) >= 13:
        curr_rev = float(monthly["sales"].iloc[-1])
        yoy_rev = float(monthly["sales"].iloc[-13])
        if yoy_rev != 0:
            rev_yoy = ((curr_rev - yoy_rev) / abs(yoy_rev)) * 100.0

    return KPISummary(
        total_revenue=round(total_revenue, 2),
        total_profit=round(total_profit, 2),
        profit_margin_pct=round(profit_margin_pct, 2),
        total_orders=total_orders,
        total_units=total_units,
        avg_order_value=round(avg_order_value, 2),
        avg_discount_pct=round(avg_discount_pct, 2),
        return_rate_pct=round(return_rate_pct, 2),
        revenue_mom_pct=round(rev_mom, 2) if rev_mom is not None else None,
        profit_mom_pct=round(prof_mom, 2) if prof_mom is not None else None,
        revenue_yoy_pct=round(rev_yoy, 2) if rev_yoy is not None else None,
    )


def get_time_series(df: pd.DataFrame, freq: str = "ME") -> pd.DataFrame:
    """Aggregate sales, profit, orders, and units by day ('D'), week ('W'), or month ('ME')."""
    if df.empty:
        return pd.DataFrame(columns=["date", "sales", "profit", "orders", "quantity", "margin_pct"])

    ts = (
        df.set_index("order_date")
        .resample(freq)
        .agg(
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "nunique"),
            quantity=("quantity", "sum"),
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
    )
    ts["margin_pct"] = np.where(ts["sales"] > 0, (ts["profit"] / ts["sales"]) * 100.0, 0.0).round(2)
    return ts


def get_dimension_breakdown(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Compute revenue, profit, margin, orders, units, and return rate grouped by a dimension."""
    if df.empty or column not in df.columns:
        return pd.DataFrame()

    agg = (
        df.groupby(column, as_index=False)
        .agg(
            revenue=("sales", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "nunique"),
            units=("quantity", "sum"),
            avg_discount_pct=("discount", lambda s: s.mean() * 100.0),
            return_rate_pct=("is_returned", lambda s: s.mean() * 100.0),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    agg["margin_pct"] = np.where(agg["revenue"] > 0, (agg["profit"] / agg["revenue"]) * 100.0, 0.0)
    for col in ("revenue", "profit", "avg_discount_pct", "return_rate_pct", "margin_pct"):
        agg[col] = agg[col].round(2)
    return agg


def get_top_products(df: pd.DataFrame, top_n: int = 10, sort_by: str = "sales") -> pd.DataFrame:
    """Return top N products ranked by revenue or profit."""
    if df.empty:
        return pd.DataFrame()

    grouped = (
        df.groupby(["product_name", "category", "sub_category"], as_index=False)
        .agg(
            revenue=("sales", "sum"),
            profit=("profit", "sum"),
            units=("quantity", "sum"),
            orders=("order_id", "nunique"),
            avg_discount_pct=("discount", lambda s: s.mean() * 100.0),
        )
    )
    grouped["margin_pct"] = np.where(grouped["revenue"] > 0, grouped["profit"] / grouped["revenue"] * 100.0, 0.0)
    target_col = "profit" if sort_by == "profit" else "revenue"
    grouped = grouped.sort_values(target_col, ascending=False).head(top_n).reset_index(drop=True)
    for col in ("revenue", "profit", "avg_discount_pct", "margin_pct"):
        grouped[col] = grouped[col].round(2)
    return grouped


def get_seasonality_profile(df: pd.DataFrame) -> dict[str, Any]:
    """Compute monthly seasonal pattern, day-of-week pattern, and statsmodels decomposition."""
    if df.empty:
        return {"monthly_avg": pd.DataFrame(), "dow_avg": pd.DataFrame(), "decomposition": None}

    work = df.copy()
    work["month_num"] = work["order_date"].dt.month
    work["month_name"] = work["order_date"].dt.strftime("%b")
    work["year"] = work["order_date"].dt.year

    # Average monthly revenue across years
    monthly_totals = work.groupby(["year", "month_num", "month_name"], as_index=False)["sales"].sum()
    monthly_avg = (
        monthly_totals.groupby(["month_num", "month_name"], as_index=False)["sales"]
        .mean()
        .sort_values("month_num")
        .rename(columns={"sales": "avg_monthly_sales"})
    )
    monthly_avg["avg_monthly_sales"] = monthly_avg["avg_monthly_sales"].round(2)

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_avg = (
        work.groupby("day_of_week", as_index=False)
        .agg(total_sales=("sales", "sum"), avg_order_sales=("sales", "mean"), orders=("order_id", "nunique"))
    )
    dow_avg["day_of_week"] = pd.Categorical(dow_avg["day_of_week"], categories=dow_order, ordered=True)
    dow_avg = dow_avg.sort_values("day_of_week").reset_index(drop=True)

    # Statsmodels classical decomposition on monthly series when >= 24 months are available
    decomp_df = None
    monthly_ts = (
        work.set_index("order_date")["sales"]
        .resample("ME")
        .sum()
        .asfreq("ME", fill_value=0.0)
    )
    if len(monthly_ts) >= 24:
        decomp = seasonal_decompose(monthly_ts, model="additive", period=12)
        decomp_df = pd.DataFrame(
            {
                "date": monthly_ts.index,
                "observed": decomp.observed.values,
                "trend": decomp.trend.values,
                "seasonal": decomp.seasonal.values,
                "residual": decomp.resid.values,
            }
        )

    return {
        "monthly_avg": monthly_avg,
        "dow_avg": dow_avg,
        "decomposition": decomp_df,
    }
