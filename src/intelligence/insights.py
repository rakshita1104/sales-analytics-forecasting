"""Automated business insights, z-score anomaly detection, and operational alerts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    ANOMALY_Z_THRESHOLD,
    HIGH_DISCOUNT_THRESHOLD,
    LOW_MARGIN_THRESHOLD,
    SURGE_GROWTH_THRESHOLD,
)


@dataclass
class InsightItem:
    """Human-readable automated business insight or operational alert."""

    severity: str  # "positive" | "warning" | "critical" | "info"
    topic: str
    title: str
    message: str


def detect_sales_anomalies(
    df: pd.DataFrame,
    freq: str = "W",
    z_threshold: float = ANOMALY_Z_THRESHOLD,
) -> pd.DataFrame:
    """Detect statistically unusual sales spikes and drops using Z-scores."""
    if df.empty:
        return pd.DataFrame(columns=["date", "sales", "expected_mean", "z_score", "anomaly_type"])

    rule = "W-SUN" if freq == "W" else "D"
    ts = (
        df.set_index("order_date")["sales"]
        .resample(rule)
        .sum()
        .asfreq(rule, fill_value=0.0)
        .reset_index()
        .rename(columns={"order_date": "date"})
    )

    mean_val = float(ts["sales"].mean())
    std_val = float(ts["sales"].std(ddof=0))
    if std_val <= 1e-6:
        ts["z_score"] = 0.0
        return ts.iloc[0:0]

    ts["expected_mean"] = round(mean_val, 2)
    ts["z_score"] = ((ts["sales"] - mean_val) / std_val).round(2)
    ts["sales"] = ts["sales"].round(2)
    ts["anomaly_type"] = np.where(ts["z_score"] >= 0, "Spike", "Drop")

    anomalies = ts.loc[ts["z_score"].abs() >= z_threshold].sort_values("date", ascending=False)
    return anomalies.reset_index(drop=True)


def generate_narrative_insights(df: pd.DataFrame) -> list[InsightItem]:
    """Generate automated natural-language insights from trends, regions, and categories."""
    if df.empty:
        return [InsightItem("info", "Data", "No Data", "Upload or load sales data to generate insights.")]

    insights: list[InsightItem] = []

    # 1. Overall Month-over-Month revenue shift
    monthly = (
        df.assign(month=df["order_date"].dt.to_period("M"))
        .groupby("month")["sales"]
        .sum()
        .sort_index()
    )
    if len(monthly) >= 2:
        curr_m, prev_m = monthly.index[-1], monthly.index[-2]
        curr_v, prev_v = float(monthly.iloc[-1]), float(monthly.iloc[-2])
        if prev_v > 0:
            pct = ((curr_v - prev_v) / prev_v) * 100.0
            direction = "grew" if pct >= 0 else "dropped"
            sev = "positive" if pct >= 5 else ("warning" if pct <= -10 else "info")
            insights.append(
                InsightItem(
                    severity=sev,
                    topic="Overall Trend",
                    title=f"Monthly Revenue {direction.title()} ({pct:+.1f}%)",
                    message=(
                        f"Total sales in {curr_m} {direction} {abs(pct):.1f}% vs {prev_m} "
                        f"(${curr_v:,.0f} vs ${prev_v:,.0f})."
                    ),
                )
            )

        # 2. Regional Month-over-Month movers
        reg_monthly = (
            df.assign(month=df["order_date"].dt.to_period("M"))
            .groupby(["region", "month"])["sales"]
            .sum()
            .unstack(fill_value=0.0)
        )
        if curr_m in reg_monthly.columns and prev_m in reg_monthly.columns:
            biggest_drop = None
            biggest_gain = None
            for region, row in reg_monthly.iterrows():
                p_val, c_val = float(row[prev_m]), float(row[curr_m])
                if p_val > 0:
                    change = ((c_val - p_val) / p_val) * 100.0
                    if biggest_drop is None or change < biggest_drop[1]:
                        biggest_drop = (region, change, c_val, p_val)
                    if biggest_gain is None or change > biggest_gain[1]:
                        biggest_gain = (region, change, c_val, p_val)

            if biggest_drop and biggest_drop[1] <= -5.0:
                reg, chg, cv, pv = biggest_drop
                insights.append(
                    InsightItem(
                        severity="warning" if chg > -25 else "critical",
                        topic="Regional Trend",
                        title=f"{reg} Region Sales Dropped {abs(chg):.1f}%",
                        message=(
                            f"Sales in the {reg} region dropped {abs(chg):.1f}% vs last month "
                            f"(${cv:,.0f} vs ${pv:,.0f})."
                        ),
                    )
                )
            if biggest_gain and biggest_gain[1] >= 5.0:
                reg, chg, cv, pv = biggest_gain
                insights.append(
                    InsightItem(
                        severity="positive",
                        topic="Regional Growth",
                        title=f"{reg} Region Up {chg:.1f}%",
                        message=(
                            f"{reg} led regional momentum with {chg:.1f}% growth vs {prev_m} "
                            f"(${cv:,.0f} vs ${pv:,.0f})."
                        ),
                    )
                )

    # 3. Top & weakest profit category
    cat_summary = (
        df.groupby("category", as_index=False)
        .agg(sales=("sales", "sum"), profit=("profit", "sum"))
    )
    if not cat_summary.empty:
        cat_summary["margin"] = np.where(
            cat_summary["sales"] > 0, (cat_summary["profit"] / cat_summary["sales"]) * 100.0, 0.0
        )
        best_cat = cat_summary.sort_values("profit", ascending=False).iloc[0]
        weak_cat = cat_summary.sort_values("margin", ascending=True).iloc[0]
        insights.append(
            InsightItem(
                severity="positive",
                topic="Category Leader",
                title=f"{best_cat['category']} Drives Highest Profit",
                message=(
                    f"{best_cat['category']} generated ${best_cat['profit']:,.0f} profit "
                    f"at a {best_cat['margin']:.1f}% margin."
                ),
            )
        )
        if weak_cat["margin"] < 8.0:
            insights.append(
                InsightItem(
                    severity="warning",
                    topic="Margin Pressure",
                    title=f"Low Margin in {weak_cat['category']} ({weak_cat['margin']:.1f}%)",
                    message=(
                        f"{weak_cat['category']} has the lowest profit margin ({weak_cat['margin']:.1f}%) "
                        f"on ${weak_cat['sales']:,.0f} sales -- review discounting."
                    ),
                )
            )

    # 4. Peak seasonality month
    month_totals = (
        df.assign(month_name=df["order_date"].dt.strftime("%b"), month_num=df["order_date"].dt.month)
        .groupby(["month_num", "month_name"], as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )
    if not month_totals.empty:
        peak = month_totals.iloc[0]
        insights.append(
            InsightItem(
                severity="info",
                topic="Seasonality",
                title=f"Peak Seasonal Demand in {peak['month_name']}",
                message=(
                    f"Historically, {peak['month_name']} is the strongest revenue month "
                    f"(${peak['sales']:,.0f} cumulative sales)."
                ),
            )
        )

    return insights


def generate_operational_alerts(df: pd.DataFrame) -> list[InsightItem]:
    """Produce actionable demand-surge, margin-erosion, and return-rate alerts."""
    if df.empty:
        return []

    alerts: list[InsightItem] = []
    max_date = df["order_date"].max()

    # 1. High-demand / low-stock risk alerts (recent 60 days vs historical 60-day baseline)
    recent_cutoff = max_date - pd.Timedelta(days=60)
    prior_df = df[df["order_date"] < recent_cutoff]
    recent_df = df[df["order_date"] >= recent_cutoff]

    if not prior_df.empty and not recent_df.empty:
        total_prior_days = max(1, (recent_cutoff - prior_df["order_date"].min()).days)
        prior_rate = (
            prior_df.groupby("sub_category")["quantity"].sum() / (total_prior_days / 60.0)
        )
        recent_qty = recent_df.groupby("sub_category")["quantity"].sum()
        velocity = pd.DataFrame({"recent_60d": recent_qty, "baseline_60d": prior_rate}).dropna()
        velocity = velocity[velocity["baseline_60d"] >= 10]
        velocity["surge_pct"] = (
            (velocity["recent_60d"] - velocity["baseline_60d"]) / velocity["baseline_60d"]
        )
        surges = velocity[velocity["surge_pct"] >= SURGE_GROWTH_THRESHOLD].sort_values(
            "surge_pct", ascending=False
        )
        for sub_cat, row in surges.head(3).iterrows():
            alerts.append(
                InsightItem(
                    severity="warning",
                    topic="High-Demand Alert",
                    title=f"Restock Watch: {sub_cat} (+{row['surge_pct'] * 100:.0f}% Demand)",
                    message=(
                        f"{sub_cat} sold {int(row['recent_60d'])} units in the last 60 days vs "
                        f"{row['baseline_60d']:.0f} historical 60-day average -- potential stockout risk."
                    ),
                )
            )

    # 2. Discount / Margin erosion alerts by sub-category
    sub_perf = (
        df.groupby("sub_category", as_index=False)
        .agg(
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            avg_discount=("discount", "mean"),
        )
    )
    sub_perf["margin"] = np.where(sub_perf["sales"] > 0, sub_perf["profit"] / sub_perf["sales"], 0.0)
    risky = sub_perf[
        (sub_perf["profit"] < 0)
        | ((sub_perf["avg_discount"] >= HIGH_DISCOUNT_THRESHOLD) & (sub_perf["margin"] < LOW_MARGIN_THRESHOLD))
    ].sort_values("profit", ascending=True)

    for _, row in risky.head(3).iterrows():
        sev = "critical" if row["profit"] < 0 else "warning"
        alerts.append(
            InsightItem(
                severity=sev,
                topic="Discount & Margin Alert",
                title=f"Loss/Low Margin: {row['sub_category']} (${row['profit']:,.0f})",
                message=(
                    f"{row['sub_category']} recorded ${row['profit']:,.0f} profit "
                    f"({row['margin'] * 100:.1f}% margin) with {row['avg_discount'] * 100:.1f}% avg discount."
                ),
            )
        )

    # 3. High return-rate regional alert
    if "is_returned" in df.columns and df["is_returned"].sum() > 0:
        avg_ret = float(df["is_returned"].mean())
        reg_ret = df.groupby("region", as_index=False)["is_returned"].mean()
        for _, row in reg_ret.iterrows():
            if row["is_returned"] >= max(0.10, avg_ret * 1.4):
                alerts.append(
                    InsightItem(
                        severity="warning",
                        topic="Return-Rate Alert",
                        title=f"Elevated Returns in {row['region']} ({row['is_returned'] * 100:.1f}%)",
                        message=(
                            f"{row['region']} region return rate is {row['is_returned'] * 100:.1f}% "
                            f"vs {avg_ret * 100:.1f}% overall average."
                        ),
                    )
                )

    return alerts
