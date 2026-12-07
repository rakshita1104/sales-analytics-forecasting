"""Interactive Plotly charts for sales analytics, forecasting, and anomaly detection."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.analytics.forecasting import ForecastOutput


def plot_revenue_profit_trend(ts_df: pd.DataFrame) -> go.Figure:
    """Dual-axis time-series chart of Revenue and Profit."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=ts_df["date"],
            y=ts_df["sales"],
            name="Revenue ($)",
            marker_color="#2563EB",
            opacity=0.75,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ts_df["date"],
            y=ts_df["profit"],
            name="Profit ($)",
            mode="lines+markers",
            line=dict(color="#10B981", width=2.5),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Revenue & Profit Trend Over Time",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=50, b=20),
        height=380,
    )
    fig.update_yaxes(title_text="Revenue ($)", secondary_y=False)
    fig.update_yaxes(title_text="Profit ($)", secondary_y=True)
    return fig


def plot_dimension_bar(df: pd.DataFrame, dim_col: str, title: str) -> go.Figure:
    """Grouped horizontal bar chart comparing Revenue vs Profit across a dimension."""
    melted = df.melt(
        id_vars=[dim_col],
        value_vars=["revenue", "profit"],
        var_name="Metric",
        value_name="Amount ($)",
    )
    melted["Metric"] = melted["Metric"].str.title()
    fig = px.bar(
        melted,
        x="Amount ($)",
        y=dim_col,
        color="Metric",
        barmode="group",
        orientation="h",
        color_discrete_map={"Revenue": "#2563EB", "Profit": "#10B981"},
        title=title,
    )
    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        margin=dict(l=20, r=20, t=50, b=20),
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_forecast(forecast_out: ForecastOutput) -> go.Figure:
    """Plot historical sales alongside multi-model forecasts and 95% CI band."""
    hist = forecast_out.history.tail(60)
    fc = forecast_out.forecasts

    fig = go.Figure()

    # Historical actuals
    fig.add_trace(
        go.Scatter(
            x=hist["date"],
            y=hist["actual"],
            name="Historical Sales",
            mode="lines",
            line=dict(color="#1E293B", width=2.5),
        )
    )

    # 95% confidence band for best model
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc["date"], fc["date"][::-1]]),
            y=pd.concat([fc["upper_ci"], fc["lower_ci"][::-1]]),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name=f"{forecast_out.best_model} 95% CI",
        )
    )

    model_styles = {
        "Moving Average": dict(color="#F59E0B", dash="dot", width=2),
        "Holt-Winters": dict(color="#2563EB", dash="solid", width=2.5),
        "SARIMA": dict(color="#8B5CF6", dash="dash", width=2),
    }

    for model_name, style in model_styles.items():
        is_best = model_name == forecast_out.best_model
        fig.add_trace(
            go.Scatter(
                x=fc["date"],
                y=fc[model_name],
                name=f"{model_name} {'(Best)' if is_best else ''}".strip(),
                mode="lines+markers" if is_best else "lines",
                line=dict(
                    color=style["color"],
                    dash="solid" if is_best else style["dash"],
                    width=3.2 if is_best else style["width"],
                ),
            )
        )

    fig.update_layout(
        title=f"Sales Forecast ({forecast_out.horizon_days}-Day Horizon | Best Model: {forecast_out.best_model})",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
        height=430,
    )
    return fig


def plot_backtest_comparison(backtest_df: pd.DataFrame) -> go.Figure:
    """Compare actual holdout sales vs model backtest predictions."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=backtest_df["date"],
            y=backtest_df["actual"],
            name="Actual (Holdout)",
            mode="lines+markers",
            line=dict(color="#111827", width=2.5),
        )
    )
    for col, color in [("Moving Average", "#F59E0B"), ("Holt-Winters", "#2563EB"), ("SARIMA", "#8B5CF6")]:
        if col in backtest_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=backtest_df["date"],
                    y=backtest_df[col],
                    name=col,
                    mode="lines",
                    line=dict(color=color, width=2, dash="dot"),
                )
            )
    fig.update_layout(
        title="Holdout Backtest: Actual vs Statistical Models",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        hovermode="x unified",
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_anomalies(df: pd.DataFrame, anomalies_df: pd.DataFrame, freq: str = "W") -> go.Figure:
    """Overlay detected Z-score spikes and drops on top of the sales series."""
    rule = "W-SUN" if freq == "W" else "D"
    ts = (
        df.set_index("order_date")["sales"]
        .resample(rule)
        .sum()
        .asfreq(rule, fill_value=0.0)
        .reset_index()
        .rename(columns={"order_date": "date"})
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts["date"],
            y=ts["sales"],
            mode="lines",
            name="Sales",
            line=dict(color="#3B82F6", width=1.8),
        )
    )

    if not anomalies_df.empty:
        spikes = anomalies_df[anomalies_df["anomaly_type"] == "Spike"]
        drops = anomalies_df[anomalies_df["anomaly_type"] == "Drop"]
        if not spikes.empty:
            fig.add_trace(
                go.Scatter(
                    x=spikes["date"],
                    y=spikes["sales"],
                    mode="markers",
                    name="Spike Anomaly",
                    marker=dict(color="#10B981", size=10, symbol="triangle-up"),
                    text=[f"Z={z}" for z in spikes["z_score"]],
                )
            )
        if not drops.empty:
            fig.add_trace(
                go.Scatter(
                    x=drops["date"],
                    y=drops["sales"],
                    mode="markers",
                    name="Drop Anomaly",
                    marker=dict(color="#EF4444", size=10, symbol="triangle-down"),
                    text=[f"Z={z}" for z in drops["z_score"]],
                )
            )

    fig.update_layout(
        title="Z-Score Sales Anomaly Detection",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        hovermode="x unified",
        height=360,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_seasonality_decomposition(decomp_df: pd.DataFrame) -> go.Figure:
    """Plot observed, trend, and seasonal components from statsmodels decomposition."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("Observed Monthly Sales", "Underlying Trend", "Annual Seasonality Component"),
        vertical_spacing=0.08,
    )
    fig.add_trace(go.Scatter(x=decomp_df["date"], y=decomp_df["observed"], name="Observed", line=dict(color="#1E293B")), row=1, col=1)
    fig.add_trace(go.Scatter(x=decomp_df["date"], y=decomp_df["trend"], name="Trend", line=dict(color="#2563EB")), row=2, col=1)
    fig.add_trace(go.Scatter(x=decomp_df["date"], y=decomp_df["seasonal"], name="Seasonal", line=dict(color="#10B981")), row=3, col=1)
    fig.update_layout(height=500, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
    return fig
