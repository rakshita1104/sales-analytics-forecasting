"""Streamlit Dashboard: Retail Sales Analytics, Statistical Forecasting & Intelligent Insights."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics.forecasting import ForecastOutput, generate_sales_forecast
from src.analytics.kpis import (
    compute_kpis,
    get_dimension_breakdown,
    get_seasonality_profile,
    get_time_series,
    get_top_products,
)
from src.config import DB_PATH, RAW_CSV_PATH
from src.intelligence.exporter import export_excel_report, export_pdf_report
from src.intelligence.insights import (
    detect_sales_anomalies,
    generate_narrative_insights,
    generate_operational_alerts,
)
from src.pipeline.database import get_etl_history, load_sales_dataframe, run_sql_summary
from src.pipeline.etl import run_etl
from src.ui.charts import (
    plot_anomalies,
    plot_backtest_comparison,
    plot_dimension_bar,
    plot_forecast,
    plot_revenue_profit_trend,
    plot_seasonality_decomposition,
)

st.set_page_config(
    page_title="Retail Sales Analytics & Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _ensure_database_ready() -> None:
    """Initialize SQLite from the bundled Superstore CSV on first launch."""
    if not DB_PATH.exists() and RAW_CSV_PATH.exists():
        with st.spinner("Initializing SQLite database from Superstore dataset..."):
            run_etl(source=RAW_CSV_PATH, mode="replace")


@st.cache_data(ttl=300)
def _load_data_cached() -> pd.DataFrame:
    return load_sales_dataframe()


@st.cache_data(ttl=300)
def _run_forecast_cached(sales_ts: pd.DataFrame, horizon_days: int, freq: str) -> ForecastOutput:
    return generate_sales_forecast(sales_ts, horizon_days=horizon_days, freq=freq)


def _render_insight_card(severity: str, topic: str, title: str, message: str) -> None:
    if severity == "positive":
        st.success(f"**[{topic}] {title}** — {message}")
    elif severity == "warning":
        st.warning(f"**[{topic}] {title}** — {message}")
    elif severity == "critical":
        st.error(f"**[{topic}] {title}** — {message}")
    else:
        st.info(f"**[{topic}] {title}** — {message}")


def main() -> None:
    _ensure_database_ready()

    st.title("📊 Retail Sales Analytics, Forecasting & Insights")
    st.caption(
        "End-to-end Python Data Engineering + Statistical Forecasting (Moving Average, Holt-Winters, SARIMA) + Automated Intelligence"
    )

    full_df = _load_data_cached()
    if full_df.empty:
        st.error("No data found in SQLite. Upload a sales CSV in the sidebar or run `python run_pipeline.py`.")
        return

    # ---------------- Sidebar: Filters, Upload & Export ----------------
    with st.sidebar:
        st.header("🎛️ Filters")
        min_d = full_df["order_date"].min().date()
        max_d = full_df["order_date"].max().date()
        date_range = st.date_input("Order Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

        all_regions = sorted(full_df["region"].unique().tolist())
        all_categories = sorted(full_df["category"].unique().tolist())
        all_segments = sorted(full_df["segment"].unique().tolist())

        sel_regions = st.multiselect("Region", options=all_regions, default=all_regions)
        sel_categories = st.multiselect("Category", options=all_categories, default=all_categories)
        sel_segments = st.multiselect("Segment", options=all_segments, default=all_segments)

        st.divider()
        st.header("📈 Forecast Settings")
        horizon_days = st.selectbox("Forecast Horizon", options=[30, 60, 90], index=2, format_func=lambda x: f"Next {x} Days")
        freq_choice = st.radio("Time Granularity", options=["Weekly (Recommended)", "Daily"], index=0)
        fc_freq = "W" if freq_choice.startswith("Weekly") else "D"

        st.divider()
        st.header("📤 Upload Sales CSV")
        uploaded_file = st.file_uploader("Upload CSV (Superstore or sales schema)", type=["csv"])
        upload_mode = st.radio("Ingestion Mode", options=["replace", "append"], horizontal=True)
        if uploaded_file is not None and st.button("Run ETL & Load to SQLite", use_container_width=True):
            try:
                result = run_etl(source=uploaded_file, source_name=uploaded_file.name, mode=upload_mode)
                st.cache_data.clear()
                st.success(f"Loaded {result.cleaned_rows:,} clean rows ({result.dropped_rows} dropped).")
                st.rerun()
            except Exception as exc:
                st.error(f"ETL failed: {exc}")

        if st.button("Reset to Default Superstore Dataset", use_container_width=True):
            run_etl(source=RAW_CSV_PATH, mode="replace")
            st.cache_data.clear()
            st.rerun()

    # Apply filters in memory (matching SQL schema columns)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_dt, end_dt = pd.Timestamp(min_d), pd.Timestamp(max_d)

    filtered_df = full_df[
        (full_df["order_date"] >= start_dt)
        & (full_df["order_date"] <= end_dt)
        & (full_df["region"].isin(sel_regions))
        & (full_df["category"].isin(sel_categories))
        & (full_df["segment"].isin(sel_segments))
    ].copy()

    if filtered_df.empty:
        st.warning("No records match the current filter selection. Broaden your filters in the sidebar.")
        return

    # Core analytics computations
    kpis = compute_kpis(filtered_df)
    regional_df = get_dimension_breakdown(filtered_df, "region")
    category_df = get_dimension_breakdown(filtered_df, "category")
    subcat_df = get_dimension_breakdown(filtered_df, "sub_category")
    top_products_df = get_top_products(filtered_df, top_n=12, sort_by="sales")
    insights = generate_narrative_insights(filtered_df)
    alerts = generate_operational_alerts(filtered_df)
    anomalies_df = detect_sales_anomalies(filtered_df, freq=fc_freq)

    forecast_out: ForecastOutput | None = None
    forecast_error: str | None = None
    try:
        forecast_input = filtered_df.groupby("order_date", as_index=False)["sales"].sum()
        forecast_out = _run_forecast_cached(forecast_input, horizon_days=horizon_days, freq=fc_freq)
    except Exception as exc:
        forecast_error = str(exc)

    # Sidebar Export buttons (computed from live filtered state)
    with st.sidebar:
        st.divider()
        st.header("📥 Export Executive Reports")
        excel_bytes = export_excel_report(
            kpis=kpis,
            regional_df=regional_df,
            category_df=category_df,
            top_products_df=top_products_df,
            forecast_out=forecast_out,
            insights=insights,
            alerts=alerts,
        )
        pdf_bytes = export_pdf_report(
            kpis=kpis,
            regional_df=regional_df,
            forecast_out=forecast_out,
            insights=insights,
            alerts=alerts,
            date_label=f"{start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}",
        )
        st.download_button(
            "Download Excel Report (.xlsx)",
            data=excel_bytes,
            file_name="sales_executive_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        st.download_button(
            "Download PDF Summary (.pdf)",
            data=pdf_bytes,
            file_name="sales_executive_summary.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    # ---------------- Main Tabs ----------------
    tab_overview, tab_forecast, tab_insights, tab_seasonality = st.tabs(
        [
            "📌 Executive Overview",
            "🔮 Sales Forecasting",
            "🧠 Intelligent Insights & Alerts",
            "📅 Seasonality & Data Pipeline",
        ]
    )

    with tab_overview:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Total Revenue",
            f"${kpis.total_revenue:,.0f}",
            delta=f"{kpis.revenue_mom_pct:+.1f}% MoM" if kpis.revenue_mom_pct is not None else None,
        )
        c2.metric(
            "Total Profit",
            f"${kpis.total_profit:,.0f}",
            delta=f"{kpis.profit_mom_pct:+.1f}% MoM" if kpis.profit_mom_pct is not None else None,
        )
        c3.metric("Profit Margin", f"{kpis.profit_margin_pct:.2f}%")
        c4.metric("Total Orders", f"{kpis.total_orders:,}", delta=f"AOV ${kpis.avg_order_value:,.0f}")
        c5.metric("Return Rate", f"{kpis.return_rate_pct:.2f}%", delta=f"Avg Disc {kpis.avg_discount_pct:.1f}%", delta_color="off")

        monthly_ts = get_time_series(filtered_df, freq="ME")
        st.plotly_chart(plot_revenue_profit_trend(monthly_ts), use_container_width=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.plotly_chart(
                plot_dimension_bar(regional_df, "region", "Revenue vs Profit by Region"),
                use_container_width=True,
            )
        with col_right:
            st.plotly_chart(
                plot_dimension_bar(category_df, "category", "Revenue vs Profit by Category"),
                use_container_width=True,
            )

        st.subheader("Top Performing Products & Sub-Category Profitability")
        col_prod, col_sub = st.columns([3, 2])
        with col_prod:
            st.dataframe(top_products_df, use_container_width=True, hide_index=True)
        with col_sub:
            fig_sub = px.bar(
                subcat_df.sort_values("profit"),
                x="profit",
                y="sub_category",
                color="profit",
                color_continuous_scale="RdYlGn",
                orientation="h",
                title="Profit by Sub-Category",
            )
            fig_sub.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10), showlegend=False)
            st.plotly_chart(fig_sub, use_container_width=True)

    with tab_forecast:
        if forecast_error or forecast_out is None:
            st.warning(f"Cannot compute forecast for the current filter window: {forecast_error}")
        else:
            projected_total = float(forecast_out.forecasts["best_forecast"].sum())
            best_m = next(m for m in forecast_out.metrics if m.is_best)

            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.metric("Best Statistical Model", forecast_out.best_model)
            fc2.metric(f"Projected Sales ({horizon_days}d)", f"${projected_total:,.0f}")
            fc3.metric("Holdout RMSE", f"${best_m.rmse:,.0f}")
            fc4.metric("Holdout MAPE", f"{best_m.mape:.2f}%")

            st.plotly_chart(plot_forecast(forecast_out), use_container_width=True)

            col_m, col_bt = st.columns([2, 3])
            with col_m:
                st.subheader("Model Accuracy Comparison")
                metrics_df = pd.DataFrame(
                    [
                        {
                            "Model": m.model_name,
                            "MAE ($)": m.mae,
                            "RMSE ($)": m.rmse,
                            "MAPE (%)": m.mape,
                            "Winner": "🏆 Best" if m.is_best else "",
                        }
                        for m in forecast_out.metrics
                    ]
                )
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                st.caption("Models evaluated on a chronological holdout window using MAE, RMSE, and MAPE.")
            with col_bt:
                st.plotly_chart(plot_backtest_comparison(forecast_out.backtest), use_container_width=True)

            with st.expander("View Future Forecast Table"):
                disp_fc = forecast_out.forecasts.copy()
                disp_fc["date"] = pd.to_datetime(disp_fc["date"]).dt.strftime("%Y-%m-%d")
                st.dataframe(disp_fc, use_container_width=True, hide_index=True)

    with tab_insights:
        col_in, col_al = st.columns(2)
        with col_in:
            st.subheader("Automated Business Insights")
            for item in insights:
                _render_insight_card(item.severity, item.topic, item.title, item.message)

        with col_al:
            st.subheader("Operational & Inventory Alerts")
            if not alerts:
                st.success("No critical demand-surge, margin-erosion, or return-rate alerts triggered.")
            else:
                for alert in alerts:
                    _render_insight_card(alert.severity, alert.topic, alert.title, alert.message)

        st.divider()
        st.subheader("Z-Score Anomaly Detection")
        st.plotly_chart(plot_anomalies(filtered_df, anomalies_df, freq=fc_freq), use_container_width=True)
        if not anomalies_df.empty:
            disp_anom = anomalies_df.copy()
            disp_anom["date"] = pd.to_datetime(disp_anom["date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(disp_anom, use_container_width=True, hide_index=True)
        else:
            st.info("No statistical anomalies (|Z| >= 2.0) detected in the selected window.")

    with tab_seasonality:
        seasonality = get_seasonality_profile(filtered_df)
        s1, s2 = st.columns(2)
        with s1:
            fig_m = px.bar(
                seasonality["monthly_avg"],
                x="month_name",
                y="avg_monthly_sales",
                title="Average Monthly Sales Seasonality",
                color="avg_monthly_sales",
                color_continuous_scale="Blues",
            )
            fig_m.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_m, use_container_width=True)
        with s2:
            fig_d = px.bar(
                seasonality["dow_avg"],
                x="day_of_week",
                y="total_sales",
                title="Sales Volume by Day of Week",
                color="orders",
                color_continuous_scale="Teal",
            )
            fig_d.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_d, use_container_width=True)

        if seasonality["decomposition"] is not None:
            st.subheader("Classical Time-Series Decomposition (Statsmodels)")
            st.plotly_chart(
                plot_seasonality_decomposition(seasonality["decomposition"]),
                use_container_width=True,
            )
        else:
            st.info("Select at least 24 months of data to display full seasonal decomposition.")

        st.divider()
        st.subheader("SQL Warehouse Aggregations & ETL Pipeline Logs")
        sql_tabs = st.tabs(["SQL: By Region & Manager", "SQL: By Category", "ETL Run History"])
        sql_summaries = run_sql_summary()
        with sql_tabs[0]:
            st.dataframe(sql_summaries["by_region"], use_container_width=True, hide_index=True)
        with sql_tabs[1]:
            st.dataframe(sql_summaries["by_category"], use_container_width=True, hide_index=True)
        with sql_tabs[2]:
            st.dataframe(get_etl_history(), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
