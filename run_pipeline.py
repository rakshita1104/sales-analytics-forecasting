"""Automated Data Pipeline Runner (one-shot or scheduled ingestion + analytics export)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import schedule

from src.analytics.forecasting import generate_sales_forecast
from src.analytics.kpis import compute_kpis, get_dimension_breakdown, get_top_products
from src.config import EXPORTS_DIR, RAW_CSV_PATH
from src.intelligence.exporter import export_excel_report, export_pdf_report
from src.intelligence.insights import generate_narrative_insights, generate_operational_alerts
from src.pipeline.database import load_sales_dataframe
from src.pipeline.etl import run_etl


def execute_full_job(csv_path: Path, export_reports: bool = True) -> None:
    """Run ETL -> Load SQLite -> Run Forecasting -> Export Excel & PDF snapshots."""
    print(f"[Pipeline] Starting ETL from {csv_path}...")
    etl_res = run_etl(source=csv_path, mode="replace")
    print(
        f"[Pipeline] ETL {etl_res.status}: {etl_res.cleaned_rows} clean rows loaded "
        f"({etl_res.dropped_rows} dropped, {etl_res.duplicates_removed} duplicates removed)."
    )

    df = load_sales_dataframe()
    kpis = compute_kpis(df)
    print(
        f"[Analytics] Revenue=${kpis.total_revenue:,.2f}, Profit=${kpis.total_profit:,.2f}, "
        f"Margin={kpis.profit_margin_pct:.2f}%, Orders={kpis.total_orders:,}"
    )

    fc = generate_sales_forecast(df, horizon_days=90, freq="W")
    print(f"[Forecast] Best statistical model: {fc.best_model} (90-day projected=${fc.forecasts['best_forecast'].sum():,.2f})")

    if export_reports:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        regional_df = get_dimension_breakdown(df, "region")
        category_df = get_dimension_breakdown(df, "category")
        top_products_df = get_top_products(df, top_n=12)
        insights = generate_narrative_insights(df)
        alerts = generate_operational_alerts(df)

        xlsx_bytes = export_excel_report(
            kpis, regional_df, category_df, top_products_df, fc, insights, alerts
        )
        pdf_bytes = export_pdf_report(
            kpis, regional_df, fc, insights, alerts, date_label=f"{etl_res.date_min} to {etl_res.date_max}"
        )

        xlsx_path = EXPORTS_DIR / "latest_sales_report.xlsx"
        pdf_path = EXPORTS_DIR / "latest_sales_summary.pdf"
        xlsx_path.write_bytes(xlsx_bytes)
        pdf_path.write_bytes(pdf_bytes)
        print(f"[Export] Saved {xlsx_path} and {pdf_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Retail Sales ETL & Forecasting Pipeline")
    parser.add_argument("--csv", type=Path, default=RAW_CSV_PATH, help="Path to source sales CSV")
    parser.add_argument("--no-export", action="store_true", help="Skip generating Excel/PDF report snapshots")
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Keep running and execute the pipeline automatically at a fixed interval",
    )
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=60,
        help="Interval in minutes when --schedule is enabled (default: 60)",
    )
    args = parser.parse_args()

    execute_full_job(args.csv, export_reports=not args.no_export)

    if args.schedule:
        print(f"[Scheduler] Scheduled automated pipeline every {args.interval_minutes} minute(s). Press Ctrl+C to stop.")
        schedule.every(args.interval_minutes).minutes.do(
            execute_full_job, csv_path=args.csv, export_reports=not args.no_export
        )
        while True:
            schedule.run_pending()
            time.sleep(10)


if __name__ == "__main__":
    main()
