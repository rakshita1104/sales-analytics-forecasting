"""Tests for Person 3's intelligence engine and Excel/PDF exporters."""

import numpy as np
import pandas as pd

from src.analytics.forecasting import generate_sales_forecast
from src.analytics.kpis import compute_kpis, get_dimension_breakdown, get_top_products
from src.intelligence.exporter import export_excel_report, export_pdf_report
from src.intelligence.insights import (
    detect_sales_anomalies,
    generate_narrative_insights,
    generate_operational_alerts,
)


def _make_alert_orders() -> pd.DataFrame:
    dates = pd.date_range("2022-01-02", periods=60, freq="W-SUN")
    sales = np.full(60, 500.0)
    sales[-2] = 5000.0  # clear spike anomaly
    return pd.DataFrame(
        {
            "order_id": [f"ORD-{i:04d}" for i in range(60)],
            "order_date": dates,
            "region": ["West" if i % 2 == 0 else "South" for i in range(60)],
            "category": ["Furniture" if i % 2 == 0 else "Technology" for i in range(60)],
            "sub_category": ["Tables" if i % 2 == 0 else "Phones" for i in range(60)],
            "product_name": ["Oak Table" if i % 2 == 0 else "Smart Phone" for i in range(60)],
            "sales": sales,
            "profit": [-50.0 if i % 2 == 0 else 150.0 for i in range(60)],
            "quantity": [10 if i >= 50 and i % 2 == 1 else 2 for i in range(60)],
            "discount": [0.35 if i % 2 == 0 else 0.05 for i in range(60)],
            "is_returned": [1 if i % 4 == 0 else 0 for i in range(60)],
        }
    )


def test_anomalies_insights_and_alerts() -> None:
    df = _make_alert_orders()
    anomalies = detect_sales_anomalies(df, freq="W", z_threshold=2.0)
    assert not anomalies.empty
    assert anomalies.iloc[0]["anomaly_type"] == "Spike"

    insights = generate_narrative_insights(df)
    assert len(insights) >= 2

    alerts = generate_operational_alerts(df)
    assert any("Tables" in a.title for a in alerts)


def test_excel_and_pdf_export() -> None:
    df = _make_alert_orders()
    kpis = compute_kpis(df)
    reg_df = get_dimension_breakdown(df, "region")
    cat_df = get_dimension_breakdown(df, "category")
    top_df = get_top_products(df, top_n=5)
    fc = generate_sales_forecast(df, horizon_days=30, freq="W")
    insights = generate_narrative_insights(df)
    alerts = generate_operational_alerts(df)

    xlsx_bytes = export_excel_report(kpis, reg_df, cat_df, top_df, fc, insights, alerts)
    pdf_bytes = export_pdf_report(kpis, reg_df, fc, insights, alerts, date_label="2022-01 to 2023-02")

    assert xlsx_bytes[:2] == b"PK"  # XLSX is a zip archive
    assert pdf_bytes[:4] == b"%PDF"
