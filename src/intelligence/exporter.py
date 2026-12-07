"""Formatted Excel (.xlsx) and Executive PDF (.pdf) report exporters."""

from __future__ import annotations

from io import BytesIO
from typing import Iterable

import pandas as pd
from fpdf import FPDF
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.analytics.forecasting import ForecastOutput
from src.analytics.kpis import KPISummary
from src.intelligence.insights import InsightItem


def _ascii_safe(text: str) -> str:
    """Ensure text uses clean Latin-1/ASCII characters for default PDF fonts."""
    return (
        str(text)
        .replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2022", "-")
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


def _style_worksheet(ws, header_fill_hex: str = "1F4E78") -> None:
    """Apply clean header styling and auto-fit column widths to an openpyxl sheet."""
    header_fill = PatternFill(start_color=header_fill_hex, end_color=header_fill_hex, fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for col_idx, column in enumerate(ws.columns, start=1):
        max_len = 0
        for cell in column:
            val_str = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 45)


def export_excel_report(
    kpis: KPISummary,
    regional_df: pd.DataFrame,
    category_df: pd.DataFrame,
    top_products_df: pd.DataFrame,
    forecast_out: ForecastOutput | None,
    insights: Iterable[InsightItem],
    alerts: Iterable[InsightItem],
) -> bytes:
    """Generate a multi-sheet formatted Excel executive report in memory."""
    buffer = BytesIO()

    kpi_rows = [
        {"Metric": "Total Revenue ($)", "Value": kpis.total_revenue},
        {"Metric": "Total Profit ($)", "Value": kpis.total_profit},
        {"Metric": "Profit Margin (%)", "Value": kpis.profit_margin_pct},
        {"Metric": "Total Orders", "Value": kpis.total_orders},
        {"Metric": "Total Units Sold", "Value": kpis.total_units},
        {"Metric": "Average Order Value ($)", "Value": kpis.avg_order_value},
        {"Metric": "Average Discount (%)", "Value": kpis.avg_discount_pct},
        {"Metric": "Return Rate (%)", "Value": kpis.return_rate_pct},
        {"Metric": "Revenue MoM (%)", "Value": kpis.revenue_mom_pct if kpis.revenue_mom_pct is not None else "N/A"},
        {"Metric": "Revenue YoY (%)", "Value": kpis.revenue_yoy_pct if kpis.revenue_yoy_pct is not None else "N/A"},
    ]
    kpi_df = pd.DataFrame(kpi_rows)

    insights_df = pd.DataFrame(
        [{"Type": "Insight", "Severity": i.severity, "Topic": i.topic, "Title": i.title, "Details": i.message} for i in insights]
        + [{"Type": "Alert", "Severity": a.severity, "Topic": a.topic, "Title": a.title, "Details": a.message} for a in alerts]
    )

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        kpi_df.to_excel(writer, sheet_name="Executive KPIs", index=False)
        if not regional_df.empty:
            regional_df.to_excel(writer, sheet_name="Regional Breakdown", index=False)
        if not category_df.empty:
            category_df.to_excel(writer, sheet_name="Category Breakdown", index=False)
        if not top_products_df.empty:
            top_products_df.to_excel(writer, sheet_name="Top Products", index=False)

        if forecast_out is not None:
            metrics_df = pd.DataFrame(
                [
                    {
                        "Model": m.model_name,
                        "MAE": m.mae,
                        "RMSE": m.rmse,
                        "MAPE (%)": m.mape,
                        "Selected Best": "YES" if m.is_best else "NO",
                    }
                    for m in forecast_out.metrics
                ]
            )
            metrics_df.to_excel(writer, sheet_name="Model Accuracy", index=False)

            fc_df = forecast_out.forecasts.copy()
            fc_df["date"] = pd.to_datetime(fc_df["date"]).dt.strftime("%Y-%m-%d")
            fc_df.to_excel(writer, sheet_name="Sales Forecast", index=False)

        if not insights_df.empty:
            insights_df.to_excel(writer, sheet_name="Insights & Alerts", index=False)

        for ws in writer.book.worksheets:
            _style_worksheet(ws)

    buffer.seek(0)
    return buffer.getvalue()


def export_pdf_report(
    kpis: KPISummary,
    regional_df: pd.DataFrame,
    forecast_out: ForecastOutput | None,
    insights: Iterable[InsightItem],
    alerts: Iterable[InsightItem],
    date_label: str = "Full Dataset",
) -> bytes:
    """Generate a structured executive summary PDF report in memory."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_fill_color(31, 78, 120)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 7)
    pdf.cell(0, 8, "Retail Sales Analytics & Forecasting Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(12)
    pdf.cell(0, 6, _ascii_safe(f"Reporting Scope: {date_label}"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_text_color(30, 30, 30)
    pdf.set_y(34)

    # Section 1: KPIs
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Executive KPI Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    kpi_lines = [
        f"Total Revenue: ${kpis.total_revenue:,.2f}   |   Total Profit: ${kpis.total_profit:,.2f} ({kpis.profit_margin_pct:.2f}% margin)",
        f"Total Orders: {kpis.total_orders:,}   |   Units Sold: {kpis.total_units:,}   |   Avg Order Value: ${kpis.avg_order_value:,.2f}",
        f"Avg Discount: {kpis.avg_discount_pct:.2f}%   |   Return Rate: {kpis.return_rate_pct:.2f}%",
    ]
    for line in kpi_lines:
        pdf.cell(0, 6, _ascii_safe(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Section 2: Regional Breakdown
    if not regional_df.empty:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "2. Regional Performance", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(35, 7, "Region", border=1)
        pdf.cell(38, 7, "Revenue ($)", border=1, align="R")
        pdf.cell(35, 7, "Profit ($)", border=1, align="R")
        pdf.cell(28, 7, "Margin (%)", border=1, align="R")
        pdf.cell(28, 7, "Orders", border=1, align="R")
        pdf.cell(26, 7, "Return (%)", border=1, align="R", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 9)
        for _, row in regional_df.iterrows():
            pdf.cell(35, 6, _ascii_safe(str(row["region"])), border=1)
            pdf.cell(38, 6, f"{row['revenue']:,.2f}", border=1, align="R")
            pdf.cell(35, 6, f"{row['profit']:,.2f}", border=1, align="R")
            pdf.cell(28, 6, f"{row['margin_pct']:.2f}%", border=1, align="R")
            pdf.cell(28, 6, f"{int(row['orders']):,}", border=1, align="R")
            pdf.cell(26, 6, f"{row['return_rate_pct']:.2f}%", border=1, align="R", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    # Section 3: Forecasting Comparison
    if forecast_out is not None:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(
            0,
            8,
            _ascii_safe(
                f"3. Statistical Forecast Comparison ({forecast_out.horizon_days}-Day Horizon, Best: {forecast_out.best_model})"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(55, 7, "Model", border=1)
        pdf.cell(35, 7, "MAE ($)", border=1, align="R")
        pdf.cell(35, 7, "RMSE ($)", border=1, align="R")
        pdf.cell(35, 7, "MAPE (%)", border=1, align="R")
        pdf.cell(30, 7, "Selected", border=1, align="C", new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 9)
        for m in forecast_out.metrics:
            pdf.cell(55, 6, _ascii_safe(m.model_name), border=1)
            pdf.cell(35, 6, f"{m.mae:,.2f}", border=1, align="R")
            pdf.cell(35, 6, f"{m.rmse:,.2f}", border=1, align="R")
            pdf.cell(35, 6, f"{m.mape:.2f}%", border=1, align="R")
            pdf.cell(30, 6, "BEST" if m.is_best else "-", border=1, align="C", new_x="LMARGIN", new_y="NEXT")

        projected_total = float(forecast_out.forecasts["best_forecast"].sum())
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(
            0,
            6,
            _ascii_safe(
                f"Projected Total Sales over next {forecast_out.horizon_days} days ({forecast_out.best_model}): ${projected_total:,.2f}"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(3)

    # Section 4: Insights & Alerts
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "4. Automated Insights & Operational Alerts", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    combined = list(insights) + list(alerts)
    if not combined:
        pdf.cell(0, 6, "No automated insights or alerts triggered.", new_x="LMARGIN", new_y="NEXT")
    else:
        for item in combined[:12]:
            bullet = f"[{item.topic}] {item.title}: {item.message}"
            pdf.multi_cell(0, 5, _ascii_safe(f"- {bullet}"), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
