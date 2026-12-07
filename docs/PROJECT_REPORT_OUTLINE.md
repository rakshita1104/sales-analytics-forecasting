# College Project Report & Presentation Outline

## Suggested 6-Week Execution Log (For Report Appendix)
- **Week 1**: Requirement analysis, Superstore dataset selection, GitHub repo setup & branching (`etl`, `forecasting`, `dashboard`).
- **Week 2**: ETL cleaning scripts, SQLite schema design, basic Streamlit skeleton.
- **Weeks 3-4**: KPI aggregations (SQL + pandas), classical seasonal decomposition, Moving Average / Holt-Winters / SARIMA forecasting and MAE/RMSE/MAPE comparison.
- **Week 5**: Automated narrative insights, Z-score anomaly detection, margin/return/demand alerts, CSV upload ingestion, Excel & PDF export.
- **Week 6**: `pytest` unit testing, Streamlit Cloud deployment, final project report & PPT presentation.

## Suggested 10-Slide PPT Structure
1. **Title Slide**: Project Title, Team Members (3 Roles), Guide Name, College & Department.
2. **Problem Statement**: Why manual spreadsheet reporting fails for retail decision-making.
3. **Objectives**: Automated ETL, SQL + pandas KPIs, non-ML statistical forecasting, intelligent alerts, exportable reports.
4. **Dataset Overview**: Sample Superstore (10,800 raw -> 9,993 clean orders, 4 years, 4 regions, 3 categories, returns & managers).
5. **System Architecture**: End-to-end flow diagram & SQLite ER schema.
6. **Data Engineering (Person 1)**: Dirty-row filtering, deduplication, feature engineering, scheduled pipeline.
7. **Analytics & Statistical Forecasting (Person 2)**: Seasonality decomposition + Moving Average vs Holt-Winters vs SARIMA backtest results (MAE, RMSE, MAPE).
8. **Intelligent Layer (Person 3)**: MoM trend insights, Z-score anomaly detection, discount/margin & return alerts.
9. **Live Dashboard Demo**: Screenshots / walkthrough of Streamlit tabs, filters, CSV upload, and Excel/PDF export.
10. **Conclusion & Future Scope**: Optional Prophet/XGBoost upgrade, PostgreSQL migration, live POS webhook integration.

## Common Viva Questions & Answers
- **Q1: Why use statistical models instead of Deep Learning / ML?**
  - Statistical time-series models (Holt-Winters, SARIMA) are interpretable, require zero heavy GPU training, explicitly model trend & seasonality on ~200 weekly observations, and produce closed-form 95% confidence intervals.
- **Q2: How do you decide which forecasting model is best?**
  - We hold out the most recent chronological window (e.g., last 12 weeks), forecast it out-of-sample with all 3 models, and compare **MAE**, **RMSE**, and **MAPE** — selecting the model with the lowest RMSE.
- **Q3: What real data quality issues did your ETL fix?**
  - The raw CSV contained 806 trailing non-order rows (Regional Managers and Returns metadata blocks), 1 duplicate line item, and 11 missing postal codes. Our ETL separates the auxiliary tables, removes duplicates, imputes missing postal codes, and logs every run in `etl_runs`.
- **Q4: How does the "Intelligent" layer detect anomalies without ML?**
  - It computes standardized Z-scores ($z = (x - \mu) / \sigma$) on aggregated weekly/daily sales and flags spikes/drops where $|z| \ge 2.0$, alongside rule-based velocity surges, negative-margin discounting, and elevated regional return rates.
