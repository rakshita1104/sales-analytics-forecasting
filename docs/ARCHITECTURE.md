# System Architecture & Technical Design

## 1. End-to-End Data & Analytics Flow

```mermaid
flowchart LR
    A["Raw CSV / Uploaded CSV"] --> B["ETL Pipeline (src/pipeline/etl.py)"]
    B --> C["Cleaned CSV (data/processed/)"]
    B --> D["SQLite DB (sales_analytics.db)"]
    D --> E["KPI & Seasonality Engine (src/analytics/kpis.py)"]
    D --> F["Statistical Forecasting (src/analytics/forecasting.py)"]
    D --> G["Insights & Z-Score Alerts (src/intelligence/insights.py)"]
    E --> H["Streamlit + Plotly UI (app.py)"]
    F --> H
    G --> H
    H --> I["Excel (.xlsx) & PDF (.pdf) Reports"]
```

## 2. SQLite Relational Schema

```mermaid
erDiagram
    sales_orders {
        int row_id
        text order_id
        text order_date
        text ship_date
        text region
        text category
        text sub_category
        text product_name
        real sales
        int quantity
        real discount
        real profit
        real profit_margin
        int is_returned
    }
    regional_managers {
        text region PK
        text manager_name
    }
    returned_orders {
        text order_id PK
        text returned
    }
    etl_runs {
        int id PK
        text run_timestamp
        text source_name
        text load_mode
        int raw_rows
        int cleaned_rows
        int dropped_rows
        int duplicates_removed
        text status
    }
    regional_managers ||--o{ sales_orders : "manages"
    returned_orders ||--o{ sales_orders : "flags"
```

## 3. Statistical Forecasting Methodology (Non-ML)

All three models are evaluated chronologically on a holdout test window (last 12 weeks for weekly mode, last 30 days for daily mode):

1. **Seasonal Moving Average**: Rolling recent level adjusted by historical seasonal multipliers.
2. **Holt-Winters Exponential Smoothing**: `statsmodels.tsa.holtwinters.ExponentialSmoothing` with additive trend and additive seasonality (`period = 52` weekly or `7` daily).
3. **SARIMA**: `statsmodels.tsa.statespace.sarimax.SARIMAX` capturing autoregressive, differencing, moving-average, and seasonal cycles (`(1,1,1)x(1,0,1,s)`).

### Evaluation Metrics
- **MAE**: $\frac{1}{n}\sum |y_t - \hat{y}_t|$
- **RMSE**: $\sqrt{\frac{1}{n}\sum (y_t - \hat{y}_t)^2}$ (used to automatically select the best model)
- **MAPE**: $\frac{100}{n}\sum \left|\frac{y_t - \hat{y}_t}{y_t}\right|$
