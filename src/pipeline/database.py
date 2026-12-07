"""Database schema, persistence, and SQL query helpers for SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import DB_PATH


def get_engine(db_path: Path | str = DB_PATH) -> Engine:
    """Create a SQLAlchemy engine pointing to the target SQLite database."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{path.as_posix()}", future=True)


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create core relational tables and indexes if they do not exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sales_orders (
                row_id INTEGER,
                order_id TEXT NOT NULL,
                order_date TEXT NOT NULL,
                ship_date TEXT,
                ship_mode TEXT,
                customer_id TEXT,
                customer_name TEXT,
                segment TEXT,
                country TEXT,
                city TEXT,
                state TEXT,
                postal_code TEXT,
                region TEXT NOT NULL,
                product_id TEXT,
                category TEXT NOT NULL,
                sub_category TEXT,
                product_name TEXT NOT NULL,
                sales REAL NOT NULL,
                quantity INTEGER NOT NULL,
                discount REAL NOT NULL,
                profit REAL NOT NULL,
                profit_margin REAL,
                ship_days INTEGER,
                order_year INTEGER,
                order_month TEXT,
                order_quarter TEXT,
                day_of_week TEXT,
                is_returned INTEGER DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_sales_order_date ON sales_orders(order_date);
            CREATE INDEX IF NOT EXISTS idx_sales_region ON sales_orders(region);
            CREATE INDEX IF NOT EXISTS idx_sales_category ON sales_orders(category);
            CREATE INDEX IF NOT EXISTS idx_sales_order_id ON sales_orders(order_id);

            CREATE TABLE IF NOT EXISTS regional_managers (
                region TEXT PRIMARY KEY,
                manager_name TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS returned_orders (
                order_id TEXT PRIMARY KEY,
                returned TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS etl_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT NOT NULL,
                source_name TEXT NOT NULL,
                load_mode TEXT NOT NULL,
                raw_rows INTEGER NOT NULL,
                cleaned_rows INTEGER NOT NULL,
                dropped_rows INTEGER NOT NULL,
                duplicates_removed INTEGER NOT NULL,
                status TEXT NOT NULL,
                notes TEXT
            );
            """
        )


def save_etl_results(
    orders_df: pd.DataFrame,
    managers_df: pd.DataFrame | None,
    returns_df: pd.DataFrame | None,
    run_meta: dict[str, Any],
    db_path: Path | str = DB_PATH,
    mode: str = "replace",
) -> None:
    """Persist cleaned orders, lookup tables, and ETL run metadata to SQLite."""
    init_db(db_path)
    engine = get_engine(db_path)

    orders_to_save = orders_df.copy()
    orders_to_save["order_date"] = pd.to_datetime(orders_to_save["order_date"]).dt.strftime("%Y-%m-%d")
    if "ship_date" in orders_to_save.columns:
        orders_to_save["ship_date"] = pd.to_datetime(
            orders_to_save["ship_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    if_exists_mode = "replace" if mode == "replace" else "append"

    with engine.begin() as conn:
        if mode == "replace":
            conn.execute(text("DELETE FROM sales_orders"))
            orders_to_save.to_sql("sales_orders", conn, if_exists="append", index=False)
        else:
            orders_to_save.to_sql("sales_orders", conn, if_exists=if_exists_mode, index=False)

        if managers_df is not None and not managers_df.empty:
            managers_df.drop_duplicates(subset=["region"]).to_sql(
                "regional_managers", conn, if_exists="replace", index=False
            )

        if returns_df is not None and not returns_df.empty:
            returns_df.drop_duplicates(subset=["order_id"]).to_sql(
                "returned_orders", conn, if_exists="replace", index=False
            )

        conn.execute(
            text(
                """
                INSERT INTO etl_runs (
                    run_timestamp, source_name, load_mode,
                    raw_rows, cleaned_rows, dropped_rows,
                    duplicates_removed, status, notes
                ) VALUES (
                    :run_timestamp, :source_name, :load_mode,
                    :raw_rows, :cleaned_rows, :dropped_rows,
                    :duplicates_removed, :status, :notes
                )
                """
            ),
            run_meta,
        )


def load_sales_dataframe(
    db_path: Path | str = DB_PATH,
    start_date: str | None = None,
    end_date: str | None = None,
    regions: list[str] | None = None,
    categories: list[str] | None = None,
    segments: list[str] | None = None,
) -> pd.DataFrame:
    """Query cleaned sales data from SQLite with optional SQL-level filtering."""
    path = Path(db_path)
    if not path.exists():
        return pd.DataFrame()

    clauses: list[str] = []
    params: dict[str, Any] = {}

    if start_date:
        clauses.append("s.order_date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        clauses.append("s.order_date <= :end_date")
        params["end_date"] = end_date
    if regions:
        placeholders = ", ".join(f":reg_{i}" for i in range(len(regions)))
        clauses.append(f"s.region IN ({placeholders})")
        for i, reg in enumerate(regions):
            params[f"reg_{i}"] = reg
    if categories:
        placeholders = ", ".join(f":cat_{i}" for i in range(len(categories)))
        clauses.append(f"s.category IN ({placeholders})")
        for i, cat in enumerate(categories):
            params[f"cat_{i}"] = cat
    if segments:
        placeholders = ", ".join(f":seg_{i}" for i in range(len(segments)))
        clauses.append(f"s.segment IN ({placeholders})")
        for i, seg in enumerate(segments):
            params[f"seg_{i}"] = seg

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT s.*, COALESCE(m.manager_name, 'Unassigned') AS regional_manager
        FROM sales_orders s
        LEFT JOIN regional_managers m ON s.region = m.region
        {where_sql}
        ORDER BY s.order_date ASC
    """
    engine = get_engine(db_path)
    df = pd.read_sql_query(text(sql), engine, params=params)
    if not df.empty:
        df["order_date"] = pd.to_datetime(df["order_date"])
        df["ship_date"] = pd.to_datetime(df["ship_date"], errors="coerce")
    return df


def run_sql_summary(db_path: Path | str = DB_PATH) -> dict[str, pd.DataFrame]:
    """Execute analytical SQL aggregations directly against SQLite."""
    engine = get_engine(db_path)
    queries = {
        "by_region": """
            SELECT
                s.region,
                COALESCE(m.manager_name, 'Unassigned') AS manager,
                COUNT(DISTINCT s.order_id) AS total_orders,
                SUM(s.quantity) AS units_sold,
                ROUND(SUM(s.sales), 2) AS revenue,
                ROUND(SUM(s.profit), 2) AS profit,
                ROUND(100.0 * SUM(s.profit) / NULLIF(SUM(s.sales), 0), 2) AS margin_pct,
                ROUND(100.0 * SUM(s.is_returned) / COUNT(*), 2) AS return_rate_pct
            FROM sales_orders s
            LEFT JOIN regional_managers m ON s.region = m.region
            GROUP BY s.region, m.manager_name
            ORDER BY revenue DESC
        """,
        "by_category": """
            SELECT
                category,
                COUNT(DISTINCT order_id) AS total_orders,
                SUM(quantity) AS units_sold,
                ROUND(SUM(sales), 2) AS revenue,
                ROUND(SUM(profit), 2) AS profit,
                ROUND(100.0 * SUM(profit) / NULLIF(SUM(sales), 0), 2) AS margin_pct,
                ROUND(AVG(discount) * 100.0, 2) AS avg_discount_pct
            FROM sales_orders
            GROUP BY category
            ORDER BY revenue DESC
        """,
        "monthly_trend": """
            SELECT
                order_month AS month,
                ROUND(SUM(sales), 2) AS revenue,
                ROUND(SUM(profit), 2) AS profit,
                COUNT(DISTINCT order_id) AS orders
            FROM sales_orders
            GROUP BY order_month
            ORDER BY order_month ASC
        """,
    }
    return {name: pd.read_sql_query(text(q), engine) for name, q in queries.items()}


def get_etl_history(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Return recent ETL pipeline execution logs."""
    path = Path(db_path)
    if not path.exists():
        return pd.DataFrame()
    engine = get_engine(db_path)
    return pd.read_sql_query(
        text("SELECT * FROM etl_runs ORDER BY id DESC LIMIT 25"),
        engine,
    )
