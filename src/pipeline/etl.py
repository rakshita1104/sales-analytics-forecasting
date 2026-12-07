"""Extract, Transform, and Load (ETL) pipeline for retail sales datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

from src.config import CLEANED_CSV_PATH, DB_PATH, PROCESSED_DATA_DIR, RAW_CSV_PATH
from src.pipeline.database import save_etl_results

REQUIRED_CORE_COLUMNS = {"order_date", "sales"}

COLUMN_ALIASES = {
    "row id": "row_id",
    "row_id": "row_id",
    "order id": "order_id",
    "order_id": "order_id",
    "order date": "order_date",
    "order_date": "order_date",
    "date": "order_date",
    "ship date": "ship_date",
    "ship_date": "ship_date",
    "ship mode": "ship_mode",
    "ship_mode": "ship_mode",
    "customer id": "customer_id",
    "customer_id": "customer_id",
    "customer name": "customer_name",
    "customer_name": "customer_name",
    "segment": "segment",
    "country": "country",
    "city": "city",
    "state": "state",
    "postal code": "postal_code",
    "postal_code": "postal_code",
    "region": "region",
    "product id": "product_id",
    "product_id": "product_id",
    "category": "category",
    "sub-category": "sub_category",
    "sub_category": "sub_category",
    "subcategory": "sub_category",
    "product name": "product_name",
    "product_name": "product_name",
    "product": "product_name",
    "sales": "sales",
    "revenue": "sales",
    "amount": "sales",
    "quantity": "quantity",
    "qty": "quantity",
    "discount": "discount",
    "profit": "profit",
}


@dataclass
class ETLResult:
    """Summary metrics produced by an ETL run."""

    source_name: str
    load_mode: str
    raw_rows: int
    cleaned_rows: int
    dropped_rows: int
    duplicates_removed: int
    missing_postal_filled: int
    managers_loaded: int
    returns_matched: int
    date_min: str
    date_max: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_csv_flexible(source: Path | str | IO[bytes]) -> pd.DataFrame:
    """Read CSV trying UTF-8 first, then latin1 fallback for Superstore encoding."""
    encodings = ["utf-8", "latin1", "cp1252"]
    last_error: Exception | None = None
    for enc in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=enc, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode CSV file with supported encodings: {last_error}")


def extract_superstore_sections(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Separate raw Superstore CSV into Orders, Regional Managers, and Returns.

    Many public Superstore CSV exports concatenate the 'People' and 'Returns'
    sheets below the 9,994 order rows (leaving 'Order Date' null in those
    trailing rows). This parser extracts those auxiliary tables cleanly.
    """
    managers_df = pd.DataFrame(columns=["region", "manager_name"])
    returns_df = pd.DataFrame(columns=["order_id", "returned"])

    if "Row ID" in raw_df.columns and "Order ID" in raw_df.columns and "Order Date" in raw_df.columns:
        trailing = raw_df[raw_df["Order Date"].isna()].copy()
        orders_raw = raw_df[raw_df["Order Date"].notna()].copy()

        if not trailing.empty:
            col0 = trailing["Row ID"].astype(str).str.strip()
            col1 = trailing["Order ID"].astype(str).str.strip()

            # Extract People section (between "Person" header and "Returned" header)
            person_idx = trailing.index[col0 == "Person"].tolist()
            returned_idx = trailing.index[col0 == "Returned"].tolist()

            if person_idx:
                start = person_idx[0]
                end = returned_idx[0] if returned_idx else trailing.index.max() + 1
                people_slice = trailing.loc[(trailing.index > start) & (trailing.index < end)]
                if not people_slice.empty:
                    managers_df = pd.DataFrame(
                        {
                            "manager_name": people_slice["Row ID"].astype(str).str.strip(),
                            "region": people_slice["Order ID"].astype(str).str.strip(),
                        }
                    ).dropna()

            if returned_idx:
                r_start = returned_idx[0]
                returns_slice = trailing.loc[trailing.index > r_start]
                if not returns_slice.empty:
                    returns_df = pd.DataFrame(
                        {
                            "returned": returns_slice["Row ID"].astype(str).str.strip(),
                            "order_id": returns_slice["Order ID"].astype(str).str.strip(),
                        }
                    )
                    returns_df = returns_df[returns_df["returned"].str.lower() == "yes"].drop_duplicates(
                        subset=["order_id"]
                    )
        return orders_raw, managers_df, returns_df

    return raw_df.copy(), managers_df, returns_df


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize arbitrary CSV headers to the canonical snake_case schema."""
    renamed: dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]
        else:
            renamed[col] = key.replace(" ", "_").replace("-", "_")
    out = df.rename(columns=renamed).copy()

    missing = REQUIRED_CORE_COLUMNS - set(out.columns)
    if missing:
        raise ValueError(f"Missing required columns in dataset: {sorted(missing)}")

    defaults: dict[str, Any] = {
        "row_id": np.arange(1, len(out) + 1),
        "order_id": [f"ORD-{i:05d}" for i in range(1, len(out) + 1)],
        "ship_date": out["order_date"],
        "ship_mode": "Standard Class",
        "customer_id": "CUST-000",
        "customer_name": "Walk-in Customer",
        "segment": "Consumer",
        "country": "United States",
        "city": "Unknown",
        "state": "Unknown",
        "postal_code": "00000",
        "region": "General",
        "product_id": "PROD-000",
        "category": "General",
        "sub_category": "General",
        "product_name": "General Item",
        "quantity": 1,
        "discount": 0.0,
        "profit": out["sales"].astype(float) * 0.15 if pd.api.types.is_numeric_dtype(out["sales"]) else 0.0,
    }
    for col, default_val in defaults.items():
        if col not in out.columns:
            out[col] = default_val

    return out


def clean_sales_data(
    orders_raw: pd.DataFrame,
    returns_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean, validate, deduplicate, and enrich sales order records."""
    df = _standardize_columns(orders_raw)
    initial_count = len(df)

    # Parse dates cleanly
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["ship_date"] = pd.to_datetime(df["ship_date"], errors="coerce")
    df["ship_date"] = df["ship_date"].fillna(df["order_date"])

    # Coerce numeric columns
    for num_col in ("sales", "quantity", "discount", "profit"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df["row_id"] = pd.to_numeric(df["row_id"], errors="coerce").fillna(0).astype(int)

    # Drop invalid records (missing date, non-positive sales, or invalid quantity)
    valid_mask = (
        df["order_date"].notna()
        & df["sales"].notna()
        & (df["sales"] > 0)
        & df["quantity"].notna()
        & (df["quantity"] > 0)
    )
    df = df.loc[valid_mask].copy()
    after_validation = len(df)

    # Fill missing categorical/text columns
    missing_postal = int(df["postal_code"].isna().sum())
    df["postal_code"] = (
        df["postal_code"]
        .fillna(0)
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .replace({"0": "00000", "nan": "00000"})
        .str.zfill(5)
    )

    text_cols = [
        "order_id",
        "ship_mode",
        "customer_id",
        "customer_name",
        "segment",
        "country",
        "city",
        "state",
        "region",
        "product_id",
        "category",
        "sub_category",
        "product_name",
    ]
    for col in text_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    df["discount"] = df["discount"].fillna(0.0).clip(lower=0.0, upper=0.95)
    df["profit"] = df["profit"].fillna(0.0)
    df["quantity"] = df["quantity"].astype(int)

    # Deduplicate exact duplicate line items
    dedup_subset = ["order_id", "product_id", "order_date", "sales", "quantity"]
    before_dedup = len(df)
    df = df.drop_duplicates(subset=dedup_subset, keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    # Feature engineering
    df["profit_margin"] = np.where(df["sales"] > 0, df["profit"] / df["sales"], 0.0).round(4)
    df["ship_days"] = (df["ship_date"] - df["order_date"]).dt.days.clip(lower=0).astype(int)
    df["order_year"] = df["order_date"].dt.year.astype(int)
    df["order_month"] = df["order_date"].dt.strftime("%Y-%m")
    df["order_quarter"] = df["order_date"].dt.to_period("Q").astype(str)
    df["day_of_week"] = df["order_date"].dt.day_name()

    if returns_df is not None and not returns_df.empty:
        returned_ids = set(returns_df["order_id"].astype(str).str.strip())
        df["is_returned"] = df["order_id"].isin(returned_ids).astype(int)
    else:
        df["is_returned"] = 0

    canonical_cols = [
        "row_id",
        "order_id",
        "order_date",
        "ship_date",
        "ship_mode",
        "customer_id",
        "customer_name",
        "segment",
        "country",
        "city",
        "state",
        "postal_code",
        "region",
        "product_id",
        "category",
        "sub_category",
        "product_name",
        "sales",
        "quantity",
        "discount",
        "profit",
        "profit_margin",
        "ship_days",
        "order_year",
        "order_month",
        "order_quarter",
        "day_of_week",
        "is_returned",
    ]
    df = df[canonical_cols].sort_values("order_date").reset_index(drop=True)

    stats = {
        "raw_rows": initial_count,
        "dropped_invalid": initial_count - after_validation,
        "duplicates_removed": duplicates_removed,
        "missing_postal_filled": missing_postal,
        "cleaned_rows": len(df),
    }
    return df, stats


def run_etl(
    source: Path | str | IO[bytes] = RAW_CSV_PATH,
    source_name: str | None = None,
    db_path: Path | str = DB_PATH,
    cleaned_csv_path: Path | str = CLEANED_CSV_PATH,
    mode: str = "replace",
) -> ETLResult:
    """Run full Extract -> Transform -> Load pipeline and persist to SQLite."""
    raw_df = _read_csv_flexible(source)
    raw_total = len(raw_df)

    orders_raw, managers_df, returns_df = extract_superstore_sections(raw_df)
    cleaned_df, stats = clean_sales_data(orders_raw, returns_df=returns_df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_csv_path, index=False)

    resolved_name = source_name or (Path(source).name if isinstance(source, (str, Path)) else "uploaded.csv")
    dropped_total = raw_total - stats["cleaned_rows"] - stats["duplicates_removed"]

    run_meta = {
        "run_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source_name": resolved_name,
        "load_mode": mode,
        "raw_rows": raw_total,
        "cleaned_rows": stats["cleaned_rows"],
        "dropped_rows": max(0, dropped_total),
        "duplicates_removed": stats["duplicates_removed"],
        "status": "SUCCESS",
        "notes": (
            f"Managers: {len(managers_df)}, "
            f"Returned orders matched: {int(cleaned_df['is_returned'].sum())}, "
            f"Postal codes filled: {stats['missing_postal_filled']}"
        ),
    }

    save_etl_results(
        orders_df=cleaned_df,
        managers_df=managers_df if not managers_df.empty else None,
        returns_df=returns_df if not returns_df.empty else None,
        run_meta=run_meta,
        db_path=db_path,
        mode=mode,
    )

    return ETLResult(
        source_name=resolved_name,
        load_mode=mode,
        raw_rows=raw_total,
        cleaned_rows=stats["cleaned_rows"],
        dropped_rows=max(0, dropped_total),
        duplicates_removed=stats["duplicates_removed"],
        missing_postal_filled=stats["missing_postal_filled"],
        managers_loaded=len(managers_df),
        returns_matched=int(cleaned_df["is_returned"].sum()),
        date_min=cleaned_df["order_date"].min().strftime("%Y-%m-%d"),
        date_max=cleaned_df["order_date"].max().strftime("%Y-%m-%d"),
        status="SUCCESS",
    )
