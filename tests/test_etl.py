"""Tests for ETL cleaning, Superstore multi-section parsing, and SQLite persistence."""

from pathlib import Path

from src.config import RAW_CSV_PATH
from src.pipeline.database import get_etl_history, load_sales_dataframe, run_sql_summary
from src.pipeline.etl import run_etl


def test_etl_loads_real_superstore_into_temp_db(tmp_path: Path) -> None:
    db_file = tmp_path / "test_sales.db"
    cleaned_csv = tmp_path / "cleaned.csv"

    result = run_etl(
        source=RAW_CSV_PATH,
        db_path=db_file,
        cleaned_csv_path=cleaned_csv,
        mode="replace",
    )

    assert result.status == "SUCCESS"
    assert result.raw_rows == 10800
    assert result.cleaned_rows == 9993
    assert result.duplicates_removed == 1
    assert result.managers_loaded == 4
    assert result.returns_matched == 800
    assert cleaned_csv.exists()
    assert db_file.exists()

    df = load_sales_dataframe(db_path=db_file)
    assert len(df) == 9993
    assert "regional_manager" in df.columns
    assert df["sales"].gt(0).all()

    summaries = run_sql_summary(db_path=db_file)
    assert len(summaries["by_region"]) == 4
    assert len(summaries["by_category"]) == 3

    history = get_etl_history(db_path=db_file)
    assert len(history) == 1
    assert history.iloc[0]["status"] == "SUCCESS"


def test_etl_supports_minimal_uploaded_csv(tmp_path: Path) -> None:
    sample_csv = tmp_path / "mini_sales.csv"
    sample_csv.write_text(
        "order_date,region,category,product_name,sales,quantity,profit\n"
        "2024-01-01,West,Technology,Laptop,1200.50,1,300.00\n"
        "2024-01-02,East,Furniture,Chair,250.00,2,45.00\n"
        "bad-date,East,Furniture,Broken,-10.00,0,0.00\n",
        encoding="utf-8",
    )
    db_file = tmp_path / "mini.db"
    cleaned_csv = tmp_path / "mini_clean.csv"

    result = run_etl(source=sample_csv, db_path=db_file, cleaned_csv_path=cleaned_csv, mode="replace")
    assert result.cleaned_rows == 2
    assert result.dropped_rows == 1
