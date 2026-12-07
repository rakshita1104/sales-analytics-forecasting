"""Central configuration for paths, database, analytics, and alerts."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXPORTS_DIR = BASE_DIR / "exports"

RAW_CSV_PATH = RAW_DATA_DIR / "superstore_sales.csv"
CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "cleaned_sales.csv"
DB_PATH = DATA_DIR / "sales_analytics.db"
SQLALCHEMY_DATABASE_URI = f"sqlite:///{DB_PATH.as_posix()}"

# Analytics & Intelligence defaults
ANOMALY_Z_THRESHOLD = 2.0
HIGH_DISCOUNT_THRESHOLD = 0.20
LOW_MARGIN_THRESHOLD = 0.05
SURGE_GROWTH_THRESHOLD = 0.35
DEFAULT_FORECAST_DAYS = 90
