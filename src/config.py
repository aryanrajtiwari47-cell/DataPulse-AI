import logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "datapulse.db"
RAW_CSV_PATH = DATA_DIR / "raw_orders.csv"
ETL_SUMMARY_PATH = DATA_DIR / "etl_summary.json"
MODEL_PATH = DATA_DIR / "demand_model.pkl"
MODEL_METRICS_PATH = DATA_DIR / "model_metrics.json"
REJECTED_CSV_PATH = DATA_DIR / "rejected_orders.csv"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger instance for the given module name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
