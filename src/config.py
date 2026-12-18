import logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
def resolve_data_dir() -> Path:
    """Resolve DATA_DIR from DATAPULSE_DATA_DIR env var if set, else <repo>/data."""
    override = os.getenv("DATAPULSE_DATA_DIR", "").strip()
    return Path(override).expanduser() if override else BASE_DIR / "data"


DATA_DIR = resolve_data_dir()
DB_PATH = DATA_DIR / "datapulse.db"
RAW_CSV_PATH = DATA_DIR / "raw_orders.csv"
ETL_SUMMARY_PATH = DATA_DIR / "etl_summary.json"
MODEL_PATH = DATA_DIR / "demand_model.pkl"
MODEL_METRICS_PATH = DATA_DIR / "model_metrics.json"
REJECTED_CSV_PATH = DATA_DIR / "rejected_orders.csv"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Security & resource guardrails
MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB upload ceiling
MAX_CSV_ROWS = 50_000  # Max rows per ingestion batch


def is_production() -> bool:
    """Return True when running with ENV=production."""
    return os.getenv("ENV", "development").strip().lower() == "production"


def get_api_key() -> str:
    """Return the configured API key for protecting FastAPI endpoints."""
    return os.getenv("DATAPULSE_API_KEY", "").strip()


def _read_config_secret(env_var: str, fallback: str = "") -> str:
    """Resolve a configuration secret from env vars, optional fallback, or Streamlit secrets."""
    env_val = os.getenv(env_var)
    if env_val and env_val.strip():
        return env_val.strip()

    if fallback:
        return fallback

    try:
        import streamlit as st

        secret_val = st.secrets.get(env_var, "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass

    return ""


def get_upload_secret() -> str:
    """Optional secret required to run ETL/Retrain on public Streamlit deployments."""
    return _read_config_secret("DATAPULSE_UPLOAD_SECRET")


def get_model_signing_key() -> bytes:
    """Return the HMAC key used to sign/verify persisted model artifacts."""
    secret = _read_config_secret("DATAPULSE_MODEL_SECRET")
    if secret:
        return secret.encode("utf-8")
    if is_production():
        raise RuntimeError(
            "DATAPULSE_MODEL_SECRET must be configured when ENV=production."
        )
    return b"datapulse-local-dev-model-integrity-key"


def get_allowed_origins() -> list[str]:
    """Parse comma-separated CORS allowed origins from DATAPULSE_ALLOWED_ORIGINS."""
    raw = os.getenv("DATAPULSE_ALLOWED_ORIGINS", "").strip()
    if not raw:
        return []
    return [
        origin.strip()
        for origin in raw.split(",")
        if origin.strip() and origin.strip() != "*"
    ]


def get_gemini_api_key() -> str:
    """Resolve Gemini API key from environment variables or Streamlit secrets."""
    return _read_config_secret("GEMINI_API_KEY", GEMINI_API_KEY)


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
