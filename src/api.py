from collections import defaultdict, deque
from contextlib import asynccontextmanager
import hmac
import json
import math
import os
from pathlib import Path
import re
import threading
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.ai_summary import generate_insights
from src.config import (
    ETL_SUMMARY_PATH,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    get_allowed_origins,
    get_api_key,
    get_gemini_api_key,
    get_logger,
    is_production,
)
from src.model import load_model, predict_demand

logger = get_logger(__name__)

_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9 &/_-]+$")
_RATE_LIMIT_LOCK = threading.Lock()
_RATE_BUCKETS: dict[tuple[str, str], deque[float]] = defaultdict(deque)
_INSIGHTS_CACHE: dict[str, object] = {"key": None, "summary": None}


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _check_rate_limit(client_ip: str, bucket: str, max_per_minute: int) -> None:
    now = time.monotonic()
    cutoff = now - 60.0
    key = (client_ip, bucket)
    with _RATE_LIMIT_LOCK:
        stale_keys = []
        for bucket_key, bucket_dq in _RATE_BUCKETS.items():
            while bucket_dq and bucket_dq[0] < cutoff:
                bucket_dq.popleft()
            if not bucket_dq and bucket_key != key:
                stale_keys.append(bucket_key)
        for stale_key in stale_keys:
            del _RATE_BUCKETS[stale_key]

        dq = _RATE_BUCKETS[key]
        if len(dq) >= max_per_minute:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before retrying.",
            )
        dq.append(now)


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce API key auth whenever DATAPULSE_API_KEY is configured or ENV=production."""
    expected_key = get_api_key()
    if is_production() and not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured for production.",
        )
    if expected_key:
        if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key.",
            )


def _rate_limit_default(request: Request) -> None:
    limit = int(os.getenv("DATAPULSE_RATE_LIMIT_PER_MIN", "60"))
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip, "default", max(1, limit))


def _rate_limit_insights(request: Request) -> None:
    limit = int(os.getenv("DATAPULSE_INSIGHTS_LIMIT_PER_MIN", "10"))
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip, "insights", max(1, limit))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the demand forecasting model once at startup."""
    if MODEL_PATH.exists():
        try:
            app.state.model = load_model()
            logger.info("Loaded model from %s", MODEL_PATH)
        except Exception as exc:
            logger.warning("Failed to load model from %s: %s", MODEL_PATH, exc)
            app.state.model = None
    else:
        logger.info("Model artifact not found at %s; starting without model.", MODEL_PATH)
        app.state.model = None
    yield


_prod = is_production()
app = FastAPI(
    title="DataPulse AI API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if _prod else "/docs",
    redoc_url=None if _prod else "/redoc",
    openapi_url=None if _prod else "/openapi.json",
)

allowed_origins = get_allowed_origins()
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"
    return response


def _sanitize_json_value(value):
    """Convert non-finite floats (nan/inf) to strings so JSONResponse can serialize them."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    sanitized = _sanitize_json_value(exc.errors())
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(sanitized)})


class PredictRequest(BaseModel):
    region: str = Field(..., min_length=2, max_length=50)
    category: str = Field(..., min_length=2, max_length=50)
    unit_price: float = Field(..., gt=0, allow_inf_nan=False)
    discount_pct: float = Field(..., ge=0.0, le=0.6, allow_inf_nan=False)
    month: int = Field(..., ge=1, le=12)
    day_of_week: int = Field(default=0, ge=0, le=6)

    @field_validator("region", "category")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 2:
            raise ValueError("Must be at least 2 non-whitespace characters.")
        if not _SAFE_LABEL_RE.match(stripped):
            raise ValueError(
                "Contains disallowed characters; use letters, numbers, spaces, or &/_-"
            )
        return stripped


@app.get("/health")
def health():
    model_loaded = getattr(app.state, "model", None) is not None
    return {"status": "ok", "model_loaded": model_loaded}


@app.get("/kpis", dependencies=[Depends(verify_api_key), Depends(_rate_limit_default)])
def kpis():
    if not ETL_SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="ETL summary not found. Run the ETL pipeline first.",
        )
    try:
        return json.loads(ETL_SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Failed to read ETL summary: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Failed to read ETL summary.",
        ) from exc


@app.get("/insights", dependencies=[Depends(verify_api_key), Depends(_rate_limit_insights)])
def insights():
    cache_key = (
        str(ETL_SUMMARY_PATH),
        _file_mtime(ETL_SUMMARY_PATH),
        str(MODEL_METRICS_PATH),
        _file_mtime(MODEL_METRICS_PATH),
        bool(get_gemini_api_key()),
    )
    if _INSIGHTS_CACHE["key"] == cache_key and _INSIGHTS_CACHE["summary"] is not None:
        return {"summary": _INSIGHTS_CACHE["summary"]}

    summary = generate_insights()
    _INSIGHTS_CACHE["key"] = cache_key
    _INSIGHTS_CACHE["summary"] = summary
    return {"summary": summary}


@app.post("/predict", dependencies=[Depends(verify_api_key), Depends(_rate_limit_default)])
def predict(req: PredictRequest):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found. Train the model first.",
        )

    return predict_demand(
        region=req.region,
        category=req.category,
        unit_price=req.unit_price,
        discount_pct=req.discount_pct,
        month=req.month,
        day_of_week=req.day_of_week,
        model=model,
    )
