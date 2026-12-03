from contextlib import asynccontextmanager
import json
import math
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from src.ai_summary import generate_insights
from src.config import ETL_SUMMARY_PATH, MODEL_PATH, get_logger
from src.model import load_model

logger = get_logger(__name__)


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


app = FastAPI(title="DataPulse AI API", version="1.0.0", lifespan=lifespan)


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
    region: str = Field(..., min_length=2)
    category: str = Field(..., min_length=2)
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
        return stripped


@app.get("/health")
def health():
    model_loaded = getattr(app.state, "model", None) is not None
    return {"status": "ok", "model_loaded": model_loaded}


@app.get("/kpis")
def kpis():
    if not ETL_SUMMARY_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="ETL summary not found. Run the ETL pipeline first.",
        )
    try:
        return json.loads(ETL_SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read ETL summary: {exc}",
        ) from exc


@app.get("/insights")
def insights():
    return {"summary": generate_insights()}


@app.post("/predict")
def predict(req: PredictRequest):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found. Train the model first.",
        )

    features = pd.DataFrame(
        [
            {
                "region": req.region,
                "category": req.category,
                "unit_price": req.unit_price,
                "discount_pct": req.discount_pct,
                "month": req.month,
                "day_of_week": req.day_of_week,
            }
        ]
    )
    predicted_units = max(1.0, float(model.predict(features)[0]))
    estimated_net_revenue = round(
        predicted_units * req.unit_price * (1.0 - req.discount_pct), 2
    )
    return {
        "predicted_units": round(predicted_units, 2),
        "estimated_net_revenue": estimated_net_revenue,
    }
