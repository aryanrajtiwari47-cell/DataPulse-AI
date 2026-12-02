from pathlib import Path
import json
import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from src.ai_summary import generate_insights

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
app = FastAPI(title="DataPulse AI API", version="1.0.0")


class PredictRequest(BaseModel):
    region: str
    category: str
    units_sold: int
    unit_price: float
    discount_pct: float
    month: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/kpis")
def kpis():
    return json.loads((DATA_DIR / "etl_summary.json").read_text())


@app.get("/insights")
def insights():
    return {"summary": generate_insights()}


@app.post("/predict")
def predict(req: PredictRequest):
    with open(DATA_DIR / "revenue_model.pkl", "rb") as f:
        model = pickle.load(f)
    df = pd.DataFrame([req.model_dump()])
    pred = float(model.predict(df)[0])
    return {"predicted_net_revenue": round(pred, 2)}
