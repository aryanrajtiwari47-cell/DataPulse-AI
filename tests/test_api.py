import json

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.api import app
from src.etl import run_etl
from src.model import train_model


def _train_temp_model(isolated_data_dir, tmp_path):
    csv_path = tmp_path / "api_orders.csv"
    rows = []
    regions = ["North", "South", "East", "West"]
    categories = ["Software", "Cloud", "Hardware", "Electronics"]
    for i in range(1, 13):
        rows.append(
            {
                "order_id": i,
                "region": regions[i % len(regions)],
                "category": categories[i % len(categories)],
                "units_sold": 4 + (i % 8),
                "unit_price": 400.0 + i * 25.0,
                "discount_pct": 0.1,
                "order_date": f"2026-0{(i % 6) + 1}-10",
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    run_etl(csv_path=csv_path)
    train_model()


class TestHealthEndpoint:
    def test_health_without_model(self, isolated_data_dir):
        with TestClient(app) as client:
            resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "model_loaded": False}

    def test_health_with_model(self, isolated_data_dir, tmp_path):
        _train_temp_model(isolated_data_dir, tmp_path)
        with TestClient(app) as client:
            resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "model_loaded": True}


class TestKpisEndpoint:
    def test_kpis_returns_404_when_missing(self, isolated_data_dir):
        with TestClient(app) as client:
            resp = client.get("/kpis")
        assert resp.status_code == 404

    def test_kpis_returns_200_when_present(self, isolated_data_dir):
        payload = {
            "kpis": {
                "total_orders": 10,
                "total_revenue": 5000.0,
                "avg_order_value": 500.0,
                "outlier_count": 0,
            },
            "by_category": [{"category": "Cloud", "orders": 10, "revenue": 5000.0}],
            "rejected": 0,
            "total_rows": 10,
        }
        isolated_data_dir["ETL_SUMMARY_PATH"].write_text(
            json.dumps(payload), encoding="utf-8"
        )

        with TestClient(app) as client:
            resp = client.get("/kpis")
        assert resp.status_code == 200
        assert resp.json() == payload


class TestInsightsEndpoint:
    def test_insights_returns_offline_summary_when_missing(self, isolated_data_dir, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with TestClient(app) as client:
            resp = client.get("/insights")
        assert resp.status_code == 200
        body = resp.json()
        assert "summary" in body
        assert "No ETL summary or model metrics available yet" in body["summary"]


class TestPredictEndpoint:
    def test_predict_returns_503_when_model_missing(self, isolated_data_dir):
        with TestClient(app) as client:
            resp = client.post(
                "/predict",
                json={
                    "region": "North",
                    "category": "Cloud",
                    "unit_price": 500.0,
                    "discount_pct": 0.1,
                    "month": 3,
                    "day_of_week": 1,
                },
            )
        assert resp.status_code == 503

    def test_predict_returns_200_when_model_loaded(self, isolated_data_dir, tmp_path):
        _train_temp_model(isolated_data_dir, tmp_path)
        with TestClient(app) as client:
            resp = client.post(
                "/predict",
                json={
                    "region": "North",
                    "category": "Cloud",
                    "unit_price": 1000.0,
                    "discount_pct": 0.2,
                    "month": 4,
                    "day_of_week": 2,
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"predicted_units", "estimated_net_revenue"}
        assert data["predicted_units"] >= 1.0
        assert isinstance(data["estimated_net_revenue"], float)
        assert data["estimated_net_revenue"] > 0.0

    @pytest.mark.parametrize(
        "bad_payload",
        [
            {
                "region": "   ",
                "category": "Cloud",
                "unit_price": 500.0,
                "discount_pct": 0.1,
                "month": 3,
            },
            {
                "region": "North",
                "category": "X",
                "unit_price": 500.0,
                "discount_pct": 0.1,
                "month": 3,
            },
            {
                "region": "North",
                "category": "Cloud",
                "unit_price": 0.0,
                "discount_pct": 0.1,
                "month": 3,
            },
            {
                "region": "North",
                "category": "Cloud",
                "unit_price": 500.0,
                "discount_pct": 0.75,
                "month": 3,
            },
            {
                "region": "North",
                "category": "Cloud",
                "unit_price": 500.0,
                "discount_pct": 0.1,
                "month": 13,
            },
            {
                "region": "North",
                "category": "Cloud",
                "unit_price": 500.0,
                "discount_pct": 0.1,
                "month": 3,
                "day_of_week": 7,
            },
        ],
    )
    def test_predict_returns_422_on_invalid_bounds(self, isolated_data_dir, bad_payload):
        with TestClient(app) as client:
            resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422

    @pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
    def test_predict_returns_422_on_nan_or_inf(self, isolated_data_dir, bad_token):
        raw_body = (
            '{"region": "North", "category": "Cloud", '
            f'"unit_price": {bad_token}, "discount_pct": 0.1, "month": 3}}'
        )
        with TestClient(app) as client:
            resp = client.post(
                "/predict",
                content=raw_body,
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 422
