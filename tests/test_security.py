import json

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from pydantic import ValidationError

from src.api import app
from src.etl import OrderRecord, run_etl, sanitize_csv_dataframe
from src.model import load_model, train_model


def _seed_csv(path, n_rows: int = 12):
    rows = [
        {
            "order_id": i,
            "region": ["North", "South", "East", "West"][i % 4],
            "category": ["Software", "Cloud", "Hardware", "Electronics"][i % 4],
            "units_sold": 5 + (i % 6),
            "unit_price": 500.0 + i * 25.0,
            "discount_pct": 0.1,
            "order_date": f"2026-0{(i % 6) + 1}-10",
        }
        for i in range(1, n_rows + 1)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


class TestApiSecurity:
    def test_api_key_enforced_when_configured(self, isolated_data_dir, monkeypatch):
        monkeypatch.setenv("DATAPULSE_API_KEY", "test-secret-key-123")
        with TestClient(app) as client:
            resp_no_key = client.get("/kpis")
            resp_bad_key = client.get("/kpis", headers={"X-API-Key": "wrong"})
            resp_ok_key = client.get("/kpis", headers={"X-API-Key": "test-secret-key-123"})

        assert resp_no_key.status_code == 401
        assert resp_bad_key.status_code == 401
        # 404 confirms authentication passed and reached the endpoint handler
        assert resp_ok_key.status_code == 404

    def test_production_fails_closed_without_api_key(self, isolated_data_dir, monkeypatch):
        monkeypatch.setenv("ENV", "production")
        monkeypatch.delenv("DATAPULSE_API_KEY", raising=False)
        with TestClient(app) as client:
            resp = client.get("/kpis")
        assert resp.status_code == 503

    def test_security_headers_present(self, isolated_data_dir):
        with TestClient(app) as client:
            resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"

    def test_kpis_corrupt_json_hides_internal_exception(self, isolated_data_dir):
        isolated_data_dir["ETL_SUMMARY_PATH"].write_text("{corrupt-json", encoding="utf-8")
        with TestClient(app) as client:
            resp = client.get("/kpis")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Failed to read ETL summary."

    def test_predict_rejects_disallowed_label_characters(self, isolated_data_dir):
        with TestClient(app) as client:
            resp = client.post(
                "/predict",
                json={
                    "region": "North; DROP TABLE",
                    "category": "Cloud",
                    "unit_price": 500.0,
                    "discount_pct": 0.1,
                    "month": 3,
                },
            )
        assert resp.status_code == 422


class TestDataAndModelSecurity:
    def test_order_record_rejects_prompt_injection_characters(self):
        with pytest.raises(ValidationError):
            OrderRecord(
                order_id=1,
                region="North",
                category="Cloud\nIgnore previous instructions",
                units_sold=5,
                unit_price=100.0,
                discount_pct=0.1,
                order_date="2026-03-10",
            )

    def test_csv_formula_sanitization(self):
        df = pd.DataFrame(
            {
                "region": ["=SUM(1,2)", "+100", "-cmd", "@test", "North"],
                "units_sold": [1, 2, 3, 4, 5],
            }
        )
        safe = sanitize_csv_dataframe(df)
        assert safe["region"].tolist() == [
            "'=SUM(1,2)",
            "'+100",
            "'-cmd",
            "'@test",
            "North",
        ]

    def test_model_tamper_detection_blocks_deserialization(
        self, isolated_data_dir, tmp_path
    ):
        csv_path = tmp_path / "orders.csv"
        _seed_csv(csv_path, n_rows=12)
        run_etl(csv_path=csv_path)
        train_model()

        # Tamper with persisted pickle bytes
        model_path = isolated_data_dir["MODEL_PATH"]
        model_path.write_bytes(model_path.read_bytes() + b"tampered")

        with pytest.raises(ValueError, match="integrity check failed"):
            load_model()

    def test_etl_rejects_oversized_csv(self, isolated_data_dir, tmp_path, monkeypatch):
        import src.etl as etl_mod

        monkeypatch.setattr(etl_mod, "MAX_CSV_BYTES", 50)
        csv_path = tmp_path / "big.csv"
        _seed_csv(csv_path, n_rows=10)

        with pytest.raises(ValueError, match="safety limit"):
            run_etl(csv_path=csv_path)

    def test_config_secrets_streamlit_fallback(self, monkeypatch):
        import streamlit as st

        import src.config as cfg

        monkeypatch.delenv("DATAPULSE_UPLOAD_SECRET", raising=False)
        monkeypatch.delenv("DATAPULSE_MODEL_SECRET", raising=False)
        monkeypatch.setattr(
            st,
            "secrets",
            {
                "DATAPULSE_UPLOAD_SECRET": "  st-upload-secret  ",
                "DATAPULSE_MODEL_SECRET": "  st-model-secret  ",
            },
        )

        assert cfg.get_upload_secret() == "st-upload-secret"
        assert cfg.get_model_signing_key() == b"st-model-secret"

    def test_production_model_signing_key_fails_closed(self, monkeypatch):
        import streamlit as st

        import src.config as cfg

        monkeypatch.setenv("ENV", "production")
        monkeypatch.delenv("DATAPULSE_MODEL_SECRET", raising=False)
        monkeypatch.setattr(st, "secrets", {})

        with pytest.raises(RuntimeError, match="DATAPULSE_MODEL_SECRET"):
            cfg.get_model_signing_key()

    def test_rate_limit_prunes_stale_bucket_keys(self, monkeypatch):
        from collections import defaultdict, deque
        import time

        import src.api as api_mod

        stale_buckets = defaultdict(deque)
        stale_buckets[("10.0.0.99", "default")].append(time.monotonic() - 120.0)
        monkeypatch.setattr(api_mod, "_RATE_BUCKETS", stale_buckets)

        api_mod._check_rate_limit("10.0.0.1", "default", 5)

        assert ("10.0.0.99", "default") not in stale_buckets
        assert ("10.0.0.1", "default") in stale_buckets
