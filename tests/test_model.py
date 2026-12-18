import json
import sqlite3

import pandas as pd
import pytest

from src.etl import ORDERS_TABLE_SQL, run_etl
from src.model import predict_demand, train_model


def _seed_orders_csv(path, n_rows: int = 12):
    rows = []
    regions = ["North", "South", "East", "West"]
    categories = ["Software", "Cloud", "Hardware", "Electronics"]
    for i in range(1, n_rows + 1):
        rows.append(
            {
                "order_id": i,
                "region": regions[i % len(regions)],
                "category": categories[i % len(categories)],
                "units_sold": 5 + (i % 10),
                "unit_price": 500.0 + i * 50.0,
                "discount_pct": 0.1,
                "order_date": f"2026-0{(i % 6) + 1}-{(i % 20) + 1:02d}",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


class TestTrainModel:
    def test_missing_db_raises_file_not_found(self, isolated_data_dir):
        with pytest.raises(FileNotFoundError, match="Database not found"):
            train_model()

    def test_fewer_than_five_rows_raises_value_error(self, isolated_data_dir):
        db_path = isolated_data_dir["DB_PATH"]
        with sqlite3.connect(db_path) as con:
            con.execute(ORDERS_TABLE_SQL)
            for i in range(1, 5):
                con.execute(
                    """
                    INSERT INTO orders (
                        order_id, region, category, units_sold, unit_price,
                        discount_pct, order_date, net_revenue, is_outlier
                    ) VALUES (?, 'North', 'Cloud', 5, 100.0, 0.0, '2026-01-10', 500.0, 0)
                    """,
                    (i,),
                )
            con.commit()

        with pytest.raises(ValueError, match="at least 5 non-outlier rows"):
            train_model()

    def test_successful_training_with_cv_and_feature_importances(
        self, isolated_data_dir, tmp_path
    ):
        csv_path = tmp_path / "train_orders.csv"
        _seed_orders_csv(csv_path, n_rows=15)
        run_etl(csv_path=csv_path)

        metrics = train_model()

        assert metrics["target"] == "units_sold"
        assert isinstance(metrics["mae"], float)
        assert isinstance(metrics["rmse"], float)
        assert isinstance(metrics["r2"], float)
        assert isinstance(metrics["cv_rmse_mean"], float)

        importances = metrics["feature_importances"]
        assert len(importances) > 0
        assert all("feature" in item and "importance" in item for item in importances)
        assert [item["importance"] for item in importances] == sorted(
            [item["importance"] for item in importances], reverse=True
        )

        assert isolated_data_dir["MODEL_PATH"].exists()
        assert isolated_data_dir["MODEL_METRICS_PATH"].exists()
        saved_metrics = json.loads(
            isolated_data_dir["MODEL_METRICS_PATH"].read_text(encoding="utf-8")
        )
        assert saved_metrics == metrics

    def test_training_between_five_and_nine_rows_sets_cv_rmse_none(
        self, isolated_data_dir, tmp_path
    ):
        csv_path = tmp_path / "small_orders.csv"
        _seed_orders_csv(csv_path, n_rows=7)
        run_etl(csv_path=csv_path)

        metrics = train_model()
        assert metrics["target"] == "units_sold"
        assert metrics["cv_rmse_mean"] is None


class TestPredictDemand:
    def test_predict_demand_output_shape_and_revenue(self, isolated_data_dir, tmp_path):
        csv_path = tmp_path / "predict_orders.csv"
        _seed_orders_csv(csv_path, n_rows=12)
        run_etl(csv_path=csv_path)
        train_model()

        result = predict_demand(
            region="North",
            category="Cloud",
            unit_price=1000.0,
            discount_pct=0.2,
            month=3,
            day_of_week=2,
        )

        assert set(result.keys()) == {"predicted_units", "estimated_net_revenue"}
        assert isinstance(result["predicted_units"], float)
        assert result["predicted_units"] >= 0.0
        expected_revenue = round(result["predicted_units"] * 1000.0 * 0.8, 2)
        assert result["estimated_net_revenue"] == expected_revenue

    def test_predict_demand_include_interval_returns_bounds(self, isolated_data_dir, tmp_path):
        csv_path = tmp_path / "predict_interval_orders.csv"
        _seed_orders_csv(csv_path, n_rows=12)
        run_etl(csv_path=csv_path)
        train_model()

        result = predict_demand(
            region="North",
            category="Cloud",
            unit_price=1000.0,
            discount_pct=0.2,
            month=3,
            day_of_week=2,
            include_interval=True,
        )

        assert set(result.keys()) == {
            "predicted_units",
            "estimated_net_revenue",
            "units_low",
            "units_high",
            "revenue_low",
            "revenue_high",
        }
        assert 1.0 <= result["units_low"] <= result["units_high"]
        assert result["revenue_low"] == round(result["units_low"] * 800.0, 2)
        assert result["revenue_high"] == round(result["units_high"] * 800.0, 2)
        assert result["revenue_low"] <= result["revenue_high"]

    def test_predict_demand_interval_fallback_without_named_steps(self):
        class _DummyModel:
            def predict(self, df):
                return [12.345]

        result = predict_demand(
            region="North",
            category="Cloud",
            unit_price=500.0,
            discount_pct=0.1,
            month=4,
            day_of_week=1,
            model=_DummyModel(),
            include_interval=True,
        )

        assert result == {
            "predicted_units": 12.35,
            "estimated_net_revenue": round(12.35 * 450.0, 2),
            "units_low": 12.35,
            "units_high": 12.35,
            "revenue_low": round(12.35 * 450.0, 2),
            "revenue_high": round(12.35 * 450.0, 2),
        }
