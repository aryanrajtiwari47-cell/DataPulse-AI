import json
import math
import sqlite3

import pandas as pd
import pytest
from pydantic import ValidationError

from src.etl import OrderRecord, run_etl


class TestOrderRecord:
    def test_valid_record_strips_whitespace(self):
        rec = OrderRecord(
            order_id=101,
            region="  North  ",
            category=" Software ",
            units_sold=5,
            unit_price=1200.50,
            discount_pct=0.15,
            order_date="2026-03-10",
        )
        assert rec.region == "North"
        assert rec.category == "Software"
        assert rec.order_date == "2026-03-10"

    @pytest.mark.parametrize("bad_price", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_nan_and_inf_unit_price(self, bad_price):
        with pytest.raises(ValidationError):
            OrderRecord(
                order_id=102,
                region="North",
                category="Cloud",
                units_sold=2,
                unit_price=bad_price,
                discount_pct=0.1,
                order_date="2026-03-10",
            )

    @pytest.mark.parametrize("bad_discount", [math.nan, math.inf, -math.inf])
    def test_rejects_nan_and_inf_discount(self, bad_discount):
        with pytest.raises(ValidationError):
            OrderRecord(
                order_id=103,
                region="South",
                category="Hardware",
                units_sold=3,
                unit_price=500.0,
                discount_pct=bad_discount,
                order_date="2026-03-10",
            )

    @pytest.mark.parametrize("bad_date", ["2026/03/10", "not-a-date", "2026-13-45", 20260310])
    def test_rejects_bad_date(self, bad_date):
        with pytest.raises(ValidationError):
            OrderRecord(
                order_id=104,
                region="East",
                category="Electronics",
                units_sold=1,
                unit_price=100.0,
                discount_pct=0.0,
                order_date=bad_date,
            )

    @pytest.mark.parametrize("field", ["region", "category"])
    def test_rejects_whitespace_only_region_or_category(self, field):
        payload = {
            "order_id": 105,
            "region": "West",
            "category": "Cloud",
            "units_sold": 4,
            "unit_price": 250.0,
            "discount_pct": 0.05,
            "order_date": "2026-03-10",
        }
        payload[field] = "   "
        with pytest.raises(ValidationError):
            OrderRecord(**payload)


class TestRunEtl:
    def test_missing_columns_raises_value_error(self, isolated_data_dir, tmp_path):
        bad_csv = tmp_path / "missing_cols.csv"
        pd.DataFrame({"order_id": [1], "region": ["North"]}).to_csv(bad_csv, index=False)

        with pytest.raises(ValueError, match="Missing required columns"):
            run_etl(csv_path=bad_csv)

    def test_all_invalid_rows_quarantined_to_rejected_csv(self, isolated_data_dir, tmp_path):
        csv_path = tmp_path / "all_invalid.csv"
        pd.DataFrame(
            [
                {
                    "order_id": 1,
                    "region": "   ",
                    "category": "Cloud",
                    "units_sold": 2,
                    "unit_price": 100.0,
                    "discount_pct": 0.1,
                    "order_date": "2026-01-01",
                },
                {
                    "order_id": 2,
                    "region": "North",
                    "category": "Software",
                    "units_sold": 0,
                    "unit_price": -50.0,
                    "discount_pct": 0.1,
                    "order_date": "bad-date",
                },
            ]
        ).to_csv(csv_path, index=False)

        summary = run_etl(csv_path=csv_path)

        assert summary["total_rows"] == 2
        assert summary["rejected"] == 2
        assert summary["kpis"] == {
            "total_orders": 0,
            "total_revenue": 0.0,
            "avg_order_value": 0.0,
            "outlier_count": 0,
        }
        assert summary["by_category"] == []

        rejected_df = pd.read_csv(isolated_data_dir["REJECTED_CSV_PATH"])
        assert len(rejected_df) == 2
        assert "error_reason" in rejected_df.columns
        assert rejected_df["error_reason"].notna().all()

        saved_summary = json.loads(
            isolated_data_dir["ETL_SUMMARY_PATH"].read_text(encoding="utf-8")
        )
        assert saved_summary == summary

    def test_outlier_flagging(self, isolated_data_dir, tmp_path):
        csv_path = tmp_path / "outliers.csv"
        rows = [
            {
                "order_id": idx,
                "region": "North",
                "category": "Software",
                "units_sold": 2,
                "unit_price": 100.0,
                "discount_pct": 0.0,
                "order_date": "2026-01-05",
            }
            for idx in range(1, 10)
        ]
        # Extreme high net_revenue order (500 * 10000 = 5,000,000)
        rows.append(
            {
                "order_id": 99,
                "region": "West",
                "category": "Hardware",
                "units_sold": 500,
                "unit_price": 10000.0,
                "discount_pct": 0.0,
                "order_date": "2026-01-06",
            }
        )
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        summary = run_etl(csv_path=csv_path)

        assert summary["kpis"]["total_orders"] == 10
        assert summary["kpis"]["outlier_count"] == 1

        with sqlite3.connect(isolated_data_dir["DB_PATH"]) as con:
            outlier_ids = [
                row[0]
                for row in con.execute(
                    "SELECT order_id FROM orders WHERE is_outlier = 1"
                ).fetchall()
            ]
        assert outlier_ids == [99]

    def test_incremental_upsert_on_order_id(self, isolated_data_dir, tmp_path):
        initial_csv = tmp_path / "batch1.csv"
        pd.DataFrame(
            [
                {
                    "order_id": 1,
                    "region": "North",
                    "category": "Cloud",
                    "units_sold": 2,
                    "unit_price": 100.0,
                    "discount_pct": 0.0,
                    "order_date": "2026-02-01",
                },
                {
                    "order_id": 2,
                    "region": "South",
                    "category": "Software",
                    "units_sold": 3,
                    "unit_price": 200.0,
                    "discount_pct": 0.0,
                    "order_date": "2026-02-02",
                },
            ]
        ).to_csv(initial_csv, index=False)

        run_etl(csv_path=initial_csv, incremental=False)

        update_csv = tmp_path / "batch2.csv"
        pd.DataFrame(
            [
                {
                    "order_id": 2,
                    "region": "South",
                    "category": "Software",
                    "units_sold": 5,
                    "unit_price": 200.0,
                    "discount_pct": 0.1,
                    "order_date": "2026-02-02",
                },
                {
                    "order_id": 3,
                    "region": "East",
                    "category": "Hardware",
                    "units_sold": 1,
                    "unit_price": 500.0,
                    "discount_pct": 0.0,
                    "order_date": "2026-02-03",
                },
            ]
        ).to_csv(update_csv, index=False)

        summary = run_etl(csv_path=update_csv, incremental=True)

        assert summary["kpis"]["total_orders"] == 3
        with sqlite3.connect(isolated_data_dir["DB_PATH"]) as con:
            rows = con.execute(
                "SELECT order_id, units_sold, net_revenue FROM orders ORDER BY order_id"
            ).fetchall()

        assert rows == [
            (1, 2, 200.0),
            (2, 5, 900.0),
            (3, 1, 500.0),
        ]
