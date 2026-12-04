import contextlib
import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.config import (
    DATA_DIR,
    DB_PATH,
    ETL_SUMMARY_PATH,
    RAW_CSV_PATH,
    REJECTED_CSV_PATH,
    get_logger,
)

logger = get_logger(__name__)

REQUIRED_COLUMNS = {
    "order_id",
    "region",
    "category",
    "units_sold",
    "unit_price",
    "discount_pct",
    "order_date",
}

ORDERS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    region TEXT NOT NULL,
    category TEXT NOT NULL,
    units_sold INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    discount_pct REAL NOT NULL,
    order_date TEXT NOT NULL,
    net_revenue REAL NOT NULL,
    is_outlier INTEGER NOT NULL
)
"""

UPSERT_ORDER_SQL = """
INSERT INTO orders (
    order_id, region, category, units_sold, unit_price,
    discount_pct, order_date, net_revenue, is_outlier
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(order_id) DO UPDATE SET
    region = excluded.region,
    category = excluded.category,
    units_sold = excluded.units_sold,
    unit_price = excluded.unit_price,
    discount_pct = excluded.discount_pct,
    order_date = excluded.order_date,
    net_revenue = excluded.net_revenue,
    is_outlier = excluded.is_outlier
"""


class OrderRecord(BaseModel):
    order_id: int
    region: str = Field(min_length=2)
    category: str = Field(min_length=2)
    units_sold: int = Field(ge=1, le=500)
    unit_price: float = Field(gt=0, allow_inf_nan=False)
    discount_pct: float = Field(ge=0.0, le=0.6, allow_inf_nan=False)
    order_date: str

    @field_validator("region", "category", mode="before")
    @classmethod
    def strip_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("order_date", mode="before")
    @classmethod
    def validate_iso_date(cls, value: object) -> str:
        if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
            return value.isoformat()
        if not isinstance(value, str):
            raise ValueError("order_date must be an ISO date string (YYYY-MM-DD)")
        parsed = datetime.date.fromisoformat(value.strip())
        return parsed.isoformat()


def generate_sample_data(path: Path, n_rows: int = 500) -> Path:
    """Create a realistic messy sales CSV with learnable demand signal for local testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    regions = ["North", "South", "West", "East", None]
    categories = ["Electronics", "Software", "Cloud", "Hardware"]
    dates = pd.date_range("2026-01-01", periods=180, freq="D")

    chosen_regions = rng.choice(regions, size=n_rows, p=[0.28, 0.25, 0.24, 0.20, 0.03])
    chosen_categories = rng.choice(categories, size=n_rows)
    unit_prices = np.round(rng.uniform(450, 12000, size=n_rows), 2)
    discount_pcts = np.round(rng.uniform(0.0, 0.35, size=n_rows), 2)
    chosen_dates = pd.to_datetime(rng.choice(dates, size=n_rows))

    cat_base = {"Software": 20.0, "Cloud": 16.0, "Electronics": 12.0, "Hardware": 8.0}
    reg_offset = {"North": 2.5, "West": 1.0, "East": 0.0, "South": -1.5, None: 0.0}

    expected_units = (
        np.array([cat_base[c] for c in chosen_categories])
        + np.array([reg_offset[r] for r in chosen_regions])
        - 0.00065 * unit_prices
        + 24.0 * discount_pcts
        + 1.1 * chosen_dates.month.to_numpy()
        + rng.normal(0.0, 1.8, size=n_rows)
    )
    units_sold = np.clip(np.rint(expected_units), 1, 50).astype(int)

    df = pd.DataFrame({
        "order_id": np.arange(1001, 1001 + n_rows),
        "region": chosen_regions,
        "category": chosen_categories,
        "units_sold": units_sold,
        "unit_price": unit_prices,
        "discount_pct": discount_pcts,
        "order_date": chosen_dates.strftime("%Y-%m-%d"),
    })
    # Inject a few outliers and invalid rows
    df.loc[5, "units_sold"] = 9999
    df.loc[12, "unit_price"] = -150.0
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ()))
        msg = err.get("msg", "Invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def run_etl(csv_path: str | Path | None = None, incremental: bool = False) -> dict:
    """Run the ETL pipeline from CSV to SQLite and JSON summary."""
    if csv_path is None:
        raw_path = RAW_CSV_PATH
        if not raw_path.exists():
            logger.info("Sample CSV not found; generating %s", raw_path)
            generate_sample_data(raw_path)
    else:
        raw_path = Path(csv_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"CSV file not found: {raw_path}")

    df = pd.read_csv(raw_path)
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    total_rows = int(len(df))

    # Fill missing regions before Pydantic validation
    df["region"] = df["region"].fillna("Unknown")

    valid_rows: list[dict] = []
    rejected_rows: list[dict] = []
    for row in df.to_dict(orient="records"):
        try:
            rec = OrderRecord(**row)
            valid_rows.append(rec.model_dump())
        except ValidationError as exc:
            rejected_entry = dict(row)
            rejected_entry["error_reason"] = _format_validation_error(exc)
            rejected_rows.append(rejected_entry)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if rejected_rows:
        rejected_df = pd.DataFrame(rejected_rows)
    else:
        rejected_df = pd.DataFrame(columns=[*df.columns, "error_reason"])
    rejected_df.to_csv(REJECTED_CSV_PATH, index=False, encoding="utf-8")

    if valid_rows:
        clean_df = pd.DataFrame(valid_rows)
        clean_df["order_date"] = pd.to_datetime(clean_df["order_date"]).dt.strftime("%Y-%m-%d")
        clean_df["net_revenue"] = np.round(
            clean_df["units_sold"] * clean_df["unit_price"] * (1.0 - clean_df["discount_pct"]),
            2,
        )

        # IQR outlier flagging on net_revenue (upper fence)
        q1, q3 = clean_df["net_revenue"].quantile([0.25, 0.75])
        upper_bound = q3 + 1.5 * (q3 - q1)
        clean_df["is_outlier"] = (clean_df["net_revenue"] > upper_bound).astype(int)
        records_to_write = list(
            clean_df[
                [
                    "order_id",
                    "region",
                    "category",
                    "units_sold",
                    "unit_price",
                    "discount_pct",
                    "order_date",
                    "net_revenue",
                    "is_outlier",
                ]
            ].itertuples(index=False, name=None)
        )
    else:
        records_to_write = []

    with contextlib.closing(sqlite3.connect(str(DB_PATH))) as con, con:
        if not incremental:
            con.execute("DROP TABLE IF EXISTS orders")
        con.execute(ORDERS_TABLE_SQL)
        if records_to_write:
            con.executemany(UPSERT_ORDER_SQL, records_to_write)

        kpi_row = pd.read_sql_query(
            """
            SELECT
                COALESCE(COUNT(*), 0) AS total_orders,
                COALESCE(ROUND(SUM(net_revenue), 2), 0.0) AS total_revenue,
                COALESCE(ROUND(AVG(net_revenue), 2), 0.0) AS avg_order_value,
                COALESCE(SUM(CASE WHEN is_outlier THEN 1 ELSE 0 END), 0) AS outlier_count
            FROM orders
            """,
            con,
        ).to_dict(orient="records")[0]

        kpis = {
            "total_orders": int(kpi_row["total_orders"]),
            "total_revenue": float(kpi_row["total_revenue"]),
            "avg_order_value": float(kpi_row["avg_order_value"]),
            "outlier_count": int(kpi_row["outlier_count"]),
        }

        by_category_raw = pd.read_sql_query(
            """
            SELECT
                category,
                COALESCE(COUNT(*), 0) AS orders,
                COALESCE(ROUND(SUM(net_revenue), 2), 0.0) AS revenue
            FROM orders
            GROUP BY category
            ORDER BY revenue DESC
            """,
            con,
        ).to_dict(orient="records")

        by_category = [
            {
                "category": str(row["category"]),
                "orders": int(row["orders"]),
                "revenue": float(row["revenue"]),
            }
            for row in by_category_raw
        ]

    summary = {
        "kpis": kpis,
        "by_category": by_category,
        "rejected": len(rejected_rows),
        "total_rows": total_rows,
    }
    ETL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "ETL complete: total_rows=%d valid=%d rejected=%d incremental=%s",
        total_rows,
        len(valid_rows),
        len(rejected_rows),
        incremental,
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_etl(), indent=2))
