from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "datapulse.db"


class OrderRecord(BaseModel):
    order_id: int
    region: str = Field(min_length=2)
    category: str = Field(min_length=2)
    units_sold: int = Field(ge=1, le=500)
    unit_price: float = Field(gt=0)
    discount_pct: float = Field(ge=0.0, le=0.6)
    order_date: str


def generate_sample_data(path: Path, n_rows: int = 500) -> Path:
    """Create a realistic messy sales CSV for local testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    regions = ["North", "South", "West", "East", None]
    categories = ["Electronics", "Software", "Cloud", "Hardware"]
    dates = pd.date_range("2026-01-01", periods=180, freq="D")

    df = pd.DataFrame({
        "order_id": np.arange(1001, 1001 + n_rows),
        "region": rng.choice(regions, size=n_rows, p=[0.28, 0.25, 0.24, 0.20, 0.03]),
        "category": rng.choice(categories, size=n_rows),
        "units_sold": rng.integers(1, 25, size=n_rows),
        "unit_price": np.round(rng.uniform(450, 12000, size=n_rows), 2),
        "discount_pct": np.round(rng.uniform(0.0, 0.35, size=n_rows), 2),
        "order_date": rng.choice(dates.astype(str), size=n_rows),
    })
    # Inject a few outliers and invalid rows
    df.loc[5, "units_sold"] = 9999
    df.loc[12, "unit_price"] = -150.0
    df.to_csv(path, index=False)
    return path


def run_etl(csv_path: Path | None = None) -> dict:
    raw_path = csv_path or (DATA_DIR / "raw_orders.csv")
    if not raw_path.exists():
        generate_sample_data(raw_path)

    df = pd.read_csv(raw_path)
    total_raw = len(df)

    # Clean missing regions and enforce Pydantic schema
    df["region"] = df["region"].fillna("Unknown").astype(str)
    valid_rows = []
    rejected = 0
    for row in df.to_dict(orient="records"):
        try:
            rec = OrderRecord(**row)
            valid_rows.append(rec.model_dump())
        except ValidationError:
            rejected += 1

    clean_df = pd.DataFrame(valid_rows)
    clean_df["order_date"] = pd.to_datetime(clean_df["order_date"])
    clean_df["net_revenue"] = np.round(
        clean_df["units_sold"] * clean_df["unit_price"] * (1.0 - clean_df["discount_pct"]),
        2,
    )

    # IQR outlier capping on net_revenue
    q1, q3 = clean_df["net_revenue"].quantile([0.25, 0.75])
    upper_bound = q3 + 1.5 * (q3 - q1)
    clean_df["is_outlier"] = clean_df["net_revenue"] > upper_bound

    # Persist to SQLite and run SQL KPI aggregations
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_df["order_date"] = clean_df["order_date"].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(str(DB_PATH)) as con:
        clean_df.to_sql("orders", con, if_exists="replace", index=False)
        kpis = pd.read_sql_query("""
            SELECT
                COUNT(*) AS total_orders,
                ROUND(SUM(net_revenue), 2) AS total_revenue,
                ROUND(AVG(net_revenue), 2) AS avg_order_value,
                SUM(CASE WHEN is_outlier THEN 1 ELSE 0 END) AS outlier_count
            FROM orders
        """, con).to_dict(orient="records")[0]

        by_category = pd.read_sql_query("""
            SELECT category, COUNT(*) AS orders, ROUND(SUM(net_revenue), 2) AS revenue
            FROM orders
            GROUP BY category
            ORDER BY revenue DESC
        """, con).to_dict(orient="records")

    summary = {
        "raw_rows": total_raw,
        "valid_rows": len(clean_df),
        "rejected_rows": rejected,
        "kpis": kpis,
        "by_category": by_category,
    }
    (DATA_DIR / "etl_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_etl(), indent=2))
