from pathlib import Path
import json
import pickle
import sqlite3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "datapulse.db"
MODEL_PATH = DATA_DIR / "revenue_model.pkl"


def train_model() -> dict:
    with sqlite3.connect(str(DB_PATH)) as con:
        df = pd.read_sql_query("SELECT * FROM orders WHERE NOT is_outlier", con)

    df["month"] = pd.to_datetime(df["order_date"]).dt.month
    features = ["region", "category", "units_sold", "unit_price", "discount_pct", "month"]
    X = df[features]
    y = df["net_revenue"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["region", "category"]),
            ("num", "passthrough", ["units_sold", "unit_price", "discount_pct", "month"]),
        ]
    )

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestRegressor(n_estimators=120, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "rmse": round(float(root_mean_squared_error(y_test, preds)), 2),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    (DATA_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_model(), indent=2))
