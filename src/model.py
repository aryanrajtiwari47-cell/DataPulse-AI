import contextlib
import json
import sqlite3

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    DATA_DIR,
    DB_PATH,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    get_logger,
)

logger = get_logger(__name__)

CATEGORICAL_FEATURES = ["region", "category"]
NUMERIC_FEATURES = ["unit_price", "discount_pct", "month", "day_of_week"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "units_sold"


def train_model() -> dict:
    """Train demand forecasting model targeting units_sold and save artifacts."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Run ETL first.")

    with contextlib.closing(sqlite3.connect(str(DB_PATH))) as con:
        table_exists = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='orders'"
        ).fetchone()
        if table_exists is None:
            raise ValueError("Table 'orders' does not exist in database. Run ETL first.")

        df = pd.read_sql_query("SELECT * FROM orders WHERE NOT is_outlier", con)

    if len(df) < 5:
        raise ValueError(
            f"Need at least 5 non-outlier rows to train model, got {len(df)}."
        )

    order_dates = pd.to_datetime(df["order_date"])
    df["month"] = order_dates.dt.month
    df["day_of_week"] = order_dates.dt.day_of_week

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestRegressor(n_estimators=120, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    cv_rmse_mean: float | None = None
    if len(df) >= 10:
        cv_scores = cross_val_score(
            pipeline, X, y, cv=5, scoring="neg_root_mean_squared_error"
        )
        cv_rmse_mean = round(float(-cv_scores.mean()), 2)

    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    importances = pipeline.named_steps["rf"].feature_importances_
    feature_importances = sorted(
        [
            {"feature": str(name), "importance": round(float(imp), 4)}
            for name, imp in zip(feature_names, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    metrics = {
        "target": TARGET,
        "mae": round(float(mean_absolute_error(y_test, preds)), 2),
        "rmse": round(float(root_mean_squared_error(y_test, preds)), 2),
        "r2": round(float(r2_score(y_test, preds)), 4),
        "cv_rmse_mean": cv_rmse_mean,
        "feature_importances": feature_importances,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    MODEL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(
        "Model trained: target=%s rmse=%.2f cv_rmse_mean=%s",
        TARGET,
        metrics["rmse"],
        metrics["cv_rmse_mean"],
    )
    return metrics


def load_model():
    """Load the persisted demand forecasting pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Train model first."
        )
    return joblib.load(MODEL_PATH)


def predict_demand(
    region: str,
    category: str,
    unit_price: float,
    discount_pct: float,
    month: int,
    day_of_week: int = 0,
    model=None,
) -> dict:
    """Predict units_sold and estimated_net_revenue for a single order scenario."""
    active_model = model if model is not None else load_model()
    input_df = pd.DataFrame([
        {
            "region": region,
            "category": category,
            "unit_price": float(unit_price),
            "discount_pct": float(discount_pct),
            "month": int(month),
            "day_of_week": int(day_of_week),
        }
    ])
    predicted_units = round(float(max(1.0, active_model.predict(input_df)[0])), 2)
    estimated_net_revenue = round(
        predicted_units * float(unit_price) * (1.0 - float(discount_pct)), 2
    )
    return {
        "predicted_units": predicted_units,
        "estimated_net_revenue": estimated_net_revenue,
    }


if __name__ == "__main__":
    print(json.dumps(train_model(), indent=2))
