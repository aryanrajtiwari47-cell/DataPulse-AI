import contextlib
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3

import joblib
import numpy as np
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
    get_model_signing_key,
)

logger = get_logger(__name__)

CATEGORICAL_FEATURES = ["region", "category"]
NUMERIC_FEATURES = ["unit_price", "discount_pct", "month", "day_of_week"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "units_sold"


def _signature_path(model_path: Path) -> Path:
    return model_path.with_suffix(model_path.suffix + ".sha256")


def _compute_model_hmac(model_path: Path) -> str:
    return hmac.new(
        get_model_signing_key(),
        model_path.read_bytes(),
        hashlib.sha256,
    ).hexdigest()


def train_model() -> dict:
    """Train demand forecasting model targeting units_sold and save signed artifacts."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Run ETL first.")

    with contextlib.closing(sqlite3.connect(str(DB_PATH), timeout=15.0)) as con:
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
    _signature_path(MODEL_PATH).write_text(_compute_model_hmac(MODEL_PATH), encoding="utf-8")
    MODEL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(
        "Model trained: target=%s rmse=%.2f cv_rmse_mean=%s",
        TARGET,
        metrics["rmse"],
        metrics["cv_rmse_mean"],
    )
    return metrics


def load_model():
    """Verify HMAC integrity signature and load the persisted demand forecasting pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Train model first."
        )

    sig_file = _signature_path(MODEL_PATH)
    if not sig_file.exists():
        raise ValueError(
            "Model integrity signature missing. Retrain the model to regenerate a signed artifact."
        )

    expected_sig = sig_file.read_text(encoding="utf-8").strip()
    actual_sig = _compute_model_hmac(MODEL_PATH)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError(
            "Model integrity check failed; refusing to deserialize an unverified pickle artifact."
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
    include_interval: bool = False,
) -> dict:
    """Predict units_sold and estimated_net_revenue (optionally with an 80% tree interval)."""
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
    net_unit_price = float(unit_price) * (1.0 - float(discount_pct))
    estimated_net_revenue = round(predicted_units * net_unit_price, 2)

    result = {
        "predicted_units": predicted_units,
        "estimated_net_revenue": estimated_net_revenue,
    }
    if not include_interval:
        return result

    units_low = predicted_units
    units_high = predicted_units
    try:
        prep = active_model.named_steps["prep"]
        rf = active_model.named_steps["rf"]
        transformed = prep.transform(input_df)
        tree_preds = np.array([tree.predict(transformed)[0] for tree in rf.estimators_])
        units_low = round(float(max(1.0, np.percentile(tree_preds, 10))), 2)
        units_high = round(float(max(units_low, np.percentile(tree_preds, 90))), 2)
    except Exception:
        pass

    result.update(
        {
            "units_low": units_low,
            "units_high": units_high,
            "revenue_low": round(units_low * net_unit_price, 2),
            "revenue_high": round(units_high * net_unit_price, 2),
        }
    )
    return result


if __name__ == "__main__":
    print(json.dumps(train_model(), indent=2))
