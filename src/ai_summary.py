import json
import os
from pathlib import Path
from src.config import ETL_SUMMARY_PATH, GEMINI_API_KEY, MODEL_METRICS_PATH, get_logger

logger = get_logger(__name__)


def _load_json(path: Path) -> dict | None:
    """Safely load a JSON file, returning None if missing or invalid."""
    if not path.exists():
        logger.warning("Artifact not found: %s", path)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read JSON from %s: %s", path, exc)
        return None


def _build_offline_summary(etl: dict | None, metrics: dict | None) -> str:
    """Build a deterministic summary when Gemini is unavailable or unconfigured."""
    if etl is None and metrics is None:
        return (
            "No ETL summary or model metrics available yet. "
            "Run the ETL and model training pipelines first."
        )

    parts: list[str] = []
    if etl is not None:
        kpis = etl.get("kpis") or {}
        valid_orders = kpis.get("total_orders")
        if valid_orders is None:
            valid_orders = etl.get("valid_rows", 0)
        rejected = etl.get("rejected", etl.get("rejected_rows", 0))
        total_revenue = kpis.get("total_revenue")
        rev_str = f"₹{total_revenue:,.2f}" if total_revenue is not None else "N/A"

        by_category = etl.get("by_category") or []
        cat_part = ""
        if by_category:
            top_cat = by_category[0]
            cat_name = top_cat.get("category", "Unknown")
            cat_rev = top_cat.get("revenue")
            cat_rev_str = f"₹{cat_rev:,.2f}" if cat_rev is not None else "N/A"
            cat_part = f" with top category {cat_name} ({cat_rev_str})"

        parts.append(
            f"Processed {valid_orders or 0} valid orders ({rejected or 0} rejected). "
            f"Total revenue is {rev_str}{cat_part}."
        )
    else:
        parts.append("ETL summary is unavailable.")

    if metrics is not None:
        target = metrics.get("target", "units_sold")
        r2 = metrics.get("r2")
        mae = metrics.get("mae")
        cv_rmse = metrics.get("cv_rmse_mean")
        r2_str = f"{r2}" if r2 is not None else "N/A"
        mae_str = f"{mae}" if mae is not None else "N/A"
        cv_str = f", CV RMSE={cv_rmse}" if cv_rmse is not None else ""
        parts.append(
            f"Demand model ({target}) achieved R2={r2_str}, MAE={mae_str}{cv_str}."
        )
    else:
        parts.append("Model metrics are unavailable.")

    return " ".join(parts)


def generate_insights() -> str:
    """Generate an executive summary from ETL KPIs and model metrics."""
    etl = _load_json(ETL_SUMMARY_PATH)
    metrics = _load_json(MODEL_METRICS_PATH)

    if etl is None and metrics is None:
        return _build_offline_summary(etl, metrics)

    env_key = os.getenv("GEMINI_API_KEY")
    api_key = (env_key if env_key is not None else (GEMINI_API_KEY or "")).strip()
    if not api_key:
        return _build_offline_summary(etl, metrics)

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = (
            "Summarize these ETL KPIs and ML model metrics in 3 concise bullet points for a data team:\n"
            f"ETL: {json.dumps(etl)}\nModel: {json.dumps(metrics)}"
        )
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return (response.text or "").strip() or _build_offline_summary(etl, metrics)
    except Exception as exc:
        logger.warning("Gemini generation failed, falling back to offline summary: %s", exc)
        return _build_offline_summary(etl, metrics)


if __name__ == "__main__":
    print(generate_insights())
