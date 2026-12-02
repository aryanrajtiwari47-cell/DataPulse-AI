from pathlib import Path
import json
import os

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def generate_insights() -> str:
    etl = json.loads((DATA_DIR / "etl_summary.json").read_text())
    metrics = json.loads((DATA_DIR / "model_metrics.json").read_text())

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        top_cat = etl["by_category"][0]
        return (
            f"Processed {etl['valid_rows']} valid orders ({etl['rejected_rows']} rejected). "
            f"Total revenue is {etl['kpis']['total_revenue']:,.2f} with top category "
            f"{top_cat['category']} ({top_cat['revenue']:,.2f}). "
            f"Revenue model achieved R2={metrics['r2']} and MAE={metrics['mae']}."
        )

    from google import genai

    client = genai.Client(api_key=api_key)
    prompt = (
        "Summarize these ETL KPIs and ML model metrics in 3 concise bullet points for a data team:\n"
        f"ETL: {json.dumps(etl)}\nModel: {json.dumps(metrics)}"
    )
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text or "No summary generated."


if __name__ == "__main__":
    print(generate_insights())
