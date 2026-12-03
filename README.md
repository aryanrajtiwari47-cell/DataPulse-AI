<div align="center">

# DataPulse AI

### Automated ETL, SQLite Analytics, Demand Forecasting & Gemini Executive Insights

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Gemini API](https://img.shields.io/badge/Gemini_2.5_Flash-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-38_Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)

An end-to-end data engineering and ML pipeline that validates raw sales CSVs with Pydantic, quarantines malformed records, persists clean orders to SQLite, forecasts `units_sold` demand with Random Forest + 5-fold CV, and serves interactive dashboards, REST endpoints, and AI executive summaries.

</div>

---

## Live Analytics & Model Visuals

<p align="center">
  <img src="assets/category_revenue_pulse.gif" alt="Category Revenue Pulse" width="49%" />
  <img src="assets/feature_importance_anim.gif" alt="Feature Importances" width="49%" />
</p>

![Category Revenue Pulse](assets/category_revenue_pulse.gif)

![Feature Importances](assets/feature_importance_anim.gif)

---

## Architecture

```mermaid
flowchart LR
    A["Raw Orders CSV"] --> B["ETL & Pydantic Validation (src/etl.py)"]
    B -->|"Invalid Rows"| C["Quarantine CSV (data/rejected_orders.csv)"]
    B -->|"Valid + IQR Outliers"| D["SQLite DB (data/datapulse.db)"]
    D -->|"SQL KPIs"| E["ETL Summary (data/etl_summary.json)"]
    D -->|"Non-Outlier Orders"| F["Demand Model Training (src/model.py)"]
    F --> G["Model & Metrics (demand_model.pkl / model_metrics.json)"]
    E --> H["Gemini AI Insights (src/ai_summary.py)"]
    G --> H
    E --> I["FastAPI Service (src/api.py)"]
    G --> I
    H --> I
    D --> J["Streamlit Dashboard (app.py)"]
    I --> J
```

---

## Pipeline Modules

| Module | Responsibility | Key Exports / Artifacts |
| :--- | :--- | :--- |
| `src/config.py` | Centralized paths, env config, structured logging | `DATA_DIR`, `DB_PATH`, `ETL_SUMMARY_PATH`, `MODEL_PATH`, `MODEL_METRICS_PATH`, `REJECTED_CSV_PATH`, `get_logger` |
| `src/etl.py` | CSV ingestion, Pydantic validation, quarantine, IQR outlier flagging, SQLite upsert | `OrderRecord`, `generate_sample_data`, `run_etl(csv_path, incremental)` |
| `src/model.py` | Random Forest demand forecasting (`units_sold`), 5-fold CV, feature importances | `train_model()`, `load_model()`, `predict_demand(...)`, `data/demand_model.pkl` |
| `src/ai_summary.py` | Executive summary via Gemini `gemini-2.5-flash` with deterministic offline fallback | `generate_insights()` |
| `src/api.py` | FastAPI REST service with `lifespan` model loading & NaN-safe validation | `app`, `PredictRequest`, `/health`, `/kpis`, `/insights`, `/predict` |
| `app.py` | Interactive Streamlit + Plotly dashboard with CSV upload, filters & 3 tabs | Overview, Data & Quality, Demand Prediction |

---

## API Endpoints

| Method | Endpoint | Description | Error Handling |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Service status & whether `app.state.model` is loaded | Always `200 OK` |
| `GET` | `/kpis` | Returns `data/etl_summary.json` KPIs and category breakdown | `404` if ETL summary missing |
| `GET` | `/insights` | Returns Gemini or offline executive summary | Graceful fallback if artifacts/API key missing |
| `POST` | `/predict` | Forecasts `predicted_units` and `estimated_net_revenue` | `422` on invalid bounds/`NaN`/`Inf`; `503` if model missing |

---

## ETL & Model Metrics

| Metric Category | Metric | Observed Value |
| :--- | :--- | :--- |
| **ETL Ingestion** | Total Raw Rows | `500` |
| **ETL Ingestion** | Valid Orders (`orders` table) | `498` |
| **ETL Ingestion** | Quarantined Rows (`rejected_orders.csv`) | `2` |
| **ETL Ingestion** | IQR Outliers Flagged (`is_outlier`) | `7` |
| **SQL KPIs** | Total Net Revenue | `₹31,411,447.79` |
| **SQL KPIs** | Average Order Value | `₹63,075.20` |
| **Demand Model** | Target Variable | `units_sold` |
| **Demand Model** | Holdout MAE / RMSE | `6.37` / `7.33` |
| **Demand Model** | 5-Fold CV RMSE (Mean) | `7.41` |
| **Top Feature** | `num__unit_price` | `32.46%` |

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Data Validation & ETL** | Python 3.12, Pandas, NumPy, Pydantic v2 |
| **Storage & SQL Analytics** | SQLite (`sqlite3`) |
| **Machine Learning** | scikit-learn (`RandomForestRegressor`, `ColumnTransformer`, `OneHotEncoder`), `joblib` |
| **AI Insights** | Google Gemini API (`google-genai`, `gemini-2.5-flash`) |
| **API & Dashboard** | FastAPI, Uvicorn, Streamlit, Plotly |
| **Testing** | pytest (38 isolated unit & integration tests), HTTPX (`TestClient`) |

---

## Quick Start & Testing

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run ETL + ML demand forecasting pipeline on sample data
python3 -m src.etl
python3 -m src.model

# 3. (Optional) Set Gemini API key for AI executive summaries
export GEMINI_API_KEY="your_api_key_here"
python3 -m src.ai_summary

# 4. Launch FastAPI backend or Streamlit dashboard
uvicorn src.api:app --reload
streamlit run app.py

# 5. Run the full pytest suite
pytest -v
```
