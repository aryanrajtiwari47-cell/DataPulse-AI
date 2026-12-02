# DataPulse AI — Automated ETL, Analytics & ML Insight Pipeline

A lightweight end-to-end Data Engineering, Data Science, and AI application built with **Python**, **Pandas**, **DuckDB (SQL)**, **scikit-learn**, **FastAPI**, **Plotly/Streamlit**, and the **Gemini API**.

## Architecture
1. **ETL & Validation (`src/etl.py`):** Ingests raw CSV data, validates records with **Pydantic**, handles missing values and IQR-based outliers, persists cleaned tables to **DuckDB**, and computes SQL KPIs.
2. **ML Modeling (`src/model.py`):** Trains and evaluates a **scikit-learn** Random Forest regressor with cross-validation metrics (MAE, RMSE, R²) and feature-importance ranking.
3. **AI Executive Insights (`src/ai_summary.py`):** Sends structured SQL KPIs and model metrics to **Gemini (`gemini-2.5-flash`)** to generate natural-language analytical takeaways (with offline fallback if no API key is set).
4. **REST API (`src/api.py`) & Dashboard (`app.py`):** Serves predictions and KPIs via **FastAPI** and visualizes trends interactively in **Streamlit + Plotly**.

## Quick Start
```bash
pip install -r requirements.txt

# 1. Run ETL + ML pipeline on sample data
python -m src.etl
python -m src.model

# 2. (Optional) Set Gemini API key for AI executive summaries
export GEMINI_API_KEY="your_api_key_here"
python -m src.ai_summary

# 3. Launch FastAPI backend or Streamlit dashboard
uvicorn src.api:app --reload
streamlit run app.py
```
