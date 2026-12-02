from pathlib import Path
import json
import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st
from src.ai_summary import generate_insights
from src.etl import DB_PATH, run_etl
from src.model import train_model

st.set_page_config(page_title="DataPulse AI", layout="wide")
st.title("DataPulse AI — ETL, Analytics & ML Insight Pipeline")

DATA_DIR = Path(__file__).resolve().parent / "data"

if not (DATA_DIR / "etl_summary.json").exists():
    run_etl()
if not (DATA_DIR / "model_metrics.json").exists():
    train_model()

etl = json.loads((DATA_DIR / "etl_summary.json").read_text())
metrics = json.loads((DATA_DIR / "model_metrics.json").read_text())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Valid Orders", etl["kpis"]["total_orders"])
c2.metric("Total Revenue", f"₹{etl['kpis']['total_revenue']:,.0f}")
c3.metric("Avg Order Value", f"₹{etl['kpis']['avg_order_value']:,.0f}")
c4.metric("Model R²", metrics["r2"])

with sqlite3.connect(str(DB_PATH)) as con:
    orders_df = pd.read_sql_query("SELECT * FROM orders", con)

fig = px.bar(
    etl["by_category"],
    x="category",
    y="revenue",
    title="Net Revenue by Category (DuckDB SQL)",
    color="category",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Executive Summary")
st.info(generate_insights())
st.dataframe(orders_df.head(20), use_container_width=True)
