from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import pandas as pd
import plotly.express as px
import streamlit as st
from src.ai_summary import generate_insights
from src.config import (
    DB_PATH,
    ETL_SUMMARY_PATH,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    REJECTED_CSV_PATH,
)
from src.etl import run_etl
from src.model import load_model, predict_demand, train_model

st.set_page_config(page_title="DataPulse AI", layout="wide")
st.title("DataPulse AI — ETL, Analytics & ML Insight Pipeline")


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data
def load_etl_summary(_mtime_key: float) -> dict:
    if not ETL_SUMMARY_PATH.exists():
        return {}
    return json.loads(ETL_SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_model_metrics(_mtime_key: float) -> dict:
    if not MODEL_METRICS_PATH.exists():
        return {}
    return json.loads(MODEL_METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_orders(_mtime_key: float) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with closing(sqlite3.connect(str(DB_PATH))) as con:
        return pd.read_sql_query("SELECT * FROM orders", con)


@st.cache_data
def load_rejected_rows(_mtime_key: float) -> pd.DataFrame:
    if not REJECTED_CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(REJECTED_CSV_PATH)


@st.cache_data
def get_cached_insights(_etl_mtime: float, _metrics_mtime: float) -> str:
    return generate_insights()


@st.cache_resource
def get_cached_model(_model_mtime: float):
    if not MODEL_PATH.exists():
        return None
    return load_model()


def _format_currency(value: float | int | None) -> str:
    return f"₹{value:,.0f}" if value is not None else "N/A"


def _format_number(value: float | int | None) -> str:
    return f"{value:,}" if value is not None else "N/A"


# Bootstrap missing artifacts on initial launch
if not DB_PATH.exists() or not ETL_SUMMARY_PATH.exists():
    with st.spinner("Running initial ETL pipeline..."):
        run_etl()
if not MODEL_METRICS_PATH.exists() or not MODEL_PATH.exists():
    with st.spinner("Training demand forecasting model..."):
        train_model()

# Sidebar: CSV Upload & Filters
st.sidebar.header("Data Ingestion")
uploaded_file = st.sidebar.file_uploader("Upload Orders CSV", type=["csv"])
ingestion_mode = st.sidebar.radio("Ingestion Mode", ["Replace", "Incremental"], index=0)

if st.sidebar.button("Run ETL & Retrain", use_container_width=True):
    try:
        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = Path(tmp.name)
            try:
                run_etl(csv_path=tmp_path, incremental=(ingestion_mode == "Incremental"))
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            run_etl(incremental=(ingestion_mode == "Incremental"))
        train_model()
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"ETL / Retrain failed: {exc}")

etl = load_etl_summary(_mtime(ETL_SUMMARY_PATH))
metrics = load_model_metrics(_mtime(MODEL_METRICS_PATH))
orders_df = load_orders(_mtime(DB_PATH))
rejected_df = load_rejected_rows(_mtime(REJECTED_CSV_PATH))
cached_model = get_cached_model(_mtime(MODEL_PATH))

st.sidebar.header("Filters")
filtered_df = orders_df.copy()
if not orders_df.empty:
    regions = sorted(orders_df["region"].dropna().unique().tolist())
    selected_regions = st.sidebar.multiselect("Region", regions, default=regions)

    categories = sorted(orders_df["category"].dropna().unique().tolist())
    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)

    order_dates = pd.to_datetime(orders_df["order_date"], errors="coerce").dropna()
    if not order_dates.empty:
        min_date, max_date = order_dates.min().date(), order_dates.max().date()
        date_range = st.sidebar.date_input(
            "Order Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
    else:
        date_range = ()

    mask = filtered_df["region"].isin(selected_regions) & filtered_df["category"].isin(
        selected_categories
    )
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        parsed_dates = pd.to_datetime(filtered_df["order_date"], errors="coerce")
        mask = mask & (parsed_dates >= start_d) & (parsed_dates <= end_d)
    filtered_df = filtered_df[mask]

tab_overview, tab_quality, tab_predict = st.tabs(
    ["Overview", "Data & Quality", "Demand Prediction"]
)

with tab_overview:
    kpis = etl.get("kpis") or {}
    if not filtered_df.empty:
        disp_orders = int(len(filtered_df))
        disp_revenue = float(filtered_df["net_revenue"].sum())
        disp_aov = float(filtered_df["net_revenue"].mean())
    elif not orders_df.empty:
        disp_orders, disp_revenue, disp_aov = 0, 0.0, 0.0
    else:
        disp_orders = kpis.get("total_orders")
        disp_revenue = kpis.get("total_revenue")
        disp_aov = kpis.get("avg_order_value")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Valid Orders", _format_number(disp_orders))
    c2.metric("Total Revenue", _format_currency(disp_revenue))
    c3.metric("Avg Order Value", _format_currency(disp_aov))
    r2_val = metrics.get("r2")
    c4.metric("Model R²", f"{r2_val:.4f}" if isinstance(r2_val, (int, float)) else "N/A")

    if not filtered_df.empty:
        cat_df = (
            filtered_df.groupby("category", as_index=False)["net_revenue"]
            .sum()
            .rename(columns={"net_revenue": "revenue"})
            .sort_values("revenue", ascending=False)
        )
        fig = px.bar(
            cat_df,
            x="category",
            y="revenue",
            title="Net Revenue by Category (SQLite)",
            color="category",
        )
        st.plotly_chart(fig, use_container_width=True)
    elif etl.get("by_category"):
        fig = px.bar(
            etl["by_category"],
            x="category",
            y="revenue",
            title="Net Revenue by Category (SQLite)",
            color="category",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No category revenue data available for the selected filters.")

    st.subheader("Executive Summary")
    st.info(get_cached_insights(_mtime(ETL_SUMMARY_PATH), _mtime(MODEL_METRICS_PATH)))

with tab_quality:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Total Raw Rows", _format_number(etl.get("total_rows")))
    q2.metric("Valid Orders", _format_number(kpis.get("total_orders")))
    q3.metric("Rejected Rows", _format_number(etl.get("rejected")))
    q4.metric("Outliers Flagged", _format_number(kpis.get("outlier_count")))

    st.subheader("Filtered Orders (SQLite)")
    st.dataframe(filtered_df, use_container_width=True)

    st.subheader("Flagged Outliers")
    if not filtered_df.empty and "is_outlier" in filtered_df.columns:
        outliers_df = filtered_df[filtered_df["is_outlier"].astype(bool)]
        if outliers_df.empty:
            st.write("No outliers in the current selection.")
        else:
            st.dataframe(outliers_df, use_container_width=True)
    else:
        st.write("No outlier data available.")

    st.subheader("Quarantined / Rejected Rows")
    if rejected_df.empty:
        st.write("No rejected rows found.")
    else:
        st.dataframe(rejected_df, use_container_width=True)

with tab_predict:
    st.subheader("Forecast Order Demand (`units_sold`)")
    available_regions = (
        sorted(orders_df["region"].dropna().unique().tolist())
        if not orders_df.empty
        else ["North", "South", "West", "East"]
    )
    available_categories = (
        sorted(orders_df["category"].dropna().unique().tolist())
        if not orders_df.empty
        else ["Electronics", "Software", "Cloud", "Hardware"]
    )

    with st.form("demand_predict_form"):
        p1, p2, p3 = st.columns(3)
        region_in = p1.selectbox("Region", available_regions)
        category_in = p2.selectbox("Category", available_categories)
        unit_price_in = p3.number_input(
            "Unit Price (₹)", min_value=1.0, value=2500.0, step=100.0
        )

        p4, p5, p6 = st.columns(3)
        discount_in = p4.slider(
            "Discount %", min_value=0.0, max_value=0.6, value=0.10, step=0.01
        )
        month_in = p5.slider("Month", min_value=1, max_value=12, value=6)
        day_names = [
            "Monday (0)",
            "Tuesday (1)",
            "Wednesday (2)",
            "Thursday (3)",
            "Friday (4)",
            "Saturday (5)",
            "Sunday (6)",
        ]
        day_choice = p6.selectbox("Day of Week", day_names, index=0)
        day_of_week_in = day_names.index(day_choice)

        submitted = st.form_submit_button("Predict Demand")

    if submitted:
        try:
            result = predict_demand(
                region=region_in,
                category=category_in,
                unit_price=float(unit_price_in),
                discount_pct=float(discount_in),
                month=int(month_in),
                day_of_week=int(day_of_week_in),
                model=cached_model,
            )
            r1, r2 = st.columns(2)
            r1.metric("Predicted Units Sold", f"{result['predicted_units']:.2f}")
            r2.metric(
                "Estimated Net Revenue",
                _format_currency(result["estimated_net_revenue"]),
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    st.subheader("Model Evaluation & Feature Importances")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", metrics.get("mae", "N/A"))
    m2.metric("RMSE", metrics.get("rmse", "N/A"))
    m3.metric("R²", metrics.get("r2", "N/A"))
    m4.metric("CV RMSE (Mean)", metrics.get("cv_rmse_mean", "N/A"))

    importances = metrics.get("feature_importances") or []
    if importances:
        imp_df = pd.DataFrame(importances).sort_values("importance", ascending=True)
        imp_fig = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            title="Feature Importances",
        )
        st.plotly_chart(imp_fig, use_container_width=True)
    else:
        st.write("No feature importance data available.")
