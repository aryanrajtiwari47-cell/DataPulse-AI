from contextlib import closing
import hmac
import json
from pathlib import Path
import sqlite3
import tempfile
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ai_summary import generate_insights_with_meta
from src.config import (
    DB_PATH,
    ETL_SUMMARY_PATH,
    MAX_CSV_BYTES,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    REJECTED_CSV_PATH,
    get_upload_secret,
)
from src.etl import run_etl, sanitize_csv_dataframe
from src.model import load_model, predict_demand, train_model

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

TEMPLATE_CSV = (
    "order_id,region,category,units_sold,unit_price,discount_pct,order_date\n"
    "9001,North,Software,18,4500.00,0.10,2026-06-15\n"
    "9002,West,Cloud,12,6200.00,0.15,2026-06-16\n"
    "9003,South,Electronics,9,3100.00,0.05,2026-06-17\n"
)

st.set_page_config(
    page_title="DataPulse AI",
    page_icon="📊",
    layout="wide",
)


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
def get_cached_insights_meta(
    _etl_mtime: float,
    _metrics_mtime: float,
    scope_key: str,
    etl_payload_json: str,
    refresh_nonce: int,
) -> dict:
    etl_override = json.loads(etl_payload_json) if etl_payload_json else None
    return generate_insights_with_meta(
        etl_override=etl_override,
        scope_label=scope_key,
    )


@st.cache_resource
def get_cached_model(_model_mtime: float):
    if not MODEL_PATH.exists():
        return None
    try:
        return load_model()
    except ValueError:
        return None


def _format_currency(value: float | int | None) -> str:
    return f"₹{value:,.0f}" if value is not None else "N/A"


def _format_number(value: float | int | None) -> str:
    return f"{value:,}" if value is not None else "N/A"


def _format_float(value: float | int | None, decimals: int = 2, suffix: str = "") -> str:
    if not isinstance(value, (int, float)):
        return "N/A"
    return f"{value:.{decimals}f}{suffix}"


def _clean_feature_name(raw_name: str) -> str:
    if raw_name.startswith("cat__region_"):
        return f"Region: {raw_name.removeprefix('cat__region_')}"
    if raw_name.startswith("cat__category_"):
        return f"Category: {raw_name.removeprefix('cat__category_')}"
    if raw_name.startswith("cat__"):
        return raw_name.removeprefix("cat__").replace("_", " ").title()
    if raw_name.startswith("num__"):
        mapping = {
            "num__unit_price": "Unit Price (₹)",
            "num__discount_pct": "Discount %",
            "num__month": "Order Month",
            "num__day_of_week": "Day of Week",
        }
        return mapping.get(raw_name, raw_name.removeprefix("num__").replace("_", " ").title())
    return raw_name.replace("_", " ").title()


def _apply_clean_plotly_theme(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=44, b=16),
    )
    return fig


def _build_filtered_etl_payload(filtered_df: pd.DataFrame, rejected_count: int) -> dict:
    if filtered_df.empty:
        return {
            "kpis": {
                "total_orders": 0,
                "total_revenue": 0.0,
                "avg_order_value": 0.0,
                "outlier_count": 0,
            },
            "by_category": [],
            "rejected": rejected_count,
            "total_rows": 0,
        }

    by_cat = (
        filtered_df.groupby("category", as_index=False)
        .agg(orders=("order_id", "count"), revenue=("net_revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )
    by_category = [
        {
            "category": str(row["category"]),
            "orders": int(row["orders"]),
            "revenue": round(float(row["revenue"]), 2),
        }
        for _, row in by_cat.iterrows()
    ]
    outlier_count = (
        int(filtered_df["is_outlier"].astype(bool).sum())
        if "is_outlier" in filtered_df.columns
        else 0
    )
    return {
        "kpis": {
            "total_orders": int(len(filtered_df)),
            "total_revenue": round(float(filtered_df["net_revenue"].sum()), 2),
            "avg_order_value": round(float(filtered_df["net_revenue"].mean()), 2),
            "outlier_count": outlier_count,
        },
        "by_category": by_category,
        "rejected": rejected_count,
        "total_rows": int(len(filtered_df)),
    }


# Show post-rerun completion toast if ETL & retrain just finished
if toast_msg := st.session_state.pop("etl_toast", None):
    st.toast(toast_msg, icon="✅")

# Bootstrap missing or unsigned legacy artifacts on initial launch
_model_sig_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".sha256")
if not DB_PATH.exists() or not ETL_SUMMARY_PATH.exists():
    with st.spinner("Running initial ETL pipeline..."):
        run_etl()
if not MODEL_METRICS_PATH.exists() or not MODEL_PATH.exists() or not _model_sig_path.exists():
    with st.spinner("Training signed demand forecasting model..."):
        train_model()

# Page Header
st.title("DataPulse AI")
st.caption(
    "Automated sales ETL, data-quality validation, demand forecasting, and AI executive insights."
)

# Sidebar: CSV Upload & Schema Guidance
st.sidebar.header("Data Ingestion")
uploaded_file = st.sidebar.file_uploader("Upload Orders CSV", type=["csv"])

with st.sidebar.expander("CSV Schema & Template"):
    st.markdown(
        """
        **Required columns:**
        - `order_id` *(integer)*
        - `region` *(text, e.g. North, South, West, East)*
        - `category` *(text, e.g. Software, Cloud, Electronics, Hardware)*
        - `units_sold` *(integer, `1`–`500`)*
        - `unit_price` *(number, `> 0` in ₹)*
        - `discount_pct` *(decimal, `0.0`–`0.6`, e.g. `0.10` = 10%)*
        - `order_date` *(ISO date `YYYY-MM-DD`)*
        """
    )
    st.download_button(
        label="Download Template CSV",
        data=TEMPLATE_CSV,
        file_name="datapulse_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

ingestion_mode = st.sidebar.radio(
    "Ingestion Mode",
    ["Replace", "Incremental"],
    index=0,
    help=(
        "**Replace** clears existing orders and loads only the new CSV. "
        "**Incremental** keeps existing orders, updates matching `order_id`s, "
        "and recomputes outliers across the full combined dataset."
    ),
)

required_upload_secret = get_upload_secret()
upload_passcode = (
    st.sidebar.text_input("Admin Passcode", type="password")
    if required_upload_secret
    else ""
)

if st.sidebar.button("Run ETL & Retrain", type="primary", use_container_width=True):
    now_ts = time.monotonic()
    last_run_ts = st.session_state.get("last_etl_run_ts", 0.0)
    if required_upload_secret and not hmac.compare_digest(
        upload_passcode.strip(), required_upload_secret
    ):
        st.sidebar.error("Invalid or missing Admin Passcode for ETL/Retrain.")
    elif now_ts - last_run_ts < 5.0:
        st.sidebar.warning("Please wait a few seconds before re-running ETL & Retrain.")
    else:
        try:
            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                if len(raw_bytes) > MAX_CSV_BYTES:
                    raise ValueError(
                        f"CSV exceeds the {MAX_CSV_BYTES // (1024 * 1024)} MB safety limit."
                    )
            with st.status("Running ETL pipeline & retraining model...", expanded=True) as status:
                if uploaded_file is not None:
                    st.write(f"Validating and ingesting `{uploaded_file.name}` ({ingestion_mode} mode)...")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                        tmp.write(raw_bytes)
                        tmp_path = Path(tmp.name)
                    try:
                        summary = run_etl(
                            csv_path=tmp_path,
                            incremental=(ingestion_mode == "Incremental"),
                        )
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    dataset_label = uploaded_file.name
                else:
                    st.write(f"Refreshing default dataset ({ingestion_mode} mode)...")
                    summary = run_etl(incremental=(ingestion_mode == "Incremental"))
                    dataset_label = "Sample Dataset"

                st.write("Training Random Forest demand model...")
                train_model()
                st.cache_data.clear()
                st.cache_resource.clear()

                valid_cnt = summary.get("kpis", {}).get("total_orders", 0)
                rej_cnt = summary.get("rejected", 0)
                st.session_state["last_etl_run_ts"] = time.monotonic()
                st.session_state["active_dataset_label"] = dataset_label
                st.session_state["etl_toast"] = (
                    f"Pipeline complete ({dataset_label}): {valid_cnt:,} valid orders, "
                    f"{rej_cnt:,} rejected."
                )
                status.update(label="ETL & model retrain complete!", state="complete", expanded=False)
            st.rerun()
        except ValueError as exc:
            st.sidebar.error(
                f"Invalid CSV format: {exc}. Check the **CSV Schema & Template** guide above."
            )
        except Exception:
            st.sidebar.error(
                "Pipeline run failed. Please verify your CSV formatting and try again."
            )

etl = load_etl_summary(_mtime(ETL_SUMMARY_PATH))
metrics = load_model_metrics(_mtime(MODEL_METRICS_PATH))
orders_df = load_orders(_mtime(DB_PATH))
rejected_df = load_rejected_rows(_mtime(REJECTED_CSV_PATH))
cached_model = get_cached_model(_mtime(MODEL_PATH))

active_dataset = st.session_state.get("active_dataset_label", "Default Sample Dataset")
st.sidebar.caption(
    f"Active dataset: **{active_dataset}** · Uploaded data is stored locally in `data/` "
    "(ephemeral on Streamlit Cloud restarts)."
)

# Sidebar: Filters with Reset & Row Counter
st.sidebar.divider()
st.sidebar.header("Filters")

filtered_df = orders_df.copy()
is_filtered = False

if not orders_df.empty:
    regions = sorted(orders_df["region"].dropna().unique().tolist())
    categories = sorted(orders_df["category"].dropna().unique().tolist())
    order_dates = pd.to_datetime(orders_df["order_date"], errors="coerce").dropna()
    has_dates = not order_dates.empty
    min_date = order_dates.min().date() if has_dates else None
    max_date = order_dates.max().date() if has_dates else None

    # Initialize or reconcile filter session state when dataset changes
    if "filter_regions" not in st.session_state or not set(
        st.session_state["filter_regions"]
    ).issubset(set(regions)):
        st.session_state["filter_regions"] = regions
    if "filter_categories" not in st.session_state or not set(
        st.session_state["filter_categories"]
    ).issubset(set(categories)):
        st.session_state["filter_categories"] = categories
    if has_dates and "filter_date_range" not in st.session_state:
        st.session_state["filter_date_range"] = (min_date, max_date)

    def _reset_filters():
        st.session_state["filter_regions"] = regions
        st.session_state["filter_categories"] = categories
        if has_dates:
            st.session_state["filter_date_range"] = (min_date, max_date)

    selected_regions = st.sidebar.multiselect(
        "Region",
        regions,
        key="filter_regions",
    )
    selected_categories = st.sidebar.multiselect(
        "Category",
        categories,
        key="filter_categories",
    )

    if has_dates:
        date_range = st.sidebar.date_input(
            "Order Date Range",
            min_value=min_date,
            max_value=max_date,
            key="filter_date_range",
        )
    else:
        date_range = ()

    mask = filtered_df["region"].isin(selected_regions) & filtered_df["category"].isin(
        selected_categories
    )
    parsed_dates = pd.to_datetime(filtered_df["order_date"], errors="coerce")
    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
            mask = mask & (parsed_dates >= start_d) & (parsed_dates <= end_d)
        elif len(date_range) == 1:
            single_d = pd.Timestamp(date_range[0])
            mask = mask & (parsed_dates == single_d)
    elif date_range is not None:
        single_d = pd.Timestamp(date_range)
        mask = mask & (parsed_dates == single_d)

    filtered_df = filtered_df[mask]
    is_filtered = len(filtered_df) != len(orders_df)

    st.sidebar.caption(
        f"Showing **{len(filtered_df):,}** of **{len(orders_df):,}** orders"
    )
    st.sidebar.button(
        "Reset Filters",
        on_click=_reset_filters,
        use_container_width=True,
        disabled=not is_filtered,
    )

tab_overview, tab_quality, tab_predict = st.tabs(
    ["Overview", "Data & Quality", "Demand Prediction"]
)

# ==============================================================================
# TAB 1: OVERVIEW
# ==============================================================================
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
    c4.metric(
        "Model R²",
        _format_float(r2_val, decimals=4),
        help="Share of demand variance explained by the Random Forest model (closer to 1.0 is better).",
    )

    # P0 #1 Fix: Only fall back to global etl["by_category"] when orders_df itself is empty
    if not filtered_df.empty:
        cat_df = (
            filtered_df.groupby("category", as_index=False)["net_revenue"]
            .sum()
            .rename(columns={"net_revenue": "revenue"})
            .sort_values("revenue", ascending=False)
        )
        cat_fig = px.bar(
            cat_df,
            x="category",
            y="revenue",
            title="Net Revenue by Category",
            color="category",
            labels={"category": "Category", "revenue": "Net Revenue (₹)"},
        )
        cat_fig.update_layout(showlegend=False, yaxis_tickprefix="₹")
        cat_fig.update_traces(hovertemplate="<b>%{x}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>")
        st.plotly_chart(_apply_clean_plotly_theme(cat_fig), use_container_width=True)

        # P1 Fix: Add Revenue Trend Over Time & Regional Breakdown
        col_trend, col_region = st.columns(2)

        with col_trend:
            trend_df = filtered_df.copy()
            trend_df["order_dt"] = pd.to_datetime(trend_df["order_date"], errors="coerce")
            trend_df = trend_df.dropna(subset=["order_dt"]).copy()
            trend_df["week"] = trend_df["order_dt"].dt.to_period("W").dt.start_time
            trend_df = (
                trend_df.groupby("week", as_index=False)["net_revenue"]
                .sum()
                .rename(columns={"net_revenue": "revenue"})
                .sort_values("week")
            )
            if not trend_df.empty:
                trend_fig = px.area(
                    trend_df,
                    x="week",
                    y="revenue",
                    title="Weekly Revenue Trend",
                    labels={"week": "Week Starting", "revenue": "Net Revenue (₹)"},
                )
                trend_fig.update_layout(yaxis_tickprefix="₹")
                trend_fig.update_traces(
                    hovertemplate="<b>%{x|%b %d, %Y}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>"
                )
                st.plotly_chart(_apply_clean_plotly_theme(trend_fig), use_container_width=True)

        with col_region:
            reg_df = (
                filtered_df.groupby("region", as_index=False)["net_revenue"]
                .sum()
                .rename(columns={"net_revenue": "revenue"})
                .sort_values("revenue", ascending=True)
            )
            if not reg_df.empty:
                reg_fig = px.bar(
                    reg_df,
                    x="revenue",
                    y="region",
                    orientation="h",
                    title="Net Revenue by Region",
                    color="region",
                    labels={"region": "Region", "revenue": "Net Revenue (₹)"},
                )
                reg_fig.update_layout(showlegend=False, xaxis_tickprefix="₹")
                reg_fig.update_traces(
                    hovertemplate="<b>%{y}</b><br>Revenue: ₹%{x:,.0f}<extra></extra>"
                )
                st.plotly_chart(_apply_clean_plotly_theme(reg_fig), use_container_width=True)
    elif orders_df.empty and etl.get("by_category"):
        cat_fig = px.bar(
            etl["by_category"],
            x="category",
            y="revenue",
            title="Net Revenue by Category",
            color="category",
            labels={"category": "Category", "revenue": "Net Revenue (₹)"},
        )
        cat_fig.update_layout(showlegend=False, yaxis_tickprefix="₹")
        cat_fig.update_traces(hovertemplate="<b>%{x}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>")
        st.plotly_chart(_apply_clean_plotly_theme(cat_fig), use_container_width=True)
    else:
        st.warning(
            "No orders match the current sidebar filters. Try selecting more regions, "
            "categories, or a wider date range—or click **Reset Filters** in the sidebar."
        )

    # P0 #2 & P2 Fix: Filter-Aware Executive Summary with Source Badge & Refresh
    if "summary_nonce" not in st.session_state:
        st.session_state["summary_nonce"] = 0

    header_col, btn_col = st.columns([5, 1])
    with header_col:
        st.subheader("Executive Summary")
    with btn_col:
        if st.button("Refresh Summary", use_container_width=True):
            st.session_state["summary_nonce"] += 1

    scope_label = "Filtered Selection" if is_filtered else "Full Dataset"
    etl_payload_json = (
        json.dumps(
            _build_filtered_etl_payload(filtered_df, rejected_count=int(etl.get("rejected", 0))),
            sort_keys=True,
        )
        if is_filtered
        else ""
    )

    insight_meta = get_cached_insights_meta(
        _mtime(ETL_SUMMARY_PATH),
        _mtime(MODEL_METRICS_PATH),
        scope_label,
        etl_payload_json,
        st.session_state["summary_nonce"],
    )

    with st.container(border=True):
        source_badge = (
            "✨ Gemini 2.5 Flash"
            if insight_meta.get("source") == "gemini"
            else "📋 Offline Analytical Fallback"
        )
        st.caption(f"Scope: **{insight_meta.get('scope', scope_label)}** · Source: **{source_badge}**")
        st.markdown(insight_meta.get("text", ""))
        if insight_meta.get("source") == "offline" and insight_meta.get("fallback_reason"):
            st.caption(f"Note: {insight_meta['fallback_reason']}")

# ==============================================================================
# TAB 2: DATA & QUALITY
# ==============================================================================
with tab_quality:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Total Raw Rows", _format_number(etl.get("total_rows")))
    q2.metric("Valid Orders", _format_number(kpis.get("total_orders")))
    q3.metric("Rejected Rows", _format_number(etl.get("rejected")))
    q4.metric(
        "Outliers Flagged",
        _format_number(kpis.get("outlier_count")),
        help="Orders exceeding Q3 + 1.5 × IQR on net revenue (computed across the full dataset).",
    )

    orders_col_config = {
        "order_id": st.column_config.NumberColumn("Order ID", format="%d"),
        "region": "Region",
        "category": "Category",
        "units_sold": st.column_config.NumberColumn("Units Sold", format="%d"),
        "unit_price": st.column_config.NumberColumn("Unit Price", format="₹%.2f"),
        "discount_pct": st.column_config.NumberColumn("Discount", format="%.2f"),
        "order_date": "Order Date",
        "net_revenue": st.column_config.NumberColumn("Net Revenue", format="₹%.2f"),
        "is_outlier": st.column_config.CheckboxColumn("Outlier"),
    }

    h_ord, dl_ord = st.columns([4, 1])
    with h_ord:
        st.subheader("Filtered Orders")
    with dl_ord:
        st.download_button(
            label="Export Filtered CSV",
            data=sanitize_csv_dataframe(filtered_df).to_csv(index=False).encode("utf-8"),
            file_name="filtered_orders.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=filtered_df.empty,
        )

    if filtered_df.empty:
        st.info("No orders match the active filters.")
    else:
        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=340,
            column_config=orders_col_config,
            hide_index=True,
        )

    st.subheader("Flagged Revenue Outliers")
    if not filtered_df.empty and "is_outlier" in filtered_df.columns:
        outliers_df = filtered_df[filtered_df["is_outlier"].astype(bool)]
        if outliers_df.empty:
            st.info("No revenue outliers in the current selection.")
        else:
            st.dataframe(
                outliers_df,
                use_container_width=True,
                height=220,
                column_config=orders_col_config,
                hide_index=True,
            )
    else:
        st.info("No outlier data available for the current selection.")

    h_rej, dl_rej = st.columns([4, 1])
    with h_rej:
        st.subheader("Quarantined / Rejected Rows")
    with dl_rej:
        st.download_button(
            label="Export Rejected CSV",
            data=sanitize_csv_dataframe(rejected_df).to_csv(index=False).encode("utf-8"),
            file_name="rejected_orders.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=rejected_df.empty,
        )

    if rejected_df.empty:
        st.success("No rejected rows—all ingested records passed schema validation.")
    else:
        st.dataframe(
            rejected_df,
            use_container_width=True,
            height=220,
            hide_index=True,
        )

# ==============================================================================
# TAB 3: DEMAND PREDICTION
# ==============================================================================
with tab_predict:
    st.subheader("Forecast Order Demand")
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
        # P0 #3 Fix: True 0–60% scale converted cleanly to 0.0–0.6 for model inference
        discount_pct_whole = p4.slider(
            "Discount (%)",
            min_value=0,
            max_value=60,
            value=10,
            step=1,
            format="%d%%",
        )
        month_name = p5.selectbox("Order Month", MONTH_NAMES, index=5)
        month_in = MONTH_NAMES.index(month_name) + 1

        day_choice = p6.selectbox("Day of Week", DAY_NAMES, index=0)
        day_of_week_in = DAY_NAMES.index(day_choice)

        submitted = st.form_submit_button("Predict Demand", type="primary")

    if submitted:
        try:
            discount_decimal = discount_pct_whole / 100.0
            result = predict_demand(
                region=region_in,
                category=category_in,
                unit_price=float(unit_price_in),
                discount_pct=discount_decimal,
                month=int(month_in),
                day_of_week=int(day_of_week_in),
                model=cached_model,
                include_interval=True,
            )
            units_low = result.get("units_low")
            units_high = result.get("units_high")
            rev_low = result.get("revenue_low")
            rev_high = result.get("revenue_high")

            r1, r2 = st.columns(2)
            r1.metric(
                "Predicted Units Sold",
                f"{result['predicted_units']:.2f} units",
                delta=(
                    f"80% range: {units_low:.1f}–{units_high:.1f} units"
                    if isinstance(units_low, (int, float)) and isinstance(units_high, (int, float))
                    else None
                ),
                delta_color="off",
            )
            r2.metric(
                "Estimated Net Revenue (Per Order)",
                _format_currency(result["estimated_net_revenue"]),
                delta=(
                    f"80% range: {_format_currency(rev_low)}–{_format_currency(rev_high)}"
                    if isinstance(rev_low, (int, float)) and isinstance(rev_high, (int, float))
                    else None
                ),
                delta_color="off",
            )
            st.caption(
                f"Per-order revenue formula: `predicted_units × ₹{unit_price_in:,.0f} × "
                f"(1 − {discount_pct_whole}%)` · Uncertainty range reflects the 10th–90th "
                "percentile across the Random Forest ensemble."
            )
        except Exception:
            st.error(
                "Could not generate a demand forecast. Please click **Run ETL & Retrain** "
                "in the sidebar to ensure the model is trained on current data."
            )

    st.divider()
    st.subheader("Model Evaluation & Feature Importances")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "MAE",
        _format_float(metrics.get("mae"), decimals=2, suffix=" units"),
        help="Mean Absolute Error on the holdout test split (average unit prediction error).",
    )
    m2.metric(
        "RMSE",
        _format_float(metrics.get("rmse"), decimals=2, suffix=" units"),
        help="Root Mean Squared Error on the holdout test split (penalizes larger errors).",
    )
    m3.metric(
        "R²",
        _format_float(metrics.get("r2"), decimals=4),
        help="Coefficient of determination on holdout test orders (1.0000 = perfect fit).",
    )
    m4.metric(
        "CV RMSE (5-Fold)",
        _format_float(metrics.get("cv_rmse_mean"), decimals=2, suffix=" units"),
        help="Mean 5-fold cross-validation RMSE across non-outlier training orders.",
    )

    importances = metrics.get("feature_importances") or []
    if importances:
        imp_df = pd.DataFrame(importances).copy()
        imp_df["label"] = imp_df["feature"].apply(_clean_feature_name)
        imp_df = imp_df.sort_values("importance", ascending=True)
        imp_fig = px.bar(
            imp_df,
            x="importance",
            y="label",
            orientation="h",
            title="Feature Importances",
            labels={"importance": "Relative Importance", "label": "Feature"},
        )
        imp_fig.update_layout(xaxis_tickformat=".0%")
        imp_fig.update_traces(
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.1%}<extra></extra>"
        )
        st.plotly_chart(_apply_clean_plotly_theme(imp_fig), use_container_width=True)
    else:
        st.info("No feature importance data available. Run ETL & Retrain to generate metrics.")
