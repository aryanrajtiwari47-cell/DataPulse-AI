from contextlib import closing
import datetime
import hmac
import html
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
    page_icon=":material/analytics:",
    layout="wide",
)

MINERAL_RAMP = ["#0F4C5C", "#2A6F82", "#64748B", "#94A3B8"]


def _inject_ledger_theme() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg-canvas: #F6F5F0;
  --surface-ledger: #FFFFFF;
  --surface-rail: #ECEAE2;
  --ink-primary: #14191D;
  --ink-muted: #525C65;
  --border-rule: #D6D2C7;
  --border-grid: #E6E2D8;
  --accent-primary: #0F4C5C;
  --accent-primary-hover: #0B3A47;
  --accent-success: #1E6B52;
  --accent-warning: #B45309;
  --accent-danger: #9F2D2D;
  --font-sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}

@keyframes dp-ledger-enter {
  from {
    opacity: 0;
    transform: translate3d(0, 8px, 0);
  }
  to {
    opacity: 1;
    transform: translate3d(0, 0, 0);
  }
}

@keyframes dp-panel-lift {
  from {
    opacity: 0;
    transform: translate3d(0, 4px, 0);
  }
  to {
    opacity: 1;
    transform: translate3d(0, 0, 0);
  }
}

@keyframes dp-forecast-reveal {
  from {
    opacity: 0;
    transform: translate3d(0, 6px, 0);
  }
  to {
    opacity: 1;
    transform: translate3d(0, 0, 0);
  }
}

[data-testid="stAppViewContainer"] {
  background-color: var(--bg-canvas);
  color: var(--ink-primary);
  font-family: var(--font-sans);
}

[data-testid="stHeader"] {
  background-color: rgba(246, 245, 240, 0.92);
  border-bottom: 1px solid var(--border-rule);
}

[data-testid="stMainBlockContainer"] {
  padding-top: 1.5rem;
  padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
  background-color: var(--surface-rail);
  border-right: 1px solid var(--border-rule);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stMainBlockContainer"] h1,
[data-testid="stMainBlockContainer"] h2,
[data-testid="stMainBlockContainer"] h3 {
  font-family: var(--font-sans);
  color: var(--ink-primary);
  letter-spacing: -0.015em;
}

/* Masthead & Telemetry Strip (Tier 1: 0ms) */
.dp-masthead {
  border-bottom: 1px solid var(--border-rule);
  padding: 0 0 0.85rem 0;
  margin-bottom: 1rem;
  animation: dp-ledger-enter 240ms cubic-bezier(0.22, 1, 0.36, 1) 0ms both;
}

.dp-masthead-top {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.75rem 1.5rem;
}

.dp-masthead-title {
  margin: 0;
  font-family: var(--font-sans);
  font-size: 1.85rem;
  font-weight: 600;
  line-height: 1.15;
  letter-spacing: -0.02em;
  color: var(--ink-primary);
}

.dp-masthead-sub {
  margin: 0.35rem 0 0 0;
  font-size: 0.92rem;
  line-height: 1.45;
  color: var(--ink-muted);
  max-width: 72ch;
}

.dp-telemetry-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem 0.9rem;
  margin-top: 0.7rem;
  padding-top: 0.55rem;
  border-top: 1px solid var(--border-grid);
  font-family: var(--font-mono);
  font-size: 0.76rem;
  font-variant-numeric: tabular-nums;
  color: var(--ink-muted);
}

.dp-telemetry-item strong {
  color: var(--ink-primary);
  font-weight: 600;
}

.dp-telemetry-sep {
  color: var(--border-rule);
}

/* Ruled KPI Ledger Caps & Metrics (Tier 2: 50ms) */
.dp-cap {
  height: 3px;
  width: 100%;
  border-radius: 1px;
  background-color: var(--border-rule);
  margin-bottom: -0.65rem;
}

.dp-cap--primary { background-color: var(--accent-primary); }
.dp-cap--success { background-color: var(--accent-success); }
.dp-cap--warning { background-color: var(--accent-warning); }
.dp-cap--danger  { background-color: var(--accent-danger); }

[data-testid="stMetric"] {
  background-color: var(--surface-ledger);
  border: 1px solid var(--border-rule);
  border-radius: 2px;
  padding: 0.85rem 1rem;
  animation: dp-ledger-enter 240ms cubic-bezier(0.22, 1, 0.36, 1) 50ms both;
  transition: border-color 160ms ease;
}

[data-testid="stColumn"]:has(.dp-cap--primary) [data-testid="stMetric"] {
  border-left: 3px solid var(--accent-primary);
}

[data-testid="stMetric"]:hover {
  border-color: var(--ink-muted);
}

[data-testid="stMetricLabel"] {
  font-family: var(--font-sans);
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--ink-muted);
}

[data-testid="stMetricValue"] {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--ink-primary);
}

[data-testid="stMetricDelta"] {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.76rem;
}

/* Charts & Executive Summary Folio (Tier 3: 100ms) */
[data-testid="stPlotlyChart"] {
  background-color: var(--surface-ledger);
  border: 1px solid var(--border-rule);
  border-radius: 2px;
  padding: 0.5rem 0.5rem 0.25rem 0.5rem;
  animation: dp-ledger-enter 240ms cubic-bezier(0.22, 1, 0.36, 1) 100ms both;
}

[data-testid="stVerticalBlockBorderWrapper"]:has(.dp-folio-pill) {
  background-color: var(--surface-ledger);
  border: 1px solid var(--border-rule) !important;
  border-left: 3px solid var(--accent-primary) !important;
  border-radius: 2px !important;
  padding: 0.25rem 0.4rem;
  animation: dp-ledger-enter 240ms cubic-bezier(0.22, 1, 0.36, 1) 100ms both;
}

[data-testid="stVerticalBlockBorderWrapper"]:has(.dp-folio-pill) [data-testid="stMarkdownContainer"] {
  max-width: 72ch;
  color: var(--ink-primary);
  line-height: 1.55;
}

.dp-folio-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem 0.85rem;
  margin-bottom: 0.45rem;
  font-family: var(--font-mono);
  font-size: 0.75rem;
  color: var(--ink-muted);
}

.dp-folio-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
  padding: 0.18rem 0.55rem;
  border-radius: 2px;
  border: 1px solid var(--border-rule);
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.01em;
}

.dp-folio-pill--gemini {
  color: var(--accent-primary);
  background-color: rgba(15, 76, 92, 0.08);
  border-color: rgba(15, 76, 92, 0.28);
}

.dp-folio-pill--offline {
  color: var(--ink-muted);
  background-color: rgba(82, 92, 101, 0.08);
  border-color: rgba(82, 92, 101, 0.25);
}

/* Demand Prediction Form & Result Reveal */
[data-testid="stForm"] {
  background-color: var(--surface-ledger);
  border: 1px solid var(--border-rule);
  border-radius: 2px;
  padding: 1rem 1.1rem;
}

.dp-forecast-banner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.55rem 0.85rem;
  margin-top: 0.85rem;
  margin-bottom: 0.55rem;
  background-color: var(--surface-ledger);
  border: 1px solid var(--border-rule);
  border-left: 3px solid var(--accent-primary);
  border-radius: 2px;
  font-family: var(--font-mono);
  font-size: 0.76rem;
  color: var(--ink-muted);
  animation: dp-forecast-reveal 220ms cubic-bezier(0.22, 1, 0.36, 1) both;
}

.dp-forecast-banner strong {
  color: var(--ink-primary);
}

/* DataFrames & Tabs */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border-rule);
  border-radius: 2px;
  background-color: var(--surface-ledger);
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 1.25rem;
  border-bottom: 1px solid var(--border-rule);
}

[data-testid="stTabs"] [data-baseweb="tab"] {
  min-height: 44px;
  padding: 0.5rem 0.25rem;
  font-family: var(--font-sans);
  font-weight: 500;
  color: var(--ink-muted);
  transition: color 150ms ease;
}

[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
  color: var(--accent-primary);
  font-weight: 600;
}

[data-testid="stTabs"] [data-baseweb="tab-panel"] {
  padding-top: 1rem;
  animation: dp-panel-lift 180ms cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Interactive Buttons & Focus Accessibility */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
  min-height: 44px;
  border-radius: 2px;
  font-family: var(--font-sans);
  font-weight: 500;
  transition:
    transform 160ms cubic-bezier(0.2, 0.8, 0.2, 1),
    background-color 160ms ease,
    border-color 160ms ease,
    color 160ms ease;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background-color: var(--accent-primary);
  border-color: var(--accent-primary);
  color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover:not(:disabled),
.stFormSubmitButton > button[kind="primary"]:hover:not(:disabled) {
  background-color: var(--accent-primary-hover);
  border-color: var(--accent-primary-hover);
}

.stButton > button:hover:not(:disabled),
.stDownloadButton > button:hover:not(:disabled),
.stFormSubmitButton > button:hover:not(:disabled) {
  will-change: transform;
  transform: translate3d(0, -1px, 0);
}

.stButton > button:active:not(:disabled),
.stDownloadButton > button:active:not(:disabled),
.stFormSubmitButton > button:active:not(:disabled) {
  transform: scale3d(0.985, 0.985, 1);
  transition-duration: 90ms;
}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
.stFormSubmitButton > button:focus-visible,
[data-testid="stTabs"] [data-baseweb="tab"]:focus-visible {
  outline: 2px solid var(--accent-primary) !important;
  outline-offset: 2px !important;
}

@media (max-width: 768px) {
  [data-testid="stMainBlockContainer"] {
    padding-top: 1rem;
  }
  .dp-masthead-title {
    font-size: 1.5rem;
  }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
</style>
        """,
        unsafe_allow_html=True,
    )


_inject_ledger_theme()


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


def _is_valid_date_range_state(
    value: object,
    min_d: datetime.date,
    max_d: datetime.date,
) -> bool:
    """Return True if value is a valid date or 1/2-date sequence within [min_d, max_d]."""
    def _is_plain_date(item: object) -> bool:
        return isinstance(item, datetime.date) and not isinstance(item, datetime.datetime)

    if _is_plain_date(value):
        return min_d <= value <= max_d
    if isinstance(value, (tuple, list)) and len(value) in (1, 2):
        if not all(_is_plain_date(item) and min_d <= item <= max_d for item in value):
            return False
        if len(value) == 2 and value[0] > value[1]:
            return False
        return True
    return False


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


def _mineral_color_map(labels: list[str]) -> dict[str, str]:
    return {
        str(label): MINERAL_RAMP[idx % len(MINERAL_RAMP)]
        for idx, label in enumerate(labels)
    }


def _apply_clean_plotly_theme(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=MINERAL_RAMP,
        font=dict(
            family="IBM Plex Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color="#14191D",
            size=12,
        ),
        title=dict(
            font=dict(
                family="IBM Plex Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
                size=15,
                color="#14191D",
            ),
            x=0.0,
            xanchor="left",
            pad=dict(l=4, b=8),
        ),
        hoverlabel=dict(
            bgcolor="#14191D",
            bordercolor="#14191D",
            font=dict(
                family="IBM Plex Mono, ui-monospace, SFMono-Regular, Menlo, monospace",
                color="#F6F5F0",
                size=12,
            ),
        ),
        transition=dict(duration=240, easing="cubic-in-out"),
        margin=dict(l=12, r=12, t=44, b=16),
    )
    fig.update_xaxes(
        gridcolor="#E6E2D8",
        linecolor="#D6D2C7",
        zerolinecolor="#D6D2C7",
        tickfont=dict(color="#525C65", size=11),
        title_font=dict(color="#525C65", size=11),
    )
    fig.update_yaxes(
        gridcolor="#E6E2D8",
        linecolor="#D6D2C7",
        zerolinecolor="#D6D2C7",
        tickfont=dict(color="#525C65", size=11),
        title_font=dict(color="#525C65", size=11),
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
    st.toast(toast_msg, icon=":material/check_circle:")

# Bootstrap missing or unsigned legacy artifacts on initial launch
_model_sig_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".sha256")
if not DB_PATH.exists() or not ETL_SUMMARY_PATH.exists():
    with st.spinner("Running initial ETL pipeline..."):
        run_etl()
if not MODEL_METRICS_PATH.exists() or not MODEL_PATH.exists() or not _model_sig_path.exists():
    with st.spinner("Training signed demand forecasting model..."):
        train_model()

# Sidebar: CSV Upload & Schema Guidance
st.sidebar.header("Data Ingestion")
uploaded_file = st.sidebar.file_uploader("Upload Orders CSV", type=["csv"])

required_upload_secret = get_upload_secret()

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
        width="stretch",
    )
    if not required_upload_secret:
        st.caption("Open-demo mode: Admin Passcode not configured — uploads modify active workspace.")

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

upload_passcode = (
    st.sidebar.text_input("Admin Passcode", type="password")
    if required_upload_secret
    else ""
)

if st.sidebar.button("Run ETL & Retrain", type="primary", width="stretch"):
    now_ts = time.monotonic()
    last_run_ts = st.session_state.get("last_etl_run_ts", 0.0)
    auth_lock_until = st.session_state.get("upload_auth_lock_until", 0.0)
    auth_blocked = False
    if required_upload_secret:
        if now_ts < auth_lock_until:
            wait_secs = max(1, int(auth_lock_until - now_ts + 0.999))
            st.sidebar.error(
                f"Too many failed Admin Passcode attempts. Try again in {wait_secs}s."
            )
            auth_blocked = True
        elif not hmac.compare_digest(upload_passcode.strip(), required_upload_secret):
            failures = int(st.session_state.get("upload_auth_failures", 0)) + 1
            if failures >= 5:
                st.session_state["upload_auth_lock_until"] = now_ts + 60.0
                st.session_state["upload_auth_failures"] = 0
                st.sidebar.error(
                    "Too many failed Admin Passcode attempts. Upload locked for 60s."
                )
            else:
                st.session_state["upload_auth_failures"] = failures
                st.sidebar.error(
                    f"Invalid or missing Admin Passcode for ETL/Retrain ({failures}/5 attempts)."
                )
            auth_blocked = True
        else:
            st.session_state["upload_auth_failures"] = 0
            st.session_state["upload_auth_lock_until"] = 0.0

    if auth_blocked:
        pass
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
                for _filter_key in ("filter_regions", "filter_categories", "filter_date_range"):
                    st.session_state.pop(_filter_key, None)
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
    if has_dates and not _is_valid_date_range_state(
        st.session_state.get("filter_date_range"), min_date, max_date
    ):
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
        width="stretch",
        disabled=not is_filtered,
    )

# Ruled Broadsheet Masthead & Single-Line Telemetry Strip
_kpis_head = etl.get("kpis") or {}
_valid_orders_head = (
    len(filtered_df) if not orders_df.empty else _kpis_head.get("total_orders", 0)
)
_scope_head = (
    f"{len(filtered_df):,} / {len(orders_df):,} orders"
    if is_filtered and not orders_df.empty
    else f"{int(_valid_orders_head or 0):,} valid orders"
)
_r2_head = _format_float(metrics.get("r2"), decimals=4)
_safe_dataset = html.escape(str(active_dataset))

st.markdown(
    f"""
<div class="dp-masthead">
<div class="dp-masthead-top">
<h1 class="dp-masthead-title">DataPulse AI</h1>
</div>
<p class="dp-masthead-sub">Automated sales ETL, schema validation, Random Forest demand forecasting, and executive revenue telemetry.</p>
<div class="dp-telemetry-strip">
<span class="dp-telemetry-item">Dataset: <strong>{_safe_dataset}</strong></span>
<span class="dp-telemetry-sep">|</span>
<span class="dp-telemetry-item">Scope: <strong>{_scope_head}</strong></span>
<span class="dp-telemetry-sep">|</span>
<span class="dp-telemetry-item">Model R²: <strong>{_r2_head}</strong></span>
</div>
</div>
""",
    unsafe_allow_html=True,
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

    c1, c2, c3, c4 = st.columns([1.35, 1, 1, 0.85])
    with c1:
        st.markdown('<div class="dp-cap dp-cap--primary"></div>', unsafe_allow_html=True)
        st.metric("Total Revenue", _format_currency(disp_revenue))
    with c2:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        st.metric("Valid Orders", _format_number(disp_orders))
    with c3:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        st.metric("Avg Order Value", _format_currency(disp_aov))
    with c4:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        r2_val = metrics.get("r2")
        st.metric(
            "Model R²",
            _format_float(r2_val, decimals=4),
            help="Share of demand variance explained by the Random Forest model (closer to 1.0 is better).",
        )

    plotly_config = {"displayModeBar": "hover", "responsive": True}

    # P0 #1 Fix: Only fall back to global etl["by_category"] when orders_df itself is empty
    if not filtered_df.empty:
        col_trend, col_cat = st.columns([1.45, 1])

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
                    color_discrete_sequence=["#0F4C5C"],
                )
                trend_fig.update_layout(yaxis_tickprefix="₹")
                trend_fig.update_traces(
                    line=dict(color="#0F4C5C", width=2.2),
                    fillcolor="rgba(15, 76, 92, 0.12)",
                    hovertemplate="<b>%{x|%b %d, %Y}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>",
                )
                st.plotly_chart(
                    _apply_clean_plotly_theme(trend_fig),
                    width="stretch",
                    config=plotly_config,
                )

        with col_cat:
            cat_df = (
                filtered_df.groupby("category", as_index=False)["net_revenue"]
                .sum()
                .rename(columns={"net_revenue": "revenue"})
                .sort_values("revenue", ascending=False)
            )
            cat_colors = _mineral_color_map(cat_df["category"].tolist())
            cat_fig = px.bar(
                cat_df,
                x="category",
                y="revenue",
                title="Net Revenue by Category",
                color="category",
                color_discrete_map=cat_colors,
                labels={"category": "Category", "revenue": "Net Revenue (₹)"},
            )
            cat_fig.update_layout(showlegend=False, yaxis_tickprefix="₹")
            cat_fig.update_traces(
                marker_line_width=0,
                hovertemplate="<b>%{x}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>",
            )
            st.plotly_chart(
                _apply_clean_plotly_theme(cat_fig),
                width="stretch",
                config=plotly_config,
            )

        reg_df = (
            filtered_df.groupby("region", as_index=False)["net_revenue"]
            .sum()
            .rename(columns={"net_revenue": "revenue"})
            .sort_values("revenue", ascending=True)
        )
        if not reg_df.empty:
            reg_rank = reg_df.sort_values("revenue", ascending=False)["region"].tolist()
            reg_colors = _mineral_color_map(reg_rank)
            reg_fig = px.bar(
                reg_df,
                x="revenue",
                y="region",
                orientation="h",
                title="Net Revenue by Region",
                color="region",
                color_discrete_map=reg_colors,
                labels={"region": "Region", "revenue": "Net Revenue (₹)"},
            )
            reg_fig.update_layout(showlegend=False, xaxis_tickprefix="₹")
            reg_fig.update_traces(
                marker_line_width=0,
                hovertemplate="<b>%{y}</b><br>Revenue: ₹%{x:,.0f}<extra></extra>",
            )
            st.plotly_chart(
                _apply_clean_plotly_theme(reg_fig),
                width="stretch",
                config=plotly_config,
            )
    elif orders_df.empty and etl.get("by_category"):
        fallback_cats = [str(row["category"]) for row in etl["by_category"]]
        cat_fig = px.bar(
            etl["by_category"],
            x="category",
            y="revenue",
            title="Net Revenue by Category",
            color="category",
            color_discrete_map=_mineral_color_map(fallback_cats),
            labels={"category": "Category", "revenue": "Net Revenue (₹)"},
        )
        cat_fig.update_layout(showlegend=False, yaxis_tickprefix="₹")
        cat_fig.update_traces(
            marker_line_width=0,
            hovertemplate="<b>%{x}</b><br>Revenue: ₹%{y:,.0f}<extra></extra>",
        )
        st.plotly_chart(
            _apply_clean_plotly_theme(cat_fig),
            width="stretch",
            config=plotly_config,
        )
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
        if st.button("Refresh Summary", width="stretch"):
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
        is_gemini = insight_meta.get("source") == "gemini"
        pill_cls = "dp-folio-pill--gemini" if is_gemini else "dp-folio-pill--offline"
        pill_label = "Gemini 2.5 Flash" if is_gemini else "Offline Analytical Fallback"
        pill_svg = (
            '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
            '<path d="M8 1.5L9.8 6.2L14.5 8L9.8 9.8L8 14.5L6.2 9.8L1.5 8L6.2 6.2L8 1.5Z" '
            'stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/></svg>'
            if is_gemini
            else '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
            '<rect x="2.5" y="2.5" width="11" height="11" rx="1.5" stroke="currentColor" stroke-width="1.4"/>'
            '<path d="M5 6H11M5 8.5H11M5 11H8.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>'
        )
        safe_scope = html.escape(str(insight_meta.get("scope", scope_label)))
        st.markdown(
            f'<div class="dp-folio-meta">'
            f'<span>Scope: <strong>{safe_scope}</strong></span>'
            f'<span class="dp-telemetry-sep">|</span>'
            f'<span class="dp-folio-pill {pill_cls}">{pill_svg}<span>{pill_label}</span></span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(insight_meta.get("text", ""))
        if insight_meta.get("source") == "offline" and insight_meta.get("fallback_reason"):
            st.caption(f"Note: {insight_meta['fallback_reason']}")

# ==============================================================================
# TAB 2: DATA & QUALITY
# ==============================================================================
with tab_quality:
    rejected_cnt = etl.get("rejected")
    outliers_cnt = kpis.get("outlier_count")
    rej_cap = "dp-cap--danger" if isinstance(rejected_cnt, (int, float)) and rejected_cnt > 0 else "dp-cap--success"
    out_cap = "dp-cap--warning" if isinstance(outliers_cnt, (int, float)) and outliers_cnt > 0 else "dp-cap--success"

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        st.metric(
            "Total Raw Rows",
            _format_number(etl.get("total_rows")),
            help="Total rows in the latest ingested CSV batch.",
        )
    with q2:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        st.metric(
            "Valid Orders",
            _format_number(kpis.get("total_orders")),
            help="Cumulative unique valid orders currently persisted in SQLite.",
        )
    with q3:
        st.markdown(f'<div class="dp-cap {rej_cap}"></div>', unsafe_allow_html=True)
        st.metric(
            "Rejected Rows",
            _format_number(rejected_cnt),
            help="Rows quarantined to rejected_orders.csv during the latest ETL run.",
        )
    with q4:
        st.markdown(f'<div class="dp-cap {out_cap}"></div>', unsafe_allow_html=True)
        st.metric(
            "Outliers Flagged",
            _format_number(outliers_cnt),
            help="Orders exceeding Q3 + 1.5 × IQR on net revenue (computed across the full dataset).",
        )
    if etl.get("is_incremental"):
        batch_valid_cnt = etl.get("batch_valid_rows")
        batch_note = (
            f" ({batch_valid_cnt:,} valid parsed in latest batch)"
            if isinstance(batch_valid_cnt, int)
            else ""
        )
        st.caption(
            f"Incremental mode: **Total Raw Rows** and **Rejected Rows** reflect the latest CSV batch{batch_note}; "
            "**Valid Orders** and **Outliers Flagged** reflect the cumulative SQLite database."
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
            width="stretch",
            disabled=filtered_df.empty,
        )

    if filtered_df.empty:
        st.info("No orders match the active filters.")
    else:
        st.dataframe(
            filtered_df,
            width="stretch",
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
                width="stretch",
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
            width="stretch",
            disabled=rejected_df.empty,
        )

    if rejected_df.empty:
        st.success("No rejected rows—all ingested records passed schema validation.")
    else:
        st.dataframe(
            rejected_df,
            width="stretch",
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

            safe_reg = html.escape(str(region_in))
            safe_cat = html.escape(str(category_in))
            st.markdown(
                f'<div class="dp-forecast-banner">'
                f'<span>Forecast Ledger: <strong>{safe_reg} · {safe_cat}</strong></span>'
                f'<span>₹{unit_price_in:,.0f} · {discount_pct_whole}% discount · {month_name} ({day_choice})</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            r1, r2 = st.columns(2)
            with r1:
                st.markdown('<div class="dp-cap dp-cap--primary"></div>', unsafe_allow_html=True)
                st.metric(
                    "Predicted Units Sold",
                    f"{result['predicted_units']:.2f} units",
                    delta=(
                        f"80% range: {units_low:.1f}–{units_high:.1f} units"
                        if isinstance(units_low, (int, float)) and isinstance(units_high, (int, float))
                        else None
                    ),
                    delta_color="off",
                )
            with r2:
                st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
                st.metric(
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
    with m1:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        st.metric(
            "MAE",
            _format_float(metrics.get("mae"), decimals=2, suffix=" units"),
            help="Mean Absolute Error on the holdout test split (average unit prediction error).",
        )
    with m2:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        st.metric(
            "RMSE",
            _format_float(metrics.get("rmse"), decimals=2, suffix=" units"),
            help="Root Mean Squared Error on the holdout test split (penalizes larger errors).",
        )
    with m3:
        st.markdown('<div class="dp-cap dp-cap--primary"></div>', unsafe_allow_html=True)
        st.metric(
            "R²",
            _format_float(metrics.get("r2"), decimals=4),
            help="Coefficient of determination on holdout test orders (1.0000 = perfect fit).",
        )
    with m4:
        st.markdown('<div class="dp-cap"></div>', unsafe_allow_html=True)
        st.metric(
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
            color_discrete_sequence=["#0F4C5C"],
            labels={"importance": "Relative Importance", "label": "Feature"},
        )
        imp_fig.update_layout(xaxis_tickformat=".0%")
        imp_fig.update_traces(
            marker_line_width=0,
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.1%}<extra></extra>",
        )
        st.plotly_chart(
            _apply_clean_plotly_theme(imp_fig),
            width="stretch",
            config=plotly_config,
        )
    else:
        st.info("No feature importance data available. Run ETL & Retrain to generate metrics.")
