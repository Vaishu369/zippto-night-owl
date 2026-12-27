"""Zippto Night Owl — Executive Business Intelligence Dashboard (M5).

Run locally:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
RAW_DIR = ROOT / "data" / "raw"

# ── Theme palette (Executive Blue & White) ─────────────────────────────────────
BLUE_DARK = "#0F2B5B"
BLUE_PRIMARY = "#1D4ED8"
BLUE_MID = "#3B82F6"
BLUE_LIGHT = "#93C5FD"
SLATE_TEXT = "#1E293B"
SLATE_MUTED = "#64748B"
BORDER_COLOR = "#E2E8F0"
BG_CARD = "#F8FAFC"
RED_NEG = "#DC2626"
GREEN_POS = "#059669"
AMBER_WARN = "#D97706"

PERIOD_COLORS = {"Night": BLUE_DARK, "Day": BLUE_MID}
GROUP_COLORS = {"free_delivery": BLUE_PRIMARY, "control": "#94A3B8"}

st.set_page_config(
    page_title="Zippto Night Owl | Executive BI",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <style>
        .stApp {{ background-color: #FFFFFF; color: {SLATE_TEXT}; font-family: 'Inter', 'Segoe UI', sans-serif; }}
        section[data-testid="stSidebar"] {{
            background-color: #F1F5F9;
            border-right: 1px solid {BORDER_COLOR};
        }}
        .hero-banner {{
            background: linear-gradient(120deg, {BLUE_DARK} 0%, {BLUE_PRIMARY} 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 18px rgba(15, 43, 91, 0.12);
        }}
        .hero-banner h1 {{ margin: 0; font-size: 1.9rem; font-weight: 700; letter-spacing: -0.02em; color: #FFFFFF; }}
        .hero-banner p {{ margin: 0.35rem 0 0 0; font-size: 0.98rem; color: #DBEAFE; }}
        .kpi-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_COLOR};
            border-top: 3px solid {BLUE_PRIMARY};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.65rem;
        }}
        .kpi-label {{ font-size: 0.76rem; font-weight: 600; color: {SLATE_MUTED}; text-transform: uppercase; letter-spacing: 0.04em; }}
        .kpi-value {{ font-size: 1.45rem; font-weight: 700; color: {BLUE_DARK}; margin-top: 0.25rem; line-height: 1.2; }}
        .kpi-sub {{ font-size: 0.76rem; color: {SLATE_MUTED}; margin-top: 0.2rem; }}
        .section-header {{
            font-size: 1.18rem; font-weight: 700; color: {BLUE_DARK};
            border-bottom: 2px solid #DBEAFE; padding-bottom: 0.3rem; margin: 1.1rem 0 0.75rem 0;
        }}
        .callout {{
            background: #EFF6FF; border-left: 4px solid {BLUE_PRIMARY};
            padding: 0.85rem 1.1rem; border-radius: 6px; font-size: 0.92rem; color: {SLATE_TEXT};
            margin-bottom: 0.9rem;
        }}
        .callout-warn {{
            background: #FEF2F2; border-left: 4px solid {RED_NEG};
            padding: 0.85rem 1.1rem; border-radius: 6px; font-size: 0.92rem; color: {SLATE_TEXT};
            margin-bottom: 0.9rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_inr(val: float) -> str:
    if abs(val) >= 1e7:
        return f"₹{val / 1e7:.2f} Cr"
    if abs(val) >= 1e5:
        return f"₹{val / 1e5:.2f} L"
    return f"₹{val:,.2f}"


def kpi_html(label: str, value: str, sub: str = "", accent: str = BLUE_PRIMARY) -> str:
    return (
        f'<div class="kpi-card" style="border-top-color:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=25, t=48, b=40),
        font=dict(family="Inter, Segoe UI, sans-serif", color=SLATE_TEXT, size=12),
        title_font=dict(size=14, color=BLUE_DARK),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor=BLUE_DARK, font_color="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER_COLOR)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor=BORDER_COLOR)
    return fig


@st.cache_data(show_spinner="Loading processed analytics datasets...")
def load_data() -> dict:
    parquet_path = PROCESSED_DIR / "orders_clean.parquet"
    csv_path = PROCESSED_DIR / "orders_clean.csv"
    if parquet_path.exists():
        orders = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        orders = pd.read_csv(csv_path, parse_dates=["created_at_ist"])
    else:
        st.error(
            "Processed order-level dataset not found (`data/processed/orders_clean.parquet` or `.csv`). "
            "Run `python -m src.cleaning` locally with the competition dataset placed in `data/raw/`."
        )
        st.stop()

    if not pd.api.types.is_datetime64_any_dtype(orders["created_at_ist"]):
        orders["created_at_ist"] = pd.to_datetime(orders["created_at_ist"])

    store_nights = pd.read_csv(PROCESSED_DIR / "store_nights.csv")
    dq_report = pd.read_csv(REPORTS_DIR / "data_quality_report.csv")
    answer_table = pd.read_csv(REPORTS_DIR / "answer_table.csv")
    exp_results = pd.read_csv(REPORTS_DIR / "experiment_results.csv")
    exp_weekly = pd.read_csv(REPORTS_DIR / "experiment_weekly.csv")
    exp_by_city = pd.read_csv(REPORTS_DIR / "experiment_by_city.csv")
    ue_city_night = pd.read_csv(REPORTS_DIR / "ue_by_city_night.csv")
    beh_comp = pd.read_csv(REPORTS_DIR / "customer_behavior_comparison.csv")
    beh_freq = pd.read_csv(REPORTS_DIR / "customer_night_frequency.csv")
    beh_cohorts = pd.read_csv(REPORTS_DIR / "customer_night_cohorts.csv")
    fc_hist = pd.read_csv(REPORTS_DIR / "forecast_historical_weekly.csv")
    fc_eval = pd.read_csv(REPORTS_DIR / "forecast_model_comparison.csv")
    fc_4w = pd.read_csv(REPORTS_DIR / "forecast_4w.csv")
    fc_city = pd.read_csv(REPORTS_DIR / "forecast_city_4w.csv")
    with open(REPORTS_DIR / "experiment_diagnostics.json", "r", encoding="utf-8") as f:
        exp_diag = json.load(f)
    with open(REPORTS_DIR / "forecast_summary.json", "r", encoding="utf-8") as f:
        fc_sum = json.load(f)
    with open(PROCESSED_DIR / "audit_metrics.json", "r", encoding="utf-8") as f:
        audit = json.load(f)

    return {
        "orders": orders,
        "store_nights": store_nights,
        "dq_report": dq_report,
        "answer_table": answer_table,
        "exp_results": exp_results,
        "exp_weekly": exp_weekly,
        "exp_by_city": exp_by_city,
        "exp_diag": exp_diag,
        "ue_city_night": ue_city_night,
        "beh_comp": beh_comp,
        "beh_freq": beh_freq,
        "beh_cohorts": beh_cohorts,
        "fc_hist": fc_hist,
        "fc_eval": fc_eval,
        "fc_4w": fc_4w,
        "fc_city": fc_city,
        "fc_sum": fc_sum,
        "audit": audit,
    }


data = load_data()
orders_all: pd.DataFrame = data["orders"]

# ── Sidebar Filters & Navigation ──────────────────────────────────────────────
st.sidebar.markdown(f"<h2 style='color:{BLUE_DARK};margin-bottom:0;'>Zippto Night Owl</h2>", unsafe_allow_html=True)
st.sidebar.caption("Round 2 BI Solution · Real Processed Data")

section = st.sidebar.radio(
    "Navigate Section",
    [
        "1. Executive Overview",
        "2. Orders & GMV",
        "3. Night vs Day Comparison",
        "4. City-wise Performance",
        "5. Contribution Margin & Unit Economics",
        "6. Hourly Performance",
        "7. Customer Repeat & Cohorts",
        "8. Refund Analysis",
        "9. Delivery Performance",
        "10. Free Delivery Experiment",
        "11. Night Demand Forecast",
        "12. Q1–Q12 Answer Table & DQ Audit",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Global Filters")

scope_mode = st.sidebar.radio("Date Scope", ["Since Launch (W9–W16)", "All 16 Weeks (W1–W16)"], index=0)

all_cities = sorted(orders_all["city"].unique().tolist())
sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities)

avail_weeks = sorted(orders_all.loc[orders_all["since_launch"], "week_num"].unique().tolist()) if scope_mode.startswith("Since") else sorted(orders_all["week_num"].unique().tolist())
wk_min, wk_max = int(min(avail_weeks)), int(max(avail_weeks))
sel_weeks = st.sidebar.slider("Week Range", min_value=wk_min, max_value=wk_max, value=(wk_min, wk_max))

all_bands = [
    "Night (00-04)",
    "Morning (06-12)",
    "Afternoon (12-18)",
    "Evening Peak (18-22)",
    "Late Night (22-00)",
]
present_bands = [b for b in all_bands if b in orders_all["hour_band"].unique()]
sel_bands = st.sidebar.multiselect("Hour Band (IST)", present_bands, default=present_bands)

all_groups = sorted(orders_all["experiment_group"].unique().tolist())
sel_groups = st.sidebar.multiselect("Experiment Group", all_groups, default=all_groups)

# Apply filters dynamically
df = orders_all.loc[
    (orders_all["city"].isin(sel_cities))
    & (orders_all["week_num"].between(sel_weeks[0], sel_weeks[1]))
    & (orders_all["hour_band"].isin(sel_bands))
    & (orders_all["experiment_group"].isin(sel_groups))
].copy()
if scope_mode.startswith("Since"):
    df = df.loc[df["since_launch"]].copy()

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>Zippto Night Owl — Executive Analytics & Experiment BI</h1>
        <p>Filtered scope: <b>{scope_mode}</b> · Weeks {sel_weeks[0]}–{sel_weeks[1]} · {len(sel_cities)}/4 Cities · {len(df):,} Delivered Orders</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No orders match the current filter selection. Please widen one or more sidebar filters.")
    st.stop()


# ── Shared KPI strip (always visible at top!) ─────────────────────────────────
def render_kpi_strip(frame: pd.DataFrame) -> None:
    n_ord = len(frame)
    gmv = frame["gmv"].sum()
    net_gmv = frame["net_gmv"].sum()
    aov = gmv / n_ord if n_ord else 0.0
    cm_po = frame["contribution_margin"].mean() if n_ord else 0.0
    night_share = 100.0 * frame["is_night"].mean() if n_ord else 0.0
    ontime = 100.0 * frame["is_on_time"].mean() if n_ord else 0.0
    night_sub = frame.loc[frame["is_night"]]
    if len(night_sub) > 0:
        repeat_rate = 100.0 * (night_sub.groupby("customer_id").size() >= 2).mean()
        repeat_sub = f"{night_sub['customer_id'].nunique():,} night customers"
    else:
        repeat_rate = 0.0
        repeat_sub = "No night orders in filter"

    r1 = st.columns(4)
    r1[0].markdown(kpi_html("Total Delivered Orders", f"{n_ord:,}", f"{frame['customer_id'].nunique():,} active customers"), unsafe_allow_html=True)
    r1[1].markdown(kpi_html("Gross GMV", fmt_inr(gmv), f"Avg ₹{gmv / max(frame['week_num'].nunique(),1) / 1e5:,.1f}L / week"), unsafe_allow_html=True)
    r1[2].markdown(kpi_html("Net GMV (After Refunds)", fmt_inr(net_gmv), f"Refund rate: {100 * frame['refund_amount'].sum() / gmv:.2f}%"), unsafe_allow_html=True)
    r1[3].markdown(kpi_html("Average Order Value", f"₹{aov:,.2f}", f"Avg disc: ₹{frame['discount'].mean():.2f}/order"), unsafe_allow_html=True)

    r2 = st.columns(4)
    cm_accent = GREEN_POS if cm_po >= 0 else RED_NEG
    r2[0].markdown(kpi_html("Contribution Margin / Order", f"₹{cm_po:,.2f}", f"Total CM: {fmt_inr(frame['contribution_margin'].sum())}", accent=cm_accent), unsafe_allow_html=True)
    r2[1].markdown(kpi_html("Night Order Share", f"{night_share:.2f}%", f"{int(frame['is_night'].sum()):,} night orders"), unsafe_allow_html=True)
    r2[2].markdown(kpi_html("Night Repeat Rate", f"{repeat_rate:.2f}%", repeat_sub), unsafe_allow_html=True)
    r2[3].markdown(kpi_html("On-Time Delivery %", f"{ontime:.2f}%", f"Avg {frame['delivered_minutes'].mean():.1f} min delivery"), unsafe_allow_html=True)


render_kpi_strip(df)

# ── Section Renderers ─────────────────────────────────────────────────────────
if section == "1. Executive Overview":
    st.markdown('<div class="section-header">CFO vs Growth Debate — Evidence Summary</div>', unsafe_allow_html=True)

    post_ref = orders_all.loc[orders_all["since_launch"]]
    n_cm = post_ref.loc[post_ref["is_night"], "contribution_margin"].mean()
    d_cm = post_ref.loc[~post_ref["is_night"], "contribution_margin"].mean()
    n_tot_cm = post_ref.loc[post_ref["is_night"], "contribution_margin"].sum()
    worst_city = data["ue_city_night"].iloc[0]
    best_city = data["ue_city_night"].iloc[-1]
    exp_primary = data["exp_results"].iloc[0]
    exp_cm_u = data["exp_results"].loc[data["exp_results"]["metric"] == "Night Contribution Margin per Assigned User"].iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="callout-warn"><b>CFO Concern Validated (Overall Post-Launch):</b><br/>'
            f'Night orders deliver <b>₹{n_cm:,.2f}/order</b> CM vs Day <b>₹{d_cm:,.2f}/order</b> '
            f'(total 8-week night CM: <b>{fmt_inr(n_tot_cm)}</b>). '
            f'<b>{worst_city["city"]}</b> is the worst performer at <b>₹{worst_city["cm_per_order"]:,.2f}/night order</b> '
            f'({worst_city["orders_per_store_night"]:.1f} orders/store-night).</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="callout"><b>Free Delivery Experiment Finding (ITT, N=42,000):</b><br/>'
            f'Free delivery lifted night orders/user by <b>{exp_primary["lift_pct"]:+.2f}%</b> '
            f'(p = {exp_primary["p_value"]:.2e}), BUT changed night CM/assigned user by '
            f'<b>₹{exp_cm_u["abs_diff"]:+,.2f}</b> (p = {exp_cm_u["p_value"]:.3g}). '
            f'Best city: <b>{best_city["city"]}</b> at <b>₹{best_city["cm_per_order"]:,.2f}/night order</b>.</div>',
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns(2)
    with col_a:
        wk = df.groupby(["week_num", "period_label"], as_index=False).agg(orders=("order_id", "count"), cm=("contribution_margin", "sum"))
        fig = px.bar(
            wk, x="week_num", y="orders", color="period_label",
            color_discrete_map=PERIOD_COLORS, barmode="stack",
            title="Weekly Delivered Orders (Night vs Day)",
            labels={"week_num": "Week Number", "orders": "Orders", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with col_b:
        cp = df.groupby(["city", "period_label"], as_index=False).agg(cm_per_order=("contribution_margin", "mean"), orders=("order_id", "count"))
        fig2 = px.bar(
            cp, x="city", y="cm_per_order", color="period_label",
            color_discrete_map=PERIOD_COLORS, barmode="group",
            title="Contribution Margin per Order by City",
            labels={"city": "City", "cm_per_order": "CM / Order (₹)", "period_label": "Period"},
            hover_data=["orders"],
        )
        fig2.add_hline(y=0, line_dash="dash", line_color=RED_NEG, line_width=1.5)
        st.plotly_chart(style_fig(fig2), width="stretch")

elif section == "2. Orders & GMV":
    st.markdown('<div class="section-header">Order Volume & GMV Trends</div>', unsafe_allow_html=True)
    wk_gmv = df.groupby(["week_num", "week_start"], as_index=False).agg(
        orders=("order_id", "count"), gmv=("gmv", "sum"), net_gmv=("net_gmv", "sum"), refunds=("refund_amount", "sum")
    )
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=wk_gmv["week_start"], y=wk_gmv["gmv"], mode="lines+markers", name="Gross GMV", line=dict(color=BLUE_PRIMARY, width=3)))
        fig.add_trace(go.Scatter(x=wk_gmv["week_start"], y=wk_gmv["net_gmv"], mode="lines+markers", name="Net GMV", line=dict(color=BLUE_LIGHT, width=2, dash="dash")))
        fig.update_layout(title="Weekly Gross vs Net GMV (₹)", xaxis_title="Week Start", yaxis_title="INR (₹)")
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        daily = df.groupby(["order_date", "period_label"], as_index=False).agg(orders=("order_id", "count"))
        fig2 = px.line(
            daily, x="order_date", y="orders", color="period_label",
            color_discrete_map=PERIOD_COLORS, title="Daily Delivered Orders Trend",
            labels={"order_date": "Date (IST)", "orders": "Orders", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig2), width="stretch")

    st.dataframe(
        wk_gmv.assign(aov=wk_gmv["gmv"] / wk_gmv["orders"], refund_rate_pct=100 * wk_gmv["refunds"] / wk_gmv["gmv"]).round(2),
        width="stretch", hide_index=True,
    )

elif section == "3. Night vs Day Comparison":
    st.markdown('<div class="section-header">Night (00:00–04:00 IST) vs Day Economics & SLA</div>', unsafe_allow_html=True)
    comp = df.groupby("period_label", as_index=False).agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        net_gmv=("net_gmv", "sum"),
        aov=("gmv", "mean"),
        discount_po=("discount", "mean"),
        delivery_fee_po=("delivery_fee", "mean"),
        net_rev_po=("net_revenue", "mean"),
        rider_cost_po=("rider_cost", "mean"),
        pkg_cost_po=("packaging_cost", "mean"),
        store_cost_po=("allocated_night_store_cost", "mean"),
        cm_po=("contribution_margin", "mean"),
        cm_ref_adj_po=("contribution_margin_refund_adj", "mean"),
        on_time_pct=("is_on_time", lambda s: 100 * s.mean()),
        avg_min=("delivered_minutes", "mean"),
        refund_rate_pct=("refund_amount", lambda s: 0.0),
    )
    rr = df.groupby("period_label").apply(lambda g: 100 * g["refund_amount"].sum() / g["gmv"].sum(), include_groups=False)
    comp["refund_rate_pct"] = comp["period_label"].map(rr)

    c1, c2 = st.columns(2)
    with c1:
        metrics_long = comp.melt(
            id_vars="period_label",
            value_vars=["net_rev_po", "rider_cost_po", "pkg_cost_po", "store_cost_po", "cm_po"],
            var_name="metric", value_name="inr_per_order",
        )
        label_map = {
            "net_rev_po": "Net Revenue",
            "rider_cost_po": "Rider Cost",
            "pkg_cost_po": "Packaging",
            "store_cost_po": "Store Fixed",
            "cm_po": "Contribution Margin",
        }
        metrics_long["metric"] = metrics_long["metric"].map(label_map)
        fig = px.bar(
            metrics_long, x="metric", y="inr_per_order", color="period_label",
            color_discrete_map=PERIOD_COLORS, barmode="group",
            title="Per-Order Unit Economics Bridge (₹)",
            labels={"metric": "Component", "inr_per_order": "₹ / Order", "period_label": "Period"},
        )
        fig.add_hline(y=0, line_dash="dash", line_color=RED_NEG)
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        sla_long = comp.melt(id_vars="period_label", value_vars=["on_time_pct", "refund_rate_pct"], var_name="kpi", value_name="pct")
        sla_long["kpi"] = sla_long["kpi"].map({"on_time_pct": "On-Time Delivery %", "refund_rate_pct": "Refund Rate (% GMV)"})
        fig2 = px.bar(
            sla_long, x="kpi", y="pct", color="period_label",
            color_discrete_map=PERIOD_COLORS, barmode="group",
            title="Service Quality: On-Time % & Refund Rate",
            labels={"kpi": "Metric", "pct": "%", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig2), width="stretch")

    st.dataframe(comp.round(2), width="stretch", hide_index=True)

elif section == "4. City-wise Performance":
    st.markdown('<div class="section-header">City-wise Scale, Density & Night Break-Even Analysis</div>', unsafe_allow_html=True)
    city_p = df.groupby(["city", "period_label"], as_index=False).agg(
        orders=("order_id", "count"),
        net_gmv=("net_gmv", "sum"),
        aov=("gmv", "mean"),
        cm_per_order=("contribution_margin", "mean"),
        total_cm=("contribution_margin", "sum"),
        on_time_pct=("is_on_time", lambda s: 100 * s.mean()),
    )
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            city_p, x="city", y="net_gmv", color="period_label", barmode="stack",
            color_discrete_map=PERIOD_COLORS, title="Net GMV by City (₹)",
            labels={"city": "City", "net_gmv": "Net GMV (₹)", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        ue_cn = data["ue_city_night"].copy()
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=ue_cn["city"], y=ue_cn["orders_per_store_night"], name="Actual Orders / Store-Night", marker_color=BLUE_PRIMARY))
        fig2.add_trace(go.Bar(x=ue_cn["city"], y=ue_cn["breakeven_orders_per_store_night"], name="Break-Even Orders / Store-Night", marker_color="#CBD5E1"))
        fig2.update_layout(barmode="group", title="Night Break-Even: Actual vs Required Orders / Store-Night", yaxis_title="Orders / Store-Night")
        st.plotly_chart(style_fig(fig2), width="stretch")

    st.markdown("#### Night-Only City Break-Even Table (Full Post-Launch Baseline)")
    cols_show = [
        "city", "orders", "total_store_nights", "orders_per_store_night",
        "breakeven_orders_per_store_night", "gap_to_breakeven",
        "aov", "cm_before_store_per_order", "night_store_cost_per_order",
        "cm_per_order", "contribution_margin",
    ]
    st.dataframe(data["ue_city_night"][cols_show].round(2), width="stretch", hide_index=True)

elif section == "5. Contribution Margin & Unit Economics":
    st.markdown('<div class="section-header">Waterfall Decomposition & Store-Level Margin</div>', unsafe_allow_html=True)
    period_choice = st.radio("Inspect Period", ["Night", "Day"], horizontal=True)
    sub = df.loc[df["period_label"] == period_choice]
    if sub.empty:
        st.info(f"No {period_choice} orders in current filters.")
    else:
        gm_goods = sub["gross_margin_goods"].mean()
        fee = sub["delivery_fee"].mean()
        rider = -sub["rider_cost"].mean()
        pkg = -sub["packaging_cost"].mean()
        store = -sub["allocated_night_store_cost"].mean()
        cm = sub["contribution_margin"].mean()

        wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "relative", "relative", "relative", "total"],
            x=["22% × (GMV - Disc)", "Delivery Fee", "Rider Cost", "Packaging", "Night Store Fixed", "CM / Order"],
            y=[gm_goods, fee, rider, pkg, store, cm],
            text=[f"₹{v:+.2f}" for v in [gm_goods, fee, rider, pkg, store, cm]],
            textposition="outside",
            increasing=dict(marker=dict(color=GREEN_POS)),
            decreasing=dict(marker=dict(color=RED_NEG)),
            totals=dict(marker=dict(color=BLUE_DARK if cm >= 0 else RED_NEG)),
        ))
        wf.update_layout(title=f"{period_choice} Order Contribution Margin Waterfall (₹ / Order)", yaxis_title="₹ / Order")
        st.plotly_chart(style_fig(wf, height=420), width="stretch")

        # Store-level drill-down
        store_agg = sub.groupby(["city", "store_id"], as_index=False).agg(
            orders=("order_id", "count"),
            aov=("gmv", "mean"),
            net_rev_po=("net_revenue", "mean"),
            rider_po=("rider_cost", "mean"),
            store_po=("allocated_night_store_cost", "mean"),
            cm_po=("contribution_margin", "mean"),
            total_cm=("contribution_margin", "sum"),
        ).sort_values("cm_po")
        fig_s = px.bar(
            store_agg, x="store_id", y="cm_po", color="city",
            title=f"{period_choice} Contribution Margin per Order by Store",
            labels={"store_id": "Store ID", "cm_po": "CM / Order (₹)"},
            hover_data=["orders", "total_cm"],
        )
        fig_s.add_hline(y=0, line_dash="dash", line_color=RED_NEG)
        st.plotly_chart(style_fig(fig_s), width="stretch")
        st.dataframe(store_agg.round(2), width="stretch", hide_index=True)

elif section == "6. Hourly Performance":
    st.markdown('<div class="section-header">Hourly Demand, Rider Cost & Margin Profile (IST)</div>', unsafe_allow_html=True)
    hr = df.groupby(["order_hour", "period_label"], as_index=False).agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        cm_per_order=("contribution_margin", "mean"),
        rider_cost=("rider_cost", "mean"),
        on_time_pct=("is_on_time", lambda s: 100 * s.mean()),
    ).sort_values("order_hour")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            hr, x="order_hour", y="orders", color="period_label",
            color_discrete_map=PERIOD_COLORS, title="Order Volume by IST Hour",
            labels={"order_hour": "Hour (IST)", "orders": "Orders", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        fig2 = px.line(
            hr, x="order_hour", y="cm_per_order", markers=True,
            title="Contribution Margin per Order by IST Hour",
            labels={"order_hour": "Hour (IST)", "cm_per_order": "CM / Order (₹)"},
        )
        fig2.update_traces(line=dict(color=BLUE_PRIMARY, width=3))
        fig2.add_hline(y=0, line_dash="dash", line_color=RED_NEG)
        st.plotly_chart(style_fig(fig2), width="stretch")

    # Heatmap City x Hour (CM/order)
    piv = df.pivot_table(index="city", columns="order_hour", values="contribution_margin", aggfunc="mean")
    fig_hm = px.imshow(
        piv, text_auto=".0f", aspect="auto",
        color_continuous_scale=["#DC2626", "#FFFFFF", "#1D4ED8"], color_continuous_midpoint=0,
        title="Heatmap: Contribution Margin per Order (City × IST Hour)",
        labels=dict(x="Hour (IST)", y="City", color="CM / Order (₹)"),
    )
    st.plotly_chart(style_fig(fig_hm, height=320), width="stretch")

elif section == "7. Customer Repeat & Cohorts":
    st.markdown('<div class="section-header">Customer Behavior, Repeat Frequency & Weekly Night Cohorts (Descriptive)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="callout"><b>Analytical Note:</b> Comparisons between night users and day-only users are '
        '<b>descriptive</b> (selection bias: heavier buyers are more likely to order at night). '
        'Use Section 10 (A/B Experiment) for causal conclusions.</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        fd = data["beh_freq"]
        fig = px.bar(
            fd, x="freq_bucket", y="pct_customers", text=fd["pct_customers"].round(1).astype(str) + "%",
            title="Night Order Frequency Distribution (Among Night Users)",
            labels={"freq_bucket": "Night Orders (W9–W16)", "pct_customers": "% of Night Customers"},
            color_discrete_sequence=[BLUE_PRIMARY],
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        coh = data["beh_cohorts"].set_index("cohort_week")
        ret_cols = [c for c in coh.columns if c != "cohort_size"]
        fig_c = px.imshow(
            coh[ret_cols], text_auto=".1f", aspect="auto",
            color_continuous_scale="Blues",
            title="Weekly Night-User Retention Matrix (%)",
            labels=dict(x="Weeks Since First Night Order", y="Cohort Week", color="Retention %"),
        )
        st.plotly_chart(style_fig(fig_c), width="stretch")

    st.markdown("#### Night Users vs Day-Only Users vs Inactive (Post-Launch Descriptive Comparison)")
    st.dataframe(data["beh_comp"].round(2), width="stretch", hide_index=True)

elif section == "8. Refund Analysis":
    st.markdown('<div class="section-header">Refund Rate Analysis (Linked via Parent Order ID)</div>', unsafe_allow_html=True)
    rc = df.groupby(["city", "period_label"], as_index=False).agg(
        orders=("order_id", "count"),
        refunded_orders=("is_refunded", "sum"),
        gmv=("gmv", "sum"),
        refund_amount=("refund_amount", "sum"),
    )
    rc["refund_gmv_rate_pct"] = 100 * rc["refund_amount"] / rc["gmv"]
    rc["refund_order_rate_pct"] = 100 * rc["refunded_orders"] / rc["orders"]

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            rc, x="city", y="refund_gmv_rate_pct", color="period_label", barmode="group",
            color_discrete_map=PERIOD_COLORS, title="Refund Rate (% of GMV) by City & Period",
            labels={"city": "City", "refund_gmv_rate_pct": "Refund Rate (% GMV)", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        rw = df.groupby(["week_num", "period_label"], as_index=False).agg(gmv=("gmv", "sum"), ref=("refund_amount", "sum"))
        rw["refund_rate_pct"] = 100 * rw["ref"] / rw["gmv"]
        fig2 = px.line(
            rw, x="week_num", y="refund_rate_pct", color="period_label", markers=True,
            color_discrete_map=PERIOD_COLORS, title="Weekly Refund Rate Trend (% GMV)",
            labels={"week_num": "Week", "refund_rate_pct": "Refund Rate (%)", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig2), width="stretch")
    st.dataframe(rc.round(2), width="stretch", hide_index=True)

elif section == "9. Delivery Performance":
    st.markdown('<div class="section-header">On-Time SLA & Delivery Time Analysis</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        dp = df.groupby(["city", "period_label"], as_index=False).agg(
            on_time_pct=("is_on_time", lambda s: 100 * s.mean()),
            avg_min=("delivered_minutes", "mean"),
        )
        fig = px.bar(
            dp, x="city", y="on_time_pct", color="period_label", barmode="group",
            color_discrete_map=PERIOD_COLORS, title="On-Time Delivery % by City & Period",
            labels={"city": "City", "on_time_pct": "On-Time %", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        hr_sla = df.groupby(["order_hour", "period_label"], as_index=False).agg(
            on_time_pct=("is_on_time", lambda s: 100 * s.mean()),
            avg_min=("delivered_minutes", "mean"),
        )
        fig2 = px.line(
            hr_sla, x="order_hour", y="on_time_pct", color="period_label", markers=True,
            color_discrete_map=PERIOD_COLORS, title="On-Time Delivery % by IST Hour",
            labels={"order_hour": "Hour (IST)", "on_time_pct": "On-Time %", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig2), width="stretch")

    # Delivery time distribution
    sample_df = df.sample(min(25000, len(df)), random_state=42)
    fig3 = px.histogram(
        sample_df, x="delivered_minutes", color="period_label", barmode="overlay",
        histnorm="percent", opacity=0.65, color_discrete_map=PERIOD_COLORS,
        title="Delivery Minutes Distribution (Sampled 25k Orders)",
        labels={"delivered_minutes": "Delivered Minutes", "period_label": "Period"},
    )
    st.plotly_chart(style_fig(fig3, height=340), width="stretch")

elif section == "10. Free Delivery Experiment":
    st.markdown('<div class="section-header">Intention-to-Treat (ITT) A/B Experiment: Free Night Delivery</div>', unsafe_allow_html=True)
    diag = data["exp_diag"]
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi_html("Assigned Users", f"{diag['n_total']:,}", f"T={diag['n_treat']:,} | C={diag['n_control']:,}"), unsafe_allow_html=True)
    m2.markdown(kpi_html("SRM Check p-value", f"{diag['srm_p_value']:.4f}", "Balanced (p > 0.05)" if diag["srm_p_value"] > 0.05 else "SRM Alert", accent=GREEN_POS if diag["srm_p_value"] > 0.05 else RED_NEG), unsafe_allow_html=True)
    m3.markdown(kpi_html("City Balance p-value", f"{diag['city_balance_p_value']:.4f}", "Balanced across cities"), unsafe_allow_html=True)
    m4.markdown(kpi_html("Novelty Trend Slope", f"{diag['novelty_lift_slope_pp_per_week']:+.2f} pp/wk", f"p = {diag['novelty_lift_trend_p_value']:.3f}"), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        ew = data["exp_weekly"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ew["week_num"], y=ew["lift_pct"], mode="lines+markers",
            name="% Lift (Free Delivery vs Control)", line=dict(color=BLUE_PRIMARY, width=3),
            error_y=dict(
                type="data", symmetric=False,
                array=ew["lift_ci_95_high"] - ew["lift_pct"],
                arrayminus=ew["lift_pct"] - ew["lift_ci_95_low"],
                color=BLUE_LIGHT,
            ),
        ))
        fig.add_hline(y=0, line_dash="dash", line_color=RED_NEG)
        fig.update_layout(title="Weekly Night Order Lift % (with 95% CI) — Novelty Check", xaxis_title="Week Number", yaxis_title="Lift (%)")
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        ec = data["exp_by_city"]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=ec["city"], y=ec["lift_pct"], name="Order Lift %", marker_color=BLUE_PRIMARY,
            error_y=dict(
                type="data", symmetric=False,
                array=ec["lift_ci_95_high"] - ec["lift_pct"],
                arrayminus=ec["lift_pct"] - ec["lift_ci_95_low"],
                color=BLUE_LIGHT,
            ),
        ))
        fig2.add_hline(y=0, line_dash="dash", line_color=RED_NEG)
        fig2.update_layout(title="Experiment Night Order Lift % by City (95% CI)", yaxis_title="Lift (%)")
        st.plotly_chart(style_fig(fig2), width="stretch")

    st.markdown("#### Full Statistical Results Table (ITT + Balance Checks)")
    st.dataframe(data["exp_results"].round(4), width="stretch", hide_index=True)

elif section == "11. Night Demand Forecast":
    st.markdown('<div class="section-header">4-Week Night Demand Forecast (W17–W20)</div>', unsafe_allow_html=True)
    fc_sum = data["fc_sum"]
    st.markdown(
        f'<div class="callout"><b>Best Backtest Model (W15–W16 Holdout):</b> <b>{fc_sum["best_backtest_model"]}</b> '
        f'(MAPE = {fc_sum["best_backtest_mape_pct"]:.2f}%). '
        f'OLS trend slope: <b>{fc_sum["ols_weekly_slope_orders"]:+.1f} orders/week</b> (p = {fc_sum["ols_trend_p_value"]:.3f}).</div>',
        unsafe_allow_html=True,
    )
    sel_model = st.selectbox("Select Forecast Model to Plot", data["fc_4w"]["model"].unique().tolist(), index=0)
    f_hist = data["fc_hist"]
    f_sel = data["fc_4w"].loc[data["fc_4w"]["model"] == sel_model]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f_hist["week_num"], y=f_hist["night_orders"], mode="lines+markers", name="Actual Night Orders", line=dict(color=BLUE_DARK, width=3)))
    fig.add_trace(go.Scatter(
        x=pd.concat([f_hist["week_num"].iloc[-1:], f_sel["week_num"]]),
        y=pd.concat([f_hist["night_orders"].iloc[-1:], f_sel["forecast_night_orders"]]),
        mode="lines+markers", name=f"Forecast ({sel_model})", line=dict(color=BLUE_MID, width=3, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=list(f_sel["week_num"]) + list(f_sel["week_num"])[::-1],
        y=list(f_sel["pi_95_high"]) + list(f_sel["pi_95_low"])[::-1],
        fill="toself", fillcolor="rgba(59, 130, 246, 0.16)", line=dict(color="rgba(255,255,255,0)"),
        name="95% Prediction Interval",
    ))
    fig.update_layout(title=f"Weekly Night Orders: Actuals (W9–W16) & 4-Week Forecast ({sel_model})", xaxis_title="Week Number", yaxis_title="Night Orders")
    st.plotly_chart(style_fig(fig, height=400), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Holdout Backtest Comparison (Train W9–W14 → Test W15–W16)")
        st.dataframe(data["fc_eval"].round(2), width="stretch", hide_index=True)
    with c2:
        st.markdown("#### City-Level 4-Week OLS Forecast")
        st.dataframe(data["fc_city"].round(1), width="stretch", hide_index=True)

    st.markdown("**Key Forecast Limitations:**")
    for lim in fc_sum["limitations"]:
        st.markdown(f"- {lim}")

elif section == "12. Q1–Q12 Answer Table & DQ Audit":
    st.markdown('<div class="section-header">Consolidated Business Questions (Q1–Q12 — SQL == Python Verified)</div>', unsafe_allow_html=True)
    st.dataframe(
        data["answer_table"][["question_id", "business_question", "answer", "python_validation", "sql_validation", "status", "business_interpretation"]],
        width="stretch", hide_index=True,
    )
    st.markdown('<div class="section-header">Data Quality & Cleaning Report (M1)</div>', unsafe_allow_html=True)
    st.dataframe(data["dq_report"], width="stretch", hide_index=True)
