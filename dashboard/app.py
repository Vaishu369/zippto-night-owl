"""Zippto Night Owl — Executive Business Intelligence Dashboard (M5).

Privacy-safe & cloud-ready: runs seamlessly on Streamlit Community Cloud using
only aggregated, non-PII summary tables in reports/ (zero customer-level rows).

Run locally:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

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

PERIOD_COLORS = {"Night": BLUE_DARK, "Day": BLUE_MID}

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


def _agg_metrics(frame: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Compute exact weighted KPIs from the pre-aggregated dashboard cube."""
    sum_cols = [
        "orders",
        "gmv",
        "discount",
        "refund_amount",
        "net_gmv",
        "delivery_fee",
        "gross_margin_goods",
        "net_revenue",
        "rider_cost",
        "packaging_cost",
        "allocated_night_store_cost",
        "contribution_margin",
        "contribution_margin_refund_adj",
        "on_time_orders",
        "refunded_orders",
        "delivered_minutes_sum",
    ]
    if group_cols:
        g = frame.groupby(group_cols, as_index=False)[sum_cols].sum()
    else:
        g = frame[sum_cols].sum().to_frame().T

    n = g["orders"].replace(0, float("nan"))
    gmv_nz = g["gmv"].replace(0, float("nan"))
    g["aov"] = g["gmv"] / n
    g["discount_po"] = g["discount"] / n
    g["delivery_fee_po"] = g["delivery_fee"] / n
    g["gm_goods_po"] = g["gross_margin_goods"] / n
    g["net_rev_po"] = g["net_revenue"] / n
    g["rider_cost_po"] = g["rider_cost"] / n
    g["pkg_cost_po"] = g["packaging_cost"] / n
    g["store_cost_po"] = g["allocated_night_store_cost"] / n
    g["cm_po"] = g["contribution_margin"] / n
    g["cm_ref_adj_po"] = g["contribution_margin_refund_adj"] / n
    g["on_time_pct"] = 100.0 * g["on_time_orders"] / n
    g["avg_min"] = g["delivered_minutes_sum"] / n
    g["refund_rate_pct"] = 100.0 * g["refund_amount"] / gmv_nz
    g["refund_order_rate_pct"] = 100.0 * g["refunded_orders"] / n
    return g


@st.cache_data(show_spinner="Loading analytics summary tables...")
def load_data() -> dict:
    agg = pd.read_csv(REPORTS_DIR / "dashboard_agg.csv")
    daily_agg = pd.read_csv(REPORTS_DIR / "dashboard_daily_agg.csv")
    deliv_hist = pd.read_csv(REPORTS_DIR / "dashboard_delivery_hist.csv")
    dq_report = pd.read_csv(REPORTS_DIR / "data_quality_report.csv")
    answer_table = pd.read_csv(REPORTS_DIR / "answer_table.csv")
    exp_results = pd.read_csv(REPORTS_DIR / "experiment_results.csv")
    exp_weekly = pd.read_csv(REPORTS_DIR / "experiment_weekly.csv")
    exp_by_city = pd.read_csv(REPORTS_DIR / "experiment_by_city.csv")
    ue_city_night = pd.read_csv(REPORTS_DIR / "ue_by_city_night.csv")
    ue_period = pd.read_csv(REPORTS_DIR / "ue_by_period.csv")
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

    return {
        "agg": agg,
        "daily_agg": daily_agg,
        "deliv_hist": deliv_hist,
        "dq_report": dq_report,
        "answer_table": answer_table,
        "exp_results": exp_results,
        "exp_weekly": exp_weekly,
        "exp_by_city": exp_by_city,
        "exp_diag": exp_diag,
        "ue_city_night": ue_city_night,
        "ue_period": ue_period,
        "beh_comp": beh_comp,
        "beh_freq": beh_freq,
        "beh_cohorts": beh_cohorts,
        "fc_hist": fc_hist,
        "fc_eval": fc_eval,
        "fc_4w": fc_4w,
        "fc_city": fc_city,
        "fc_sum": fc_sum,
    }


data = load_data()
agg_all: pd.DataFrame = data["agg"]

# ── Sidebar Filters & Navigation ──────────────────────────────────────────────
st.sidebar.markdown(f"<h2 style='color:{BLUE_DARK};margin-bottom:0;'>Zippto Night Owl</h2>", unsafe_allow_html=True)
st.sidebar.caption("Round 2 BI Solution · Public Aggregated Mode")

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

all_cities = sorted(agg_all["city"].unique().tolist())
sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities)

avail_weeks = (
    sorted(agg_all.loc[agg_all["since_launch"], "week_num"].unique().tolist())
    if scope_mode.startswith("Since")
    else sorted(agg_all["week_num"].unique().tolist())
)
wk_min, wk_max = int(min(avail_weeks)), int(max(avail_weeks))
sel_weeks = st.sidebar.slider("Week Range", min_value=wk_min, max_value=wk_max, value=(wk_min, wk_max))

all_bands = [
    "Night (00-04)",
    "Morning (06-12)",
    "Afternoon (12-18)",
    "Evening Peak (18-22)",
    "Late Night (22-00)",
]
present_bands = [b for b in all_bands if b in agg_all["hour_band"].unique()]
sel_bands = st.sidebar.multiselect("Hour Band (IST)", present_bands, default=present_bands)

all_groups = sorted(agg_all["experiment_group"].unique().tolist())
sel_groups = st.sidebar.multiselect("Experiment Group", all_groups, default=all_groups)

mask = (
    agg_all["city"].isin(sel_cities)
    & agg_all["week_num"].between(sel_weeks[0], sel_weeks[1])
    & agg_all["hour_band"].isin(sel_bands)
    & agg_all["experiment_group"].isin(sel_groups)
)
if scope_mode.startswith("Since"):
    mask = mask & agg_all["since_launch"]

df = agg_all.loc[mask].copy()
total_orders = int(df["orders"].sum())

# ── Hero Banner ───────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>Zippto Night Owl — Executive Analytics & Experiment BI</h1>
        <p>Scope: <b>{scope_mode}</b> · Weeks {sel_weeks[0]}–{sel_weeks[1]} · {len(sel_cities)}/4 Cities · {total_orders:,} Delivered Orders · Privacy-Safe Aggregated Data</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if df.empty or total_orders == 0:
    st.warning("No orders match the current filter selection. Please widen one or more sidebar filters.")
    st.stop()


# ── Shared KPI strip ──────────────────────────────────────────────────────────
def render_kpi_strip(frame: pd.DataFrame) -> None:
    tot = _agg_metrics(frame).iloc[0]
    n_ord = int(tot["orders"])
    n_night = int(frame.loc[frame["is_night"], "orders"].sum())
    night_share = 100.0 * n_night / n_ord if n_ord else 0.0
    n_weeks = max(frame["week_num"].nunique(), 1)
    q8_val = str(data["answer_table"].loc[data["answer_table"]["question_id"] == "Q8", "answer"].iloc[0])
    repeat_pct = q8_val.split(" ")[0]

    r1 = st.columns(4)
    r1[0].markdown(kpi_html("Total Delivered Orders", f"{n_ord:,}", f"{n_weeks} week(s) selected"), unsafe_allow_html=True)
    r1[1].markdown(kpi_html("Gross GMV", fmt_inr(tot["gmv"]), f"Avg ₹{tot['gmv'] / n_weeks / 1e5:,.1f}L / week"), unsafe_allow_html=True)
    r1[2].markdown(kpi_html("Net GMV (After Refunds)", fmt_inr(tot["net_gmv"]), f"Refund rate: {tot['refund_rate_pct']:.2f}%"), unsafe_allow_html=True)
    r1[3].markdown(kpi_html("Average Order Value", f"₹{tot['aov']:,.2f}", f"Avg disc: ₹{tot['discount_po']:.2f}/order"), unsafe_allow_html=True)

    r2 = st.columns(4)
    cm_accent = GREEN_POS if tot["cm_po"] >= 0 else RED_NEG
    r2[0].markdown(kpi_html("Contribution Margin / Order", f"₹{tot['cm_po']:,.2f}", f"Total CM: {fmt_inr(tot['contribution_margin'])}", accent=cm_accent), unsafe_allow_html=True)
    r2[1].markdown(kpi_html("Night Order Share", f"{night_share:.2f}%", f"{n_night:,} night orders"), unsafe_allow_html=True)
    r2[2].markdown(kpi_html("Night Repeat Rate (W9–W16)", repeat_pct, "Verified baseline: 7,687 / 8,968 users"), unsafe_allow_html=True)
    r2[3].markdown(kpi_html("On-Time Delivery %", f"{tot['on_time_pct']:.2f}%", f"Avg {tot['avg_min']:.1f} min delivery"), unsafe_allow_html=True)


render_kpi_strip(df)

# ── Section Renderers ─────────────────────────────────────────────────────────
if section == "1. Executive Overview":
    st.markdown('<div class="section-header">CFO vs Growth Debate — Evidence Summary</div>', unsafe_allow_html=True)

    ue_p = data["ue_period"]
    n_row = ue_p.loc[ue_p["period_label"] == "Night"].iloc[0]
    d_row = ue_p.loc[ue_p["period_label"] == "Day"].iloc[0]
    worst_city = data["ue_city_night"].iloc[0]
    best_city = data["ue_city_night"].iloc[-1]
    exp_primary = data["exp_results"].loc[data["exp_results"]["metric"] == "Night Orders per Assigned User (Primary)"].iloc[0]
    exp_cm_u = data["exp_results"].loc[data["exp_results"]["metric"] == "Night Contribution Margin per Assigned User"].iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="callout-warn"><b>Strategic Verdict — MODIFY Night Delivery:</b><br/>'
            f'Night orders deliver <b>₹{n_row["cm_per_order"]:,.2f}/order</b> CM vs Day <b>₹{d_row["cm_per_order"]:,.2f}/order</b> '
            f'(total 8-week night CM: <b>{fmt_inr(n_row["contribution_margin"])}</b>), yet variable CM before store fixed cost is <b>+₹{n_row["cm_before_store_per_order"]:,.2f}/order</b>! '
            f'<b>{worst_city["city"]}</b> is worst at <b>₹{worst_city["cm_per_order"]:,.2f}/order</b> ({worst_city["orders_per_store_night"]:.1f} orders/store-night).</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="callout"><b>Free Delivery Experiment (ITT, N=42,000):</b><br/>'
            f'8-week lift was <b>{exp_primary["lift_pct"]:+.2f}%</b> (p = {exp_primary["p_value"]:.2e}), '
            f'but decayed from <b>+36.6% (W9)</b> to <b>−0.03% (W16, p = 0.994)</b> — '
            f'destroying <b>₹{exp_cm_u["abs_diff"]:+,.2f} CM/assigned user</b>. '
            f'<b>{best_city["city"]}</b> is nearest break-even at <b>₹{best_city["cm_per_order"]:,.2f}/order</b>.</div>',
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns(2)
    with col_a:
        wk = _agg_metrics(df, ["week_num", "period_label"])
        fig = px.bar(
            wk, x="week_num", y="orders", color="period_label",
            color_discrete_map=PERIOD_COLORS, barmode="stack",
            title="Weekly Delivered Orders (Night vs Day)",
            labels={"week_num": "Week Number", "orders": "Orders", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with col_b:
        cp = _agg_metrics(df, ["city", "period_label"])
        fig2 = px.bar(
            cp, x="city", y="cm_po", color="period_label",
            color_discrete_map=PERIOD_COLORS, barmode="group",
            title="Contribution Margin per Order by City",
            labels={"city": "City", "cm_po": "CM / Order (₹)", "period_label": "Period"},
            hover_data=["orders"],
        )
        fig2.add_hline(y=0, line_dash="dash", line_color=RED_NEG, line_width=1.5)
        st.plotly_chart(style_fig(fig2), width="stretch")

elif section == "2. Orders & GMV":
    st.markdown('<div class="section-header">Order Volume & GMV Trends</div>', unsafe_allow_html=True)
    wk_gmv = _agg_metrics(df, ["week_num", "week_start"]).sort_values("week_num")
    d_all = data["daily_agg"]
    d_mask = (
        d_all["city"].isin(sel_cities)
        & d_all["week_num"].between(sel_weeks[0], sel_weeks[1])
        & d_all["hour_band"].isin(sel_bands)
        & d_all["experiment_group"].isin(sel_groups)
    )
    if scope_mode.startswith("Since"):
        d_mask = d_mask & d_all["since_launch"]
    daily = d_all.loc[d_mask].groupby(["order_date", "period_label"], as_index=False)["orders"].sum().sort_values("order_date")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=wk_gmv["week_start"], y=wk_gmv["gmv"], mode="lines+markers", name="Gross GMV", line=dict(color=BLUE_PRIMARY, width=3)))
        fig.add_trace(go.Scatter(x=wk_gmv["week_start"], y=wk_gmv["net_gmv"], mode="lines+markers", name="Net GMV", line=dict(color=BLUE_LIGHT, width=2, dash="dash")))
        fig.update_layout(title="Weekly Gross vs Net GMV (₹)", xaxis_title="Week Start", yaxis_title="INR (₹)")
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        fig2 = px.line(
            daily, x="order_date", y="orders", color="period_label",
            color_discrete_map=PERIOD_COLORS, title="Daily Delivered Orders Trend",
            labels={"order_date": "Date (IST)", "orders": "Orders", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig2), width="stretch")

    st.dataframe(
        wk_gmv[["week_num", "week_start", "orders", "gmv", "net_gmv", "refund_amount", "aov", "refund_rate_pct"]].round(2),
        width="stretch", hide_index=True,
    )

elif section == "3. Night vs Day Comparison":
    st.markdown('<div class="section-header">Night (00:00–04:00 IST) vs Day Economics & SLA</div>', unsafe_allow_html=True)
    comp = _agg_metrics(df, ["period_label"]).sort_values("period_label", ascending=False)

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

    show_cols = [
        "period_label", "orders", "gmv", "net_gmv", "aov", "discount_po", "delivery_fee_po",
        "net_rev_po", "rider_cost_po", "pkg_cost_po", "store_cost_po", "cm_po", "cm_ref_adj_po",
        "on_time_pct", "avg_min", "refund_rate_pct",
    ]
    st.dataframe(comp[show_cols].round(2), width="stretch", hide_index=True)

elif section == "4. City-wise Performance":
    st.markdown('<div class="section-header">City-wise Scale, Density & Night Break-Even Analysis</div>', unsafe_allow_html=True)
    city_p = _agg_metrics(df, ["city", "period_label"])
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
        tot = _agg_metrics(sub).iloc[0]
        gm_goods = float(tot["gm_goods_po"])
        fee = float(tot["delivery_fee_po"])
        rider = -float(tot["rider_cost_po"])
        pkg = -float(tot["pkg_cost_po"])
        store = -float(tot["store_cost_po"])
        cm = float(tot["cm_po"])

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

        store_agg = _agg_metrics(sub, ["city", "store_id"]).sort_values("cm_po")
        fig_s = px.bar(
            store_agg, x="store_id", y="cm_po", color="city",
            title=f"{period_choice} Contribution Margin per Order by Store",
            labels={"store_id": "Store ID", "cm_po": "CM / Order (₹)"},
            hover_data=["orders", "contribution_margin"],
        )
        fig_s.add_hline(y=0, line_dash="dash", line_color=RED_NEG)
        st.plotly_chart(style_fig(fig_s), width="stretch")
        st.dataframe(
            store_agg[["city", "store_id", "orders", "aov", "net_rev_po", "rider_cost_po", "store_cost_po", "cm_po", "contribution_margin"]].round(2),
            width="stretch", hide_index=True,
        )

elif section == "6. Hourly Performance":
    st.markdown('<div class="section-header">Hourly Demand, Rider Cost & Margin Profile (IST)</div>', unsafe_allow_html=True)
    hr = _agg_metrics(df, ["order_hour", "period_label"]).sort_values("order_hour")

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
            hr, x="order_hour", y="cm_po", markers=True,
            title="Contribution Margin per Order by IST Hour",
            labels={"order_hour": "Hour (IST)", "cm_po": "CM / Order (₹)"},
        )
        fig2.update_traces(line=dict(color=BLUE_PRIMARY, width=3))
        fig2.add_hline(y=0, line_dash="dash", line_color=RED_NEG)
        st.plotly_chart(style_fig(fig2), width="stretch")

    ch = _agg_metrics(df, ["city", "order_hour"])
    piv = ch.pivot(index="city", columns="order_hour", values="cm_po")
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
    rc = _agg_metrics(df, ["city", "period_label"])

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            rc, x="city", y="refund_rate_pct", color="period_label", barmode="group",
            color_discrete_map=PERIOD_COLORS, title="Refund Rate (% of GMV) by City & Period",
            labels={"city": "City", "refund_rate_pct": "Refund Rate (% GMV)", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        rw = _agg_metrics(df, ["week_num", "period_label"]).sort_values("week_num")
        fig2 = px.line(
            rw, x="week_num", y="refund_rate_pct", color="period_label", markers=True,
            color_discrete_map=PERIOD_COLORS, title="Weekly Refund Rate Trend (% GMV)",
            labels={"week_num": "Week", "refund_rate_pct": "Refund Rate (%)", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig2), width="stretch")
    st.dataframe(
        rc[["city", "period_label", "orders", "refunded_orders", "gmv", "refund_amount", "refund_order_rate_pct", "refund_rate_pct"]].round(2),
        width="stretch", hide_index=True,
    )

elif section == "9. Delivery Performance":
    st.markdown('<div class="section-header">On-Time SLA & Delivery Time Analysis</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        dp = _agg_metrics(df, ["city", "period_label"])
        fig = px.bar(
            dp, x="city", y="on_time_pct", color="period_label", barmode="group",
            color_discrete_map=PERIOD_COLORS, title="On-Time Delivery % by City & Period",
            labels={"city": "City", "on_time_pct": "On-Time %", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig), width="stretch")
    with c2:
        hr_sla = _agg_metrics(df, ["order_hour", "period_label"]).sort_values("order_hour")
        fig2 = px.line(
            hr_sla, x="order_hour", y="on_time_pct", color="period_label", markers=True,
            color_discrete_map=PERIOD_COLORS, title="On-Time Delivery % by IST Hour",
            labels={"order_hour": "Hour (IST)", "on_time_pct": "On-Time %", "period_label": "Period"},
        )
        st.plotly_chart(style_fig(fig2), width="stretch")

    dh = data["deliv_hist"]
    dh_mask = dh["city"].isin(sel_cities)
    if scope_mode.startswith("Since"):
        dh_mask = dh_mask & dh["since_launch"]
    dh_sub = dh.loc[dh_mask].groupby(["period_label", "delivered_minutes"], as_index=False)["orders"].sum()
    dh_sub["pct"] = 100.0 * dh_sub["orders"] / dh_sub.groupby("period_label")["orders"].transform("sum")
    fig3 = px.bar(
        dh_sub, x="delivered_minutes", y="pct", color="period_label", barmode="overlay",
        opacity=0.65, color_discrete_map=PERIOD_COLORS,
        title="Delivery Minutes Distribution (Exact Aggregated Counts)",
        labels={"delivered_minutes": "Delivered Minutes", "pct": "% of Orders", "period_label": "Period"},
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
