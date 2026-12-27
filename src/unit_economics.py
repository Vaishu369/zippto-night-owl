"""Unit economics and profitability analysis module for Zippto Night Owl (M2).

Uses the exact formulas from data/raw/cost_sheet.json and cost_rider_by_hour.csv:
    Net Revenue = 0.22 * (GMV - Discount) + Delivery Fee
    Contribution Margin = Net Revenue - Rider Cost - Packaging Cost - Allocated Night Store Cost

Also produces refund-adjusted sensitivity tables so stakeholders can compare
headline vs refund-adjusted unit economics cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _summarize_group(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Aggregate order-level unit economics metrics cleanly."""
    if group_cols:
        grouped = df.groupby(group_cols, as_index=False)
    else:
        tmp = df.assign(_all="All")
        grouped = tmp.groupby(["_all"], as_index=False)

    agg = grouped.agg(
        orders=("order_id", "count"),
        customers=("customer_id", "nunique"),
        gmv=("gmv", "sum"),
        discount=("discount", "sum"),
        refund_amount=("refund_amount", "sum"),
        net_gmv=("net_gmv", "sum"),
        delivery_fee=("delivery_fee", "sum"),
        gross_margin_goods=("gross_margin_goods", "sum"),
        net_revenue=("net_revenue", "sum"),
        rider_cost=("rider_cost", "sum"),
        packaging_cost=("packaging_cost", "sum"),
        allocated_night_store_cost=("allocated_night_store_cost", "sum"),
        contribution_margin=("contribution_margin", "sum"),
        contribution_margin_refund_adj=("contribution_margin_refund_adj", "sum"),
        on_time_orders=("is_on_time", "sum"),
        refunded_orders=("is_refunded", "sum"),
        avg_delivered_minutes=("delivered_minutes", "mean"),
    )
    if not group_cols:
        agg = agg.drop(columns=["_all"])

    agg["aov"] = agg["gmv"] / agg["orders"]
    agg["discount_per_order"] = agg["discount"] / agg["orders"]
    agg["delivery_fee_per_order"] = agg["delivery_fee"] / agg["orders"]
    agg["gross_margin_goods_per_order"] = agg["gross_margin_goods"] / agg["orders"]
    agg["net_revenue_per_order"] = agg["net_revenue"] / agg["orders"]
    agg["rider_cost_per_order"] = agg["rider_cost"] / agg["orders"]
    agg["packaging_cost_per_order"] = agg["packaging_cost"] / agg["orders"]
    agg["night_store_cost_per_order"] = agg["allocated_night_store_cost"] / agg["orders"]
    agg["cm_before_store_per_order"] = (
        agg["net_revenue"] - agg["rider_cost"] - agg["packaging_cost"]
    ) / agg["orders"]
    agg["cm_per_order"] = agg["contribution_margin"] / agg["orders"]
    agg["cm_refund_adj_per_order"] = agg["contribution_margin_refund_adj"] / agg["orders"]
    agg["cm_margin_pct_of_gmv"] = 100.0 * agg["contribution_margin"] / agg["gmv"]
    agg["refund_rate_pct"] = 100.0 * agg["refund_amount"] / agg["gmv"]
    agg["on_time_pct"] = 100.0 * agg["on_time_orders"] / agg["orders"]
    return agg


def compute_breakeven_orders_per_store_night(
    post_night_df: pd.DataFrame,
    night_store_cost_per_night: float,
) -> pd.DataFrame:
    """Compute variable CM per night order and break-even orders per store-night by city."""
    city_var = post_night_df.groupby("city", as_index=False).agg(
        night_orders=("order_id", "count"),
        net_revenue=("net_revenue", "sum"),
        rider_cost=("rider_cost", "sum"),
        packaging_cost=("packaging_cost", "sum"),
        allocated_store_cost=("allocated_night_store_cost", "sum"),
        contribution_margin=("contribution_margin", "sum"),
        store_nights=("order_date", lambda s: s.nunique()),
    )
    # Count exact store-nights per city (4 night-enabled stores * 56 nights = 224)
    ne_stores_per_city = post_night_df.groupby("city")["store_id"].nunique()
    city_var["store_nights_actual"] = city_var["city"].map(ne_stores_per_city) * city_var["store_nights"]
    city_var["orders_per_store_night"] = city_var["night_orders"] / city_var["store_nights_actual"]
    city_var["var_cm_per_order"] = (
        city_var["net_revenue"] - city_var["rider_cost"] - city_var["packaging_cost"]
    ) / city_var["night_orders"]
    city_var["fixed_cost_per_store_night"] = night_store_cost_per_night
    city_var["breakeven_orders_per_store_night"] = np.where(
        city_var["var_cm_per_order"] > 0,
        night_store_cost_per_night / city_var["var_cm_per_order"],
        np.inf,
    )
    city_var["gap_to_breakeven"] = (
        city_var["orders_per_store_night"] - city_var["breakeven_orders_per_store_night"]
    )
    city_var["pct_of_breakeven"] = (
        100.0 * city_var["orders_per_store_night"] / city_var["breakeven_orders_per_store_night"]
    )
    return city_var


def run_unit_economics(
    processed_dir: Path = PROCESSED_DIR,
    raw_dir: Path = RAW_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, pd.DataFrame]:
    """Run all unit economics breakdowns and export CSV tables to reports/."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    orders = pd.read_csv(processed_dir / "orders_clean.csv", parse_dates=["created_at_ist"])
    store_nights = pd.read_csv(processed_dir / "store_nights.csv")
    with open(raw_dir / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    post = orders.loc[orders["since_launch"]].copy()
    post_night = post.loc[post["is_night"]].copy()

    # 1. Night vs Day (since launch)
    by_period = _summarize_group(post, ["period_label"]).sort_values("period_label", ascending=False)

    # 2. City x Night/Day (since launch)
    by_city_period = _summarize_group(post, ["city", "period_label"]).sort_values(
        ["period_label", "cm_per_order"], ascending=[False, True]
    )

    # 3. Night-only by City with break-even metrics
    by_city_night = _summarize_group(post_night, ["city"]).sort_values("cm_per_order", ascending=True)
    # Reconcile exact store-night counts from store_nights grid (includes zero-order nights)
    sn_city = store_nights.groupby("city", as_index=False).agg(
        total_store_nights=("store_id", "count"),
        zero_order_store_nights=("night_orders_in_store_night", lambda s: int((s == 0).sum())),
        total_fixed_store_cost=("fixed_store_night_cost", "sum"),
    )
    by_city_night = by_city_night.merge(sn_city, on="city", how="left")
    by_city_night["orders_per_store_night"] = by_city_night["orders"] / by_city_night["total_store_nights"]
    by_city_night["breakeven_orders_per_store_night"] = np.where(
        by_city_night["cm_before_store_per_order"] > 0,
        night_store_cost / by_city_night["cm_before_store_per_order"],
        np.inf,
    )
    by_city_night["gap_to_breakeven"] = (
        by_city_night["orders_per_store_night"] - by_city_night["breakeven_orders_per_store_night"]
    )
    by_city_night["pct_of_breakeven"] = np.where(
        np.isfinite(by_city_night["breakeven_orders_per_store_night"]),
        100.0 * by_city_night["orders_per_store_night"] / by_city_night["breakeven_orders_per_store_night"],
        0.0,
    )

    # 4. Hourly profitability (since launch)
    by_hour = _summarize_group(post, ["order_hour", "period_label"]).sort_values("order_hour")

    # 5. Weekly Night vs Day (all 16 weeks)
    by_week_period = _summarize_group(orders, ["week_num", "week_start", "period_label"]).sort_values(
        ["week_num", "period_label"]
    )

    # 6. Store-level Night profitability (since launch)
    by_store_night = _summarize_group(post_night, ["city", "store_id"]).sort_values("cm_per_order")
    sn_store = store_nights.groupby("store_id", as_index=False).agg(
        total_store_nights=("order_date", "count"),
        zero_order_store_nights=("night_orders_in_store_night", lambda s: int((s == 0).sum())),
    )
    by_store_night = by_store_night.merge(sn_store, on="store_id", how="left")
    by_store_night["orders_per_store_night"] = by_store_night["orders"] / by_store_night["total_store_nights"]

    # 7. Night orders by Experiment Group & Promo Code
    by_night_exp = _summarize_group(post_night, ["experiment_group"]).sort_values("experiment_group")
    by_night_promo = _summarize_group(post_night, ["promo_code"]).sort_values("orders", ascending=False)

    # 8. City x Hour Night profitability
    by_city_hour_night = _summarize_group(post_night, ["city", "order_hour"]).sort_values(["city", "order_hour"])

    # Export tables
    tables = {
        "ue_by_period": by_period,
        "ue_by_city_period": by_city_period,
        "ue_by_city_night": by_city_night,
        "ue_by_hour": by_hour,
        "ue_by_week_period": by_week_period,
        "ue_by_store_night": by_store_night,
        "ue_night_by_experiment": by_night_exp,
        "ue_night_by_promo": by_night_promo,
        "ue_by_city_hour_night": by_city_hour_night,
    }
    for name, df in tables.items():
        df.to_csv(reports_dir / f"{name}.csv", index=False)

    return tables


if __name__ == "__main__":
    results = run_unit_economics()
    print("=== NIGHT VS DAY UNIT ECONOMICS (SINCE LAUNCH) ===")
    cols = [
        "period_label",
        "orders",
        "aov",
        "discount_per_order",
        "delivery_fee_per_order",
        "net_revenue_per_order",
        "rider_cost_per_order",
        "packaging_cost_per_order",
        "night_store_cost_per_order",
        "cm_before_store_per_order",
        "cm_per_order",
        "cm_refund_adj_per_order",
        "contribution_margin",
    ]
    print(results["ue_by_period"][cols].round(2).to_string(index=False))
    print("\n=== NIGHT UNIT ECONOMICS & BREAK-EVEN BY CITY ===")
    ccols = [
        "city",
        "orders",
        "orders_per_store_night",
        "breakeven_orders_per_store_night",
        "aov",
        "net_revenue_per_order",
        "rider_cost_per_order",
        "night_store_cost_per_order",
        "cm_before_store_per_order",
        "cm_per_order",
        "contribution_margin",
    ]
    print(results["ue_by_city_night"][ccols].round(2).to_string(index=False))
