"""Rigorous Intention-to-Treat (ITT) A/B Experiment Analysis (M4).

Compares `free_delivery` (treatment) vs `control` across all 42,000 assigned
customers (including zero-order users in the denominator).

Covers:
- Sample Ratio Mismatch (SRM) chi-square check
- Pre-experiment randomization balance (orders, GMV, city mix, signup recency)
- Primary & secondary post-launch metrics with 95% CIs, lift %, and exact tests
  (two-proportion z-test, Welch's t-test, Mann-Whitney U, bootstrap 95% CI)
- Weekly performance & novelty-effect trend regression
- City-level heterogeneity
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _two_prop_z_test(x1: float, n1: float, x0: float, n0: float) -> Dict[str, float]:
    """Two-proportion z-test with unpooled Wald 95% CI for diff (treat - control)."""
    p1 = x1 / n1
    p0 = x0 / n0
    diff = p1 - p0
    p_pool = (x1 + x0) / (n1 + n0)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n0))
    z = diff / se_pool if se_pool > 0 else 0.0
    p_val = float(2 * (1 - stats.norm.cdf(abs(z))))
    se_diff = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    ci_low = diff - 1.96 * se_diff
    ci_high = diff + 1.96 * se_diff
    return {
        "stat": float(z),
        "p_value": p_val,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se_diff": float(se_diff),
    }


def _welch_t_test(treat: np.ndarray, ctrl: np.ndarray) -> Dict[str, float]:
    """Welch two-sample t-test with 95% CI for (mean_treat - mean_ctrl)."""
    m1, m0 = float(np.mean(treat)), float(np.mean(ctrl))
    v1, v0 = float(np.var(treat, ddof=1)), float(np.var(ctrl, ddof=1))
    n1, n0 = len(treat), len(ctrl)
    diff = m1 - m0
    se = np.sqrt(v1 / n1 + v0 / n0)
    if se == 0:
        if diff == 0:
            return {"stat": 0.0, "p_value": 1.0, "ci_low": 0.0, "ci_high": 0.0, "se_diff": 0.0}
        return {"stat": float(np.sign(diff) * np.inf), "p_value": 0.0, "ci_low": diff, "ci_high": diff, "se_diff": 0.0}
    df_num = (v1 / n1 + v0 / n0) ** 2
    df_den = ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
    dof = df_num / df_den
    t_stat = diff / se
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), dof)))
    t_crit = float(stats.t.ppf(0.975, dof))
    return {
        "stat": float(t_stat),
        "p_value": p_val,
        "ci_low": float(diff - t_crit * se),
        "ci_high": float(diff + t_crit * se),
        "se_diff": float(se),
    }


def _relative_lift_ci(
    m1: float, m0: float, v1: float, v0: float, n1: int, n0: int
) -> tuple[float, float, float]:
    """Delta-method 95% CI for percentage lift: 100 * (m1 - m0) / m0.

    Returns NaN when control mean <= 0 to avoid misleading sign flips on
    negative-margin baselines (use abs_diff and its 95% CI instead).
    """
    if m0 <= 0:
        return (np.nan, np.nan, np.nan)
    lift = (m1 - m0) / m0
    # Var(m1/m0) ≈ (m1/m0)^2 * (var(m1)/m1^2 + var(m0)/m0^2)
    se_m1 = np.sqrt(v1 / n1)
    se_m0 = np.sqrt(v0 / n0)
    if m1 == 0:
        return (100.0 * lift, np.nan, np.nan)
    se_ratio = abs(m1 / m0) * np.sqrt((se_m1 / m1) ** 2 + (se_m0 / m0) ** 2)
    return (100.0 * lift, 100.0 * (lift - 1.96 * se_ratio), 100.0 * (lift + 1.96 * se_ratio))


def _format_metric_row(
    metric: str,
    unit: str,
    scope: str,
    test_name: str,
    treat_vals: np.ndarray,
    ctrl_vals: np.ndarray,
    is_proportion: bool = False,
) -> Dict[str, object]:
    m1 = float(np.mean(treat_vals))
    m0 = float(np.mean(ctrl_vals))
    n1, n0 = len(treat_vals), len(ctrl_vals)
    v1 = float(np.var(treat_vals, ddof=1))
    v0 = float(np.var(ctrl_vals, ddof=1))
    diff = m1 - m0

    if is_proportion:
        res = _two_prop_z_test(float(np.sum(treat_vals)), n1, float(np.sum(ctrl_vals)), n0)
    else:
        res = _welch_t_test(treat_vals, ctrl_vals)

    lift_pct, lift_ci_low, lift_ci_high = _relative_lift_ci(m1, m0, v1, v0, n1, n0)
    return {
        "metric": metric,
        "scope": scope,
        "unit": unit,
        "n_treat": n1,
        "n_control": n0,
        "treat_mean": m1,
        "control_mean": m0,
        "abs_diff": diff,
        "ci_95_low": res["ci_low"],
        "ci_95_high": res["ci_high"],
        "lift_pct": lift_pct,
        "lift_ci_95_low": lift_ci_low,
        "lift_ci_95_high": lift_ci_high,
        "test_name": test_name,
        "test_stat": res["stat"],
        "p_value": res["p_value"],
        "stat_sig_5pct": bool(res["p_value"] < 0.05),
    }


def run_experiment_analysis(
    processed_dir: Path = PROCESSED_DIR,
    raw_dir: Path = RAW_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, object]:
    """Run full ITT A/B experiment analysis and export CSV reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(processed_dir / "orders_clean.csv", parse_dates=["created_at_ist"])
    customers = pd.read_csv(raw_dir / "customers.csv", parse_dates=["signup_date"])
    exp = pd.read_csv(raw_dir / "experiment_assignment.csv")

    # Master user-level frame (all 42,000 assigned users — strict ITT!)
    users = exp.merge(customers, on="customer_id", how="left")
    ref_date = pd.Timestamp("2026-09-28")
    users["tenure_days_at_launch"] = (ref_date - users["signup_date"]).dt.days

    # Pre-launch aggregations (W1-W8)
    pre = orders.loc[~orders["since_launch"]]
    pre_user = pre.groupby("customer_id", as_index=False).agg(
        pre_orders=("order_id", "count"),
        pre_gmv=("gmv", "sum"),
        pre_discount=("discount", "sum"),
        pre_cm=("contribution_margin", "sum"),
    )
    users = users.merge(pre_user, on="customer_id", how="left").fillna(
        {"pre_orders": 0, "pre_gmv": 0.0, "pre_discount": 0.0, "pre_cm": 0.0}
    )

    # Post-launch aggregations (W9-W16)
    post = orders.loc[orders["since_launch"]]
    post_all_user = post.groupby("customer_id", as_index=False).agg(
        post_total_orders=("order_id", "count"),
        post_total_gmv=("gmv", "sum"),
        post_total_net_gmv=("net_gmv", "sum"),
        post_total_refund=("refund_amount", "sum"),
        post_total_cm=("contribution_margin", "sum"),
        post_total_cm_ref_adj=("contribution_margin_refund_adj", "sum"),
    )
    post_night = post.loc[post["is_night"]]
    post_night_user = post_night.groupby("customer_id", as_index=False).agg(
        post_night_orders=("order_id", "count"),
        post_night_gmv=("gmv", "sum"),
        post_night_net_gmv=("net_gmv", "sum"),
        post_night_refund=("refund_amount", "sum"),
        post_night_delivery_fee=("delivery_fee", "sum"),
        post_night_cm=("contribution_margin", "sum"),
        post_night_cm_ref_adj=("contribution_margin_refund_adj", "sum"),
        post_night_cm_before_store=("gross_margin_before_store", "sum"),
    )
    post_day = post.loc[~post["is_night"]]
    post_day_user = post_day.groupby("customer_id", as_index=False).agg(
        post_day_orders=("order_id", "count"),
        post_day_gmv=("gmv", "sum"),
        post_day_cm=("contribution_margin", "sum"),
    )

    users = (
        users.merge(post_all_user, on="customer_id", how="left")
        .merge(post_night_user, on="customer_id", how="left")
        .merge(post_day_user, on="customer_id", how="left")
    )
    fill_zero_cols = [c for c in users.columns if c.startswith("post_")]
    users[fill_zero_cols] = users[fill_zero_cols].fillna(0.0)
    users["is_night_converter"] = (users["post_night_orders"] >= 1).astype(float)
    users["is_night_repeat"] = (users["post_night_orders"] >= 2).astype(float)
    users["is_any_converter"] = (users["post_total_orders"] >= 1).astype(float)
    users["post_night_orders_per_wk"] = users["post_night_orders"] / 8.0
    users["post_total_orders_per_wk"] = users["post_total_orders"] / 8.0

    # 1. Sample Ratio Mismatch (SRM) check (expected 50/50)
    n_treat = int((users["experiment_group"] == "free_delivery").sum())
    n_ctrl = int((users["experiment_group"] == "control").sum())
    srm_stat, srm_p = stats.chisquare([n_treat, n_ctrl], [len(users) / 2, len(users) / 2])

    # City balance chi-square test
    city_ct = pd.crosstab(users["experiment_group"], users["city"])
    city_chi2, city_p, city_dof, _ = stats.chi2_contingency(city_ct)

    treat_u = users.loc[users["experiment_group"] == "free_delivery"]
    ctrl_u = users.loc[users["experiment_group"] == "control"]

    # 2. Pre-experiment balance checks
    balance_rows = [
        _format_metric_row(
            "Pre-launch Orders per User (W1-W8)",
            "orders/user",
            "Pre-Experiment Balance",
            "Welch t-test",
            treat_u["pre_orders"].to_numpy(),
            ctrl_u["pre_orders"].to_numpy(),
        ),
        _format_metric_row(
            "Pre-launch GMV per User (W1-W8)",
            "INR/user",
            "Pre-Experiment Balance",
            "Welch t-test",
            treat_u["pre_gmv"].to_numpy(),
            ctrl_u["pre_gmv"].to_numpy(),
        ),
        _format_metric_row(
            "Pre-launch Contribution Margin per User (W1-W8)",
            "INR/user",
            "Pre-Experiment Balance",
            "Welch t-test",
            treat_u["pre_cm"].to_numpy(),
            ctrl_u["pre_cm"].to_numpy(),
        ),
        _format_metric_row(
            "Customer Tenure at Launch",
            "days",
            "Pre-Experiment Balance",
            "Welch t-test",
            treat_u["tenure_days_at_launch"].to_numpy(),
            ctrl_u["tenure_days_at_launch"].to_numpy(),
        ),
    ]

    # 3. Core post-launch ITT metrics + conditional order-level metrics
    treat_night_orders_df = post_night.loc[post_night["experiment_group"] == "free_delivery"]
    ctrl_night_orders_df = post_night.loc[post_night["experiment_group"] == "control"]

    # Non-parametric check for primary outcome (skewed zero-inflated count)
    mw_stat, mw_p = stats.mannwhitneyu(
        treat_u["post_night_orders"].to_numpy(),
        ctrl_u["post_night_orders"].to_numpy(),
        alternative="two-sided",
    )

    # Also compute order-level night fee check (verify compliance!)
    avg_fee_treat = float(treat_night_orders_df["delivery_fee"].mean())
    avg_fee_ctrl = float(ctrl_night_orders_df["delivery_fee"].mean())
    pct_zero_fee_treat = float((treat_night_orders_df["delivery_fee"] == 0).mean() * 100)
    pct_zero_fee_ctrl = float((ctrl_night_orders_df["delivery_fee"] == 0).mean() * 100)

    exp_rows = [
        _format_metric_row(
            "Night Orders per Assigned User (Primary)",
            "orders/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_night_orders"].to_numpy(),
            ctrl_u["post_night_orders"].to_numpy(),
        ),
        _format_metric_row(
            "Night Conversion Rate (>=1 Night Order)",
            "proportion",
            "ITT (All 42,000 Assigned)",
            "Two-proportion z-test",
            treat_u["is_night_converter"].to_numpy(),
            ctrl_u["is_night_converter"].to_numpy(),
            is_proportion=True,
        ),
        _format_metric_row(
            "Night Repeat Rate (>=2 Night Orders, All Assigned)",
            "proportion",
            "ITT (All 42,000 Assigned)",
            "Two-proportion z-test",
            treat_u["is_night_repeat"].to_numpy(),
            ctrl_u["is_night_repeat"].to_numpy(),
            is_proportion=True,
        ),
        _format_metric_row(
            "Night Repeat Rate (Conditional on >=1 Night Order)",
            "proportion",
            "Night Converters Only",
            "Two-proportion z-test",
            treat_u.loc[treat_u["post_night_orders"] >= 1, "is_night_repeat"].to_numpy(),
            ctrl_u.loc[ctrl_u["post_night_orders"] >= 1, "is_night_repeat"].to_numpy(),
            is_proportion=True,
        ),
        _format_metric_row(
            "Night Ordering Frequency (Orders/User/Week)",
            "orders/user/week",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_night_orders_per_wk"].to_numpy(),
            ctrl_u["post_night_orders_per_wk"].to_numpy(),
        ),
        _format_metric_row(
            "Day Orders per Assigned User (Cannibalization Check)",
            "orders/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_day_orders"].to_numpy(),
            ctrl_u["post_day_orders"].to_numpy(),
        ),
        _format_metric_row(
            "Total Orders per Assigned User (Night + Day)",
            "orders/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_total_orders"].to_numpy(),
            ctrl_u["post_total_orders"].to_numpy(),
        ),
        _format_metric_row(
            "Night GMV per Assigned User",
            "INR/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_night_gmv"].to_numpy(),
            ctrl_u["post_night_gmv"].to_numpy(),
        ),
        _format_metric_row(
            "Total GMV per Assigned User (Night + Day)",
            "INR/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_total_gmv"].to_numpy(),
            ctrl_u["post_total_gmv"].to_numpy(),
        ),
        _format_metric_row(
            "Night AOV (Order-Level GMV)",
            "INR/order",
            "Night Orders Only",
            "Welch t-test",
            treat_night_orders_df["gmv"].to_numpy(),
            ctrl_night_orders_df["gmv"].to_numpy(),
        ),
        _format_metric_row(
            "Night Contribution Margin per Assigned User",
            "INR/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_night_cm"].to_numpy(),
            ctrl_u["post_night_cm"].to_numpy(),
        ),
        _format_metric_row(
            "Night Contribution Margin (Refund-Adj) per Assigned User",
            "INR/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_night_cm_ref_adj"].to_numpy(),
            ctrl_u["post_night_cm_ref_adj"].to_numpy(),
        ),
        _format_metric_row(
            "Total Contribution Margin per Assigned User (Night + Day)",
            "INR/user",
            "ITT (All 42,000 Assigned)",
            "Welch t-test",
            treat_u["post_total_cm"].to_numpy(),
            ctrl_u["post_total_cm"].to_numpy(),
        ),
        _format_metric_row(
            "Night Contribution Margin per Night Order",
            "INR/order",
            "Night Orders Only",
            "Welch t-test",
            treat_night_orders_df["contribution_margin"].to_numpy(),
            ctrl_night_orders_df["contribution_margin"].to_numpy(),
        ),
        _format_metric_row(
            "Night Variable CM (Before Store Cost) per Night Order",
            "INR/order",
            "Night Orders Only",
            "Welch t-test",
            treat_night_orders_df["gross_margin_before_store"].to_numpy(),
            ctrl_night_orders_df["gross_margin_before_store"].to_numpy(),
        ),
        _format_metric_row(
            "Night Delivery Fee per Night Order (Compliance Check)",
            "INR/order",
            "Night Orders Only",
            "Welch t-test",
            treat_night_orders_df["delivery_fee"].to_numpy(),
            ctrl_night_orders_df["delivery_fee"].to_numpy(),
        ),
    ]

    # Bootstrap 95% CI on primary metric (night orders per assigned user lift) for robustness
    rng = np.random.default_rng(42)
    t_arr = treat_u["post_night_orders"].to_numpy()
    c_arr = ctrl_u["post_night_orders"].to_numpy()
    boot_lifts = []
    for _ in range(2000):
        mt = rng.choice(t_arr, size=len(t_arr), replace=True).mean()
        mc = rng.choice(c_arr, size=len(c_arr), replace=True).mean()
        boot_lifts.append(100.0 * (mt - mc) / mc)
    boot_ci = (float(np.percentile(boot_lifts, 2.5)), float(np.percentile(boot_lifts, 97.5)))

    exp_results_df = pd.DataFrame(exp_rows + balance_rows)

    # 4. Weekly experiment performance & novelty-effect check (W9-W16)
    weekly_rows = []
    for wk in sorted(post["week_num"].unique()):
        wk_df = post_night.loc[post_night["week_num"] == wk]
        wk_u = wk_df.groupby("customer_id", as_index=False).agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            cm=("contribution_margin", "sum"),
        )
        u_wk = users[["customer_id", "experiment_group"]].merge(wk_u, on="customer_id", how="left").fillna(0.0)
        tu = u_wk.loc[u_wk["experiment_group"] == "free_delivery"]
        cu = u_wk.loc[u_wk["experiment_group"] == "control"]
        t_ord_mean = float(tu["orders"].mean())
        c_ord_mean = float(cu["orders"].mean())
        t_res = _welch_t_test(tu["orders"].to_numpy(), cu["orders"].to_numpy())
        lift, l_lo, l_hi = _relative_lift_ci(
            t_ord_mean, c_ord_mean, float(tu["orders"].var(ddof=1)), float(cu["orders"].var(ddof=1)), len(tu), len(cu)
        )
        wk_start = str(post.loc[post["week_num"] == wk, "week_start"].iloc[0])
        weekly_rows.append(
            {
                "week_num": int(wk),
                "week_start": wk_start,
                "exp_week": int(wk - 8),
                "treat_orders": int(tu["orders"].sum()),
                "control_orders": int(cu["orders"].sum()),
                "treat_orders_per_user": t_ord_mean,
                "control_orders_per_user": c_ord_mean,
                "abs_diff": t_ord_mean - c_ord_mean,
                "lift_pct": lift,
                "lift_ci_95_low": l_lo,
                "lift_ci_95_high": l_hi,
                "p_value": t_res["p_value"],
                "treat_cm_per_user": float(tu["cm"].mean()),
                "control_cm_per_user": float(cu["cm"].mean()),
                "cm_diff_per_user": float(tu["cm"].mean() - cu["cm"].mean()),
            }
        )
    weekly_df = pd.DataFrame(weekly_rows)
    # Test linear trend in weekly % lift (novelty decay test)
    slope, intercept, r_val, trend_p, std_err = stats.linregress(weekly_df["exp_week"], weekly_df["lift_pct"])

    # 5. City-level experiment heterogeneity
    city_exp_rows = []
    for city in sorted(users["city"].unique()):
        uc = users.loc[users["city"] == city]
        tu = uc.loc[uc["experiment_group"] == "free_delivery"]
        cu = uc.loc[uc["experiment_group"] == "control"]
        t_res = _welch_t_test(tu["post_night_orders"].to_numpy(), cu["post_night_orders"].to_numpy())
        lift, l_lo, l_hi = _relative_lift_ci(
            float(tu["post_night_orders"].mean()),
            float(cu["post_night_orders"].mean()),
            float(tu["post_night_orders"].var(ddof=1)),
            float(cu["post_night_orders"].var(ddof=1)),
            len(tu),
            len(cu),
        )
        city_exp_rows.append(
            {
                "city": city,
                "n_treat": len(tu),
                "n_control": len(cu),
                "treat_night_orders_per_user": float(tu["post_night_orders"].mean()),
                "control_night_orders_per_user": float(cu["post_night_orders"].mean()),
                "lift_pct": lift,
                "lift_ci_95_low": l_lo,
                "lift_ci_95_high": l_hi,
                "p_value": t_res["p_value"],
                "treat_cm_per_user": float(tu["post_night_cm"].mean()),
                "control_cm_per_user": float(cu["post_night_cm"].mean()),
                "cm_diff_per_user": float(tu["post_night_cm"].mean() - cu["post_night_cm"].mean()),
            }
        )
    city_exp_df = pd.DataFrame(city_exp_rows)

    # Save reports
    exp_results_df.to_csv(reports_dir / "experiment_results.csv", index=False)
    weekly_df.to_csv(reports_dir / "experiment_weekly.csv", index=False)
    city_exp_df.to_csv(reports_dir / "experiment_by_city.csv", index=False)
    users.to_csv(processed_dir / "user_experiment_summary.csv", index=False)

    diagnostics = {
        "n_total": len(users),
        "n_treat": n_treat,
        "n_control": n_ctrl,
        "srm_chi2": float(srm_stat),
        "srm_p_value": float(srm_p),
        "city_balance_chi2": float(city_chi2),
        "city_balance_p_value": float(city_p),
        "city_balance_dof": int(city_dof),
        "mann_whitney_u": float(mw_stat),
        "mann_whitney_p_value": float(mw_p),
        "bootstrap_lift_95_ci_low": boot_ci[0],
        "bootstrap_lift_95_ci_high": boot_ci[1],
        "avg_night_delivery_fee_treat": avg_fee_treat,
        "avg_night_delivery_fee_control": avg_fee_ctrl,
        "pct_zero_fee_treat": pct_zero_fee_treat,
        "pct_zero_fee_control": pct_zero_fee_ctrl,
        "novelty_lift_slope_pp_per_week": float(slope),
        "novelty_lift_trend_p_value": float(trend_p),
        "novelty_lift_r_squared": float(r_val**2),
    }

    import json

    with open(reports_dir / "experiment_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    return {
        "results": exp_results_df,
        "weekly": weekly_df,
        "by_city": city_exp_df,
        "users": users,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    out = run_experiment_analysis()
    print("=== EXPERIMENT DIAGNOSTICS ===")
    for k, v in out["diagnostics"].items():
        print(f"  {k}: {v}")
    print("\n=== PRIMARY RESULTS ===")
    cols = ["metric", "treat_mean", "control_mean", "abs_diff", "lift_pct", "p_value", "stat_sig_5pct"]
    print(out["results"][cols].head(16).round(4).to_string(index=False))
    print("\n=== WEEKLY LIFT TREND ===")
    print(out["weekly"][["week_num", "treat_orders_per_user", "control_orders_per_user", "lift_pct", "p_value", "cm_diff_per_user"]].round(4).to_string(index=False))
