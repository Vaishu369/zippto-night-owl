"""4-week Night Demand Forecast module (Bonus).

Compares four transparent, interpretable forecasting models on the 8 post-launch
weeks (W9-W16) of night orders, validates via a 2-week rolling holdout backtest
(train W9-W14, evaluate W15-W16), and produces a 4-week forecast (W17-W20) with
95% prediction intervals. Explicitly notes small-sample limitations (N=8 weeks).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def _fit_ols_with_pi(x_train: np.ndarray, y_train: np.ndarray, x_pred: np.ndarray, alpha: float = 0.05):
    """Ordinary least squares linear trend with exact t-based prediction intervals."""
    n = len(x_train)
    xm = x_train.mean()
    ym = y_train.mean()
    sxx = float(np.sum((x_train - xm) ** 2))
    slope = float(np.sum((x_train - xm) * (y_train - ym)) / sxx)
    intercept = float(ym - slope * xm)
    y_hat_train = intercept + slope * x_train
    s_err = float(np.sqrt(np.sum((y_train - y_hat_train) ** 2) / max(n - 2, 1)))
    t_crit = float(stats.t.ppf(1 - alpha / 2, df=max(n - 2, 1)))

    preds = intercept + slope * x_pred
    se_pred = s_err * np.sqrt(1.0 + 1.0 / n + ((x_pred - xm) ** 2) / sxx)
    return preds, preds - t_crit * se_pred, preds + t_crit * se_pred, slope, intercept, s_err


def _fit_exp_smoothing(y_train: np.ndarray, horizon: int, alpha_smooth: float = 0.45):
    """Simple Exponential Smoothing (SES) with fallback level variance PI."""
    level = float(y_train[0])
    residuals = []
    for val in y_train[1:]:
        residuals.append(val - level)
        level = alpha_smooth * val + (1 - alpha_smooth) * level
    preds = np.full(horizon, level)
    s_err = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float(np.std(y_train))
    h_idx = np.arange(1, horizon + 1)
    se = s_err * np.sqrt(1.0 + (alpha_smooth**2) * (h_idx - 1))
    z = 1.96
    return preds, preds - z * se, preds + z * se


def _fit_holt_damped(y_train: np.ndarray, horizon: int):
    """Holt's damped linear trend using statsmodels when available."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    model = ExponentialSmoothing(
        y_train.astype(float),
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True)
    fc = np.asarray(fit.forecast(horizon), dtype=float)
    resid_std = float(np.std(fit.resid, ddof=1)) if len(fit.resid) > 2 else float(np.std(y_train))
    h_idx = np.arange(1, horizon + 1)
    se = resid_std * np.sqrt(h_idx)
    t_crit = float(stats.t.ppf(0.975, df=max(len(y_train) - 2, 1)))
    return fc, fc - t_crit * se, fc + t_crit * se


def run_demand_forecast(
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, object]:
    """Backtest forecasting models and produce 4-week night demand forecast (W17-W20)."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    orders = pd.read_csv(processed_dir / "orders_clean.csv", parse_dates=["created_at_ist"])
    night_post = orders.loc[orders["since_launch"] & orders["is_night"]].copy()

    weekly = (
        night_post.groupby(["week_num", "week_start"], as_index=False)
        .agg(night_orders=("order_id", "count"), night_gmv=("gmv", "sum"))
        .sort_values("week_num")
        .reset_index(drop=True)
    )
    # Daily check to note weekday/weekend pattern
    daily = (
        night_post.groupby(["order_date", "is_weekend"], as_index=False)
        .agg(night_orders=("order_id", "count"))
        .sort_values("order_date")
    )

    x_all = weekly["week_num"].to_numpy(dtype=float)
    y_all = weekly["night_orders"].to_numpy(dtype=float)

    # Holdout backtest: Train W9-W14 (6 wks), Test W15-W16 (2 wks)
    x_tr, y_tr = x_all[:6], y_all[:6]
    x_te, y_te = x_all[6:], y_all[6:]

    bt_models = {}
    bt_models["Historical Mean"] = np.full(len(x_te), y_tr.mean())
    bt_models["Naive Last Week"] = np.full(len(x_te), y_tr[-1])
    bt_models["Simple Exp. Smoothing"] = _fit_exp_smoothing(y_tr, len(x_te))[0]
    bt_models["Linear Trend (OLS)"] = _fit_ols_with_pi(x_tr, y_tr, x_te)[0]
    try:
        bt_models["Holt Damped Trend"] = _fit_holt_damped(y_tr, len(x_te))[0]
    except Exception:
        pass

    eval_rows = []
    for name, pred in bt_models.items():
        eval_rows.append(
            {
                "model": name,
                "train_weeks": "W9-W14",
                "test_weeks": "W15-W16",
                "w15_pred": float(pred[0]),
                "w15_actual": float(y_te[0]),
                "w16_pred": float(pred[1]),
                "w16_actual": float(y_te[1]),
                "mae": float(mean_absolute_error(y_te, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
                "mape_pct": _mape(y_te, pred),
            }
        )
    eval_df = pd.DataFrame(eval_rows).sort_values("mape_pct").reset_index(drop=True)
    best_model = str(eval_df.iloc[0]["model"])

    # Forecast W17-W20 using ALL 8 post-launch weeks (W9-W16)
    horizon = 4
    future_weeks = np.arange(17, 17 + horizon, dtype=float)
    last_start = pd.Timestamp(weekly["week_start"].iloc[-1])
    future_starts = [(last_start + pd.Timedelta(days=7 * i)).strftime("%Y-%m-%d") for i in range(1, horizon + 1)]

    fc_ols, ols_lo, ols_hi, slope, intercept, s_err = _fit_ols_with_pi(x_all, y_all, future_weeks)
    fc_ses, ses_lo, ses_hi = _fit_exp_smoothing(y_all, horizon)
    fc_mean = np.full(horizon, y_all.mean())
    mean_se = float(y_all.std(ddof=1) * np.sqrt(1 + 1 / len(y_all)))
    t_crit = float(stats.t.ppf(0.975, df=len(y_all) - 1))
    mean_lo, mean_hi = fc_mean - t_crit * mean_se, fc_mean + t_crit * mean_se
    fc_naive = np.full(horizon, y_all[-1])
    diff_std = float(np.std(np.diff(y_all), ddof=1))
    naive_lo = fc_naive - 1.96 * diff_std * np.sqrt(np.arange(1, horizon + 1))
    naive_hi = fc_naive + 1.96 * diff_std * np.sqrt(np.arange(1, horizon + 1))

    fc_map = {
        "Linear Trend (OLS)": (fc_ols, ols_lo, ols_hi),
        "Simple Exp. Smoothing": (fc_ses, ses_lo, ses_hi),
        "Historical Mean": (fc_mean, mean_lo, mean_hi),
        "Naive Last Week": (fc_naive, naive_lo, naive_hi),
    }
    try:
        fc_map["Holt Damped Trend"] = _fit_holt_damped(y_all, horizon)
    except Exception:
        pass

    forecast_rows = []
    for model_name, (preds, lo, hi) in fc_map.items():
        for i in range(horizon):
            forecast_rows.append(
                {
                    "week_num": int(future_weeks[i]),
                    "week_start": future_starts[i],
                    "model": model_name,
                    "is_best_backtest": bool(model_name == best_model),
                    "forecast_night_orders": float(preds[i]),
                    "pi_95_low": float(max(0.0, lo[i])),
                    "pi_95_high": float(hi[i]),
                }
            )
    forecast_df = pd.DataFrame(forecast_rows)

    # Historical + city-level trend (W9-W16)
    city_weekly = (
        night_post.groupby(["city", "week_num"], as_index=False)
        .agg(night_orders=("order_id", "count"))
        .sort_values(["city", "week_num"])
    )
    city_fc_rows = []
    for city, grp in city_weekly.groupby("city"):
        xc = grp["week_num"].to_numpy(dtype=float)
        yc = grp["night_orders"].to_numpy(dtype=float)
        preds_c, lo_c, hi_c, sl_c, _, _ = _fit_ols_with_pi(xc, yc, future_weeks)
        for i in range(horizon):
            city_fc_rows.append(
                {
                    "city": city,
                    "week_num": int(future_weeks[i]),
                    "week_start": future_starts[i],
                    "forecast_night_orders": float(preds_c[i]),
                    "pi_95_low": float(max(0.0, lo_c[i])),
                    "pi_95_high": float(hi_c[i]),
                    "weekly_slope_orders": float(sl_c),
                }
            )
    city_fc_df = pd.DataFrame(city_fc_rows)

    # Save outputs
    weekly.to_csv(reports_dir / "forecast_historical_weekly.csv", index=False)
    eval_df.to_csv(reports_dir / "forecast_model_comparison.csv", index=False)
    forecast_df.to_csv(reports_dir / "forecast_4w.csv", index=False)
    city_fc_df.to_csv(reports_dir / "forecast_city_4w.csv", index=False)

    # Compute OLS trend p-value
    _, _, r_val, trend_p, _ = stats.linregress(x_all, y_all)
    summary = {
        "n_history_weeks": int(len(weekly)),
        "best_backtest_model": best_model,
        "best_backtest_mape_pct": float(eval_df.iloc[0]["mape_pct"]),
        "ols_weekly_slope_orders": float(slope),
        "ols_trend_p_value": float(trend_p),
        "ols_r_squared": float(r_val**2),
        "weekday_avg_night_orders": float(daily.loc[~daily["is_weekend"], "night_orders"].mean()),
        "weekend_avg_night_orders": float(daily.loc[daily["is_weekend"], "night_orders"].mean()),
        "limitations": [
            "Only 8 post-launch weeks (W9-W16) exist — too short to capture annual seasonality, holidays, or weather shocks.",
            "Launch-week novelty inflated W9 (highest week), pulling linear trend slopes downward early in the lifecycle.",
            "50% of customers received waived night delivery fees during W9-W16; stopping free delivery would shift demand downward relative to this baseline.",
            "Forecast intervals assume stationary residual variance and do not model supply/rider capacity constraints.",
        ],
    }
    with open(reports_dir / "forecast_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "historical": weekly,
        "comparison": eval_df,
        "forecast": forecast_df,
        "city_forecast": city_fc_df,
        "summary": summary,
    }


if __name__ == "__main__":
    res = run_demand_forecast()
    print("=== FORECAST MODEL BACKTEST COMPARISON (W15-W16) ===")
    print(res["comparison"].round(2).to_string(index=False))
    print(f"\nBest backtest model: {res['summary']['best_backtest_model']}")
    print("\n=== 4-WEEK FORECAST (BEST MODEL + OLS) ===")
    show = res["forecast"].loc[res["forecast"]["model"].isin([res["summary"]["best_backtest_model"], "Linear Trend (OLS)"])]
    print(show.round(1).to_string(index=False))
