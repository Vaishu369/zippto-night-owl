"""Automated validation tests for Zippto Night Owl analytics pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


@pytest.fixture(scope="module")
def orders_clean() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "orders_clean.csv", parse_dates=["created_at_ist"])


@pytest.fixture(scope="module")
def raw_orders() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "orders.csv")


@pytest.fixture(scope="module")
def store_nights() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "store_nights.csv")


@pytest.fixture(scope="module")
def audit_metrics() -> dict:
    with open(PROCESSED_DIR / "audit_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


def test_no_duplicate_order_ids(orders_clean: pd.DataFrame) -> None:
    assert orders_clean["order_id"].is_unique, "Cleaned orders contain duplicate order_ids!"


def test_only_delivered_non_test_orders(orders_clean: pd.DataFrame) -> None:
    assert (orders_clean["status"] == "DELIVERED").all()
    assert (~orders_clean["is_test"].astype(bool)).all()
    assert (~orders_clean["order_id"].str.startswith("T")).all()
    assert (~orders_clean["order_id"].str.endswith("-R")).all()


def test_canonical_cities(orders_clean: pd.DataFrame) -> None:
    expected = {"Bengaluru", "Mumbai", "Gurugram", "Hyderabad"}
    assert set(orders_clean["city"].unique()) == expected


def test_timezone_normalization_no_prelaunch_night_orders(orders_clean: pd.DataFrame) -> None:
    pre = orders_clean.loc[~orders_clean["since_launch"]]
    assert (pre["order_hour"] >= 6).all(), "Pre-launch orders must not fall in 00:00-05:59 IST!"
    assert not pre["is_night"].any()


def test_night_orders_only_from_night_enabled_stores(orders_clean: pd.DataFrame) -> None:
    night = orders_clean.loc[orders_clean["is_night"]]
    assert night["night_enabled"].all(), "Night orders must originate from night-enabled stores only!"
    assert night["since_launch"].all()
    assert set(night["order_hour"].unique()).issubset({0, 1, 2, 3})


def test_referential_integrity(orders_clean: pd.DataFrame) -> None:
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    riders = pd.read_csv(RAW_DIR / "riders.csv")
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv")

    assert orders_clean["customer_id"].isin(customers["customer_id"]).all()
    assert orders_clean["store_id"].isin(stores["store_id"]).all()
    assert orders_clean["rider_id"].isin(riders["rider_id"]).all()
    assert orders_clean["customer_id"].isin(exp["customer_id"]).all()


def test_financial_validity(orders_clean: pd.DataFrame) -> None:
    assert (orders_clean["gmv"] > 0).all()
    assert (orders_clean["discount"] >= 0).all()
    assert (orders_clean["discount"] <= orders_clean["gmv"]).all()
    assert (orders_clean["refund_amount"] >= 0).all()
    assert (orders_clean["refund_amount"] <= orders_clean["gmv"] + 0.01).all()
    assert (orders_clean["delivery_fee"] >= 0).all()
    assert (orders_clean["delivered_minutes"] > 0).all()
    assert (orders_clean["promised_minutes"] > 0).all()


def test_refund_reconciliation(orders_clean: pd.DataFrame) -> None:
    refunds = pd.read_csv(PROCESSED_DIR / "refunds_clean.csv")
    assert len(refunds) == int((orders_clean["refund_row_count"] > 0).sum())
    assert abs(refunds["refund_amount"].sum() - orders_clean["refund_amount"].sum()) < 0.01
    assert abs((orders_clean["gmv"] - orders_clean["refund_amount"] - orders_clean["net_gmv"]).abs().max()) < 1e-6


def test_store_night_fixed_cost_exact_reconciliation(
    orders_clean: pd.DataFrame, store_nights: pd.DataFrame
) -> None:
    with open(RAW_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cs = json.load(f)
    expected_total = 16 * 56 * float(cs["night_store_cost_per_store_per_night_inr"])
    assert len(store_nights) == 896
    assert abs(orders_clean["allocated_night_store_cost"].sum() - expected_total) < 0.01
    # Day orders and pre-launch orders must have zero night store cost
    assert (orders_clean.loc[~(orders_clean["since_launch"] & orders_clean["is_night"]), "allocated_night_store_cost"] == 0).all()


def test_contribution_margin_formula(orders_clean: pd.DataFrame) -> None:
    expected_nr = 0.22 * (orders_clean["gmv"] - orders_clean["discount"]) + orders_clean["delivery_fee"]
    expected_cm = (
        expected_nr
        - orders_clean["rider_cost"]
        - 7.0
        - orders_clean["allocated_night_store_cost"]
    )
    assert (orders_clean["net_revenue"] - expected_nr).abs().max() < 1e-6
    assert (orders_clean["contribution_margin"] - expected_cm).abs().max() < 1e-6


def test_answer_table_all_12_verified() -> None:
    ans = pd.read_csv(REPORTS_DIR / "answer_table.csv")
    assert len(ans) == 12
    assert list(ans["question_id"]) == [f"Q{i}" for i in range(1, 13)]
    assert (ans["status"] == "VERIFIED").all()
    assert not ans["answer"].isna().any()


def test_experiment_itt_uses_all_42000_users() -> None:
    exp_res = pd.read_csv(REPORTS_DIR / "experiment_results.csv")
    itt = exp_res.loc[exp_res["scope"] == "ITT (All 42,000 Assigned)"]
    assert len(itt) >= 5
    assert ((itt["n_treat"] + itt["n_control"]) == 42000).all()


def test_duplicate_and_utc_counts_match_raw(raw_orders: pd.DataFrame, audit_metrics: dict) -> None:
    assert len(raw_orders) == audit_metrics["rows_raw_total"]
    assert (len(raw_orders) - raw_orders["order_id"].nunique()) == audit_metrics["duplicate_order_id_rows_removed"]
    utc_cnt = int(((raw_orders["source_system"] == "legacy_pos") | raw_orders["created_at"].str.endswith("Z")).sum())
    assert utc_cnt == audit_metrics["raw_utc_rows"]


def test_required_outputs_exist() -> None:
    expected_files = [
        REPORTS_DIR / "data_quality_report.csv",
        REPORTS_DIR / "answer_table.csv",
        REPORTS_DIR / "experiment_results.csv",
        REPORTS_DIR / "experiment_weekly.csv",
        REPORTS_DIR / "ue_by_period.csv",
        REPORTS_DIR / "ue_by_city_night.csv",
        REPORTS_DIR / "forecast_4w.csv",
        REPORTS_DIR / "forecast_model_comparison.csv",
    ]
    for path in expected_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty: {path}"
