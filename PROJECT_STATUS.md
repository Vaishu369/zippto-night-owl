# Zippto Night Owl — Project Status Tracker

**Last Updated:** 2026-12-27  
**Overall Status:** COMPLETE & VERIFIED (All Mandatory M1–M7 & Bonus Deliverables Passing)

## Mandatory Requirements (M1–M7)

| Code | Requirement | Status | Artifact / Evidence |
|------|-------------|--------|---------------------|
| M1 | Data quality audit, timezone normalization (UTC->IST), deduplication, refund linkage, test removal, FK checks | DONE | `src/cleaning.py`, `data/processed/*`, `reports/data_quality_report.csv` |
| M2 | Unit economics (22% GM, ₹7 pkg, hourly rider cost, 896 store-nights × ₹2,300 = ₹20,60,800 exact), city/hourly/store break-even | DONE | `src/unit_economics.py`, `reports/ue_*.csv` |
| M3 | All 12 business questions with DuckDB SQL + Pandas validation + consolidated table | DONE | `sql/business_questions.sql`, `src/analysis.py`, `reports/answer_table.csv` (12/12 VERIFIED) |
| M4 | Rigorous ITT A/B experiment (N=42,000), SRM, pre-launch balance, 95% CIs, weekly novelty decay, city heterogeneity | DONE | `src/experiment.py`, `reports/experiment_results.csv`, `reports/experiment_weekly.csv`, `reports/experiment_by_city.csv` |
| M5 | Interactive Streamlit + Plotly BI dashboard (blue/white theme, 12 sections, 8 KPI cards, 4 global filters) | DONE | `dashboard/app.py` (12/12 sections verified via `AppTest`, 0 exceptions) |
| M6 | One-page CFO Decision Memo PDF (decision, 3 findings, city economics, experiment, risks, next steps) | DONE | `reports/cfo_memo.pdf` (verified 1 page, visually inspected) |
| M7 | AI Judgment & Independent Verification documentation | DONE | Section 7 of `reports/final_report.pdf` & `README.md` |

## Bonus Deliverables

| Deliverable | Status | Artifact / Evidence |
|-------------|--------|---------------------|
| Customer behavior (night vs day-only, frequency, weekly cohorts) | DONE | `reports/customer_behavior_comparison.csv`, `reports/customer_night_cohorts.csv`, `reports/customer_night_frequency.csv` |
| 4-week night demand forecast (5 models, W15–W16 holdout backtest, 95% PI, limitations) | DONE | `src/forecasting.py`, `reports/forecast_4w.csv`, `reports/forecast_model_comparison.csv`, `reports/forecast_city_4w.csv` |
| 5 executed Jupyter notebooks | DONE | `notebooks/01_data_exploration.ipynb` – `05_demand_forecasting.ipynb` (all executed OK) |
| Comprehensive Final Report PDF | DONE | `reports/final_report.pdf` (verified 4 pages, visually inspected) |
| Automated pytest validation suite | DONE | `tests/test_pipeline.py` (14/14 PASSED) |
| GitHub-ready repo hygiene (`.gitignore`, `requirements.txt`, `README.md`) | DONE | Root config files (raw/processed customer data excluded from Git) |

## Verification Log

- **DuckDB SQL == Pandas**: 12/12 exact match across Q1–Q12.
- **Row reconciliation**: `340,249 raw - 3,702 dup order_ids - 900 test - 8,661 cancelled - 10,005 refunds = 316,981 delivered`.
- **Store fixed-cost reconciliation**: `16 stores × 56 nights × ₹2,300 = ₹2,060,800.00` (exact, `diff = ₹0.0000`).
- **pytest**: 14 passed in 6.58s.
- **Streamlit AppTest**: 12/12 sections rendered with 0 exceptions and 0 deprecation warnings.
- **PDF Visual QA**: `cfo_memo.pdf` (1 page) and `final_report.pdf` (4 pages) inspected visually after fixing table cell wrapping and orphan line spillover.
- **Notebooks**: All 5 notebooks executed end-to-end via `nbclient` with exit code 0.
