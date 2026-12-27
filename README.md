# Zippto Night Owl — End-to-End Business Analytics & Experiment Analysis

**India AI Open — Round 2: Data Analyst (Build)**

A reproducible, competition-ready business intelligence solution analyzing **340,249 raw order records** across 16 weeks (3 Aug – 22 Nov 2026) to evaluate Zippto's midnight-to-4 AM IST delivery launch and its 50/50 randomized free-delivery experiment across Bengaluru, Mumbai, Gurugram, and Hyderabad.

> **Executive Verdict: MODIFY Night Delivery (Do NOT Stop, Do NOT Keep Free Delivery)**
> - **End the ₹25 night free-delivery waiver immediately** — the headline **+14.85%** 8-week order lift decays sharply from **+36.6% (W9)** to **−0.03% (W16, p = 0.994)** while destroying **−₹19.17 CM/assigned user** (p < 1e-6).
> - **Keep 4 night stores in Bengaluru & Mumbai** (with ₹25 fee) — they are already near break-even density (`45.0` and `40.1` vs `46.6–47.9` orders/store-night).
> - **Consolidate Hyderabad & Gurugram from 4 → 2 night-enabled stores per city** — cutting fixed night store cost by **₹5.15 L / 8 weeks**, while keeping night coverage active.

---

## Key Results — All 12 Business Questions (DuckDB SQL == Pandas Verified)

| ID | Question | Verified Answer |
|----|----------|-----------------|
| **Q1** | Delivered orders after cleaning (16 weeks) | **316,981** |
| **Q2** | Net GMV by city since launch (ranked) | **#1 Bengaluru:** ₹32,123,771.74 · **#2 Mumbai:** ₹29,164,027.49 · **#3 Gurugram:** ₹17,017,372.66 · **#4 Hyderabad:** ₹16,815,852.52 |
| **Q3** | Night order share since launch | **16.89%** (29,343 / 173,726) |
| **Q4** | Average order value (GMV) since launch | **Night:** ₹475.08 · **Day:** ₹575.30 |
| **Q5** | On-time delivery % since launch | **Night:** 80.31% · **Day:** 66.58% |
| **Q6** | Contribution margin per order since launch | **Night:** −₹21.52 · **Day:** ₹97.17 |
| **Q7** | Most negative CM per night order (city) | **Hyderabad** (−₹52.14 / night order) |
| **Q8** | Night repeat rate (≥2 night orders among night buyers) | **85.72%** (7,687 / 8,968) |
| **Q9** | Refund rate (% of GMV) since launch | **Night:** 2.72% · **Day:** 1.81% |
| **Q10** | Duplicate order rows removed | **3,702** (exact full-row: 1,133; cross-variant: 2,569) |
| **Q11** | Raw rows stamped in UTC | **102,224** (30.04% of 340,249 raw rows) |
| **Q12** | Experiment night orders/assigned user (ITT) & lift | **Free Delivery:** 0.7467 · **Control:** 0.6501 · **Lift:** +14.85% |

Full SQL queries, methodology, and validation columns are in [`reports/answer_table.csv`](reports/answer_table.csv) and [`sql/business_questions.sql`](sql/business_questions.sql).

---

## Visual Highlights

### Unit Economics & City Margin
![Unit Economics Overview](reports/figures/unit_economics_overview.png)

### Store Density vs Break-Even
![City Break-Even](reports/figures/city_breakeven.png)

### Free-Delivery Experiment: Novelty Decay & CM Impact
![Experiment Novelty and CM](reports/figures/experiment_novelty_cm.png)

### 4-Week Night Demand Forecast (Backtest Winner: Holt Damped Trend, 1.53% MAPE)
![Night Demand Forecast](reports/figures/night_demand_forecast.png)

---

## Methodology & Data Cleaning Highlights (M1–M4)

1. **Timezone Normalization (UTC → IST):** `legacy_pos` rows (`102,224`, 100% ending in `Z`) converted to `Asia/Kolkata` (+05:30). Post-conversion verification confirms zero pre-launch orders in 00:00–05:59 IST and aligned hourly shares between `app` and `legacy_pos`.
2. **Cross-Variant Deduplication:** Exact `drop_duplicates()` finds only `1,133` rows; deduplicating on `order_id` after city/IST normalization removes all `3,702` duplicates (0 attribute conflicts across duplicates).
3. **Refund Linkage (`-R` Suffix Trap):** All `10,005` unique refund rows carry a `-R` suffix and timestamps exactly **+6 hours** after the parent order. Linking to parent `order_id` and classifying by the **parent order timestamp** prevented **4,303** night/day misclassifications and **33** pre/post-launch leaks.
4. **Unit Economics Reconciliation:** Explicit cross-join grid of all **16 night-enabled stores × 56 nights = 896 store-nights × ₹2,300 = ₹20,60,800.00** allocated exactly (`diff = ₹0.0000`).
5. **Intention-to-Treat A/B Analysis (N = 42,000):** Includes zero-order users. Passed SRM (`χ² = 0.915, p = 0.339`), city balance (`p = 0.492`), pre-launch W1–W8 balance, and 100% fee compliance (`₹0.00` vs `₹25.00`).

---

## AI Judgment & Independent Verification (M7)

- **Where AI helped:** Modular pipeline design, DuckDB SQL CTEs/window functions, Streamlit + Plotly UI, pytest suite, and ReportLab PDF generation.
- **How results were verified:** Every Q1–Q12 metric was independently calculated in DuckDB SQL (directly over raw CSVs) and Pandas with strict assertion parity; exact row/fixed-cost reconciliation checks pass in 14 automated `pytest` tests.
- **Specific AI errors caught & corrected:**
  1. *Zero-variance Welch t-test bug* (`src/experiment.py`): Initial `se == 0` guard returned `p = 1.0` on the fee compliance check (`₹0` vs `₹25`, zero variance). Fixed to return `±inf, p = 0.0` when `diff != 0`.
  2. *Negative-base % lift sign flip* (`src/experiment.py`): Relative lift on Night CM/user (`-₹24.58` vs `-₹5.41`) displayed `+354.6%` despite a `-₹19.17/user` drop. Fixed to return `NaN` when `control_mean <= 0`.
  3. *DuckDB CSV auto-typing* (`src/analysis.py`): `read_csv_auto` inferred `created_at` as `TIMESTAMPTZ`, breaking `ENDS_WITH(created_at, 'Z')`. Fixed via explicit `types={'created_at': 'VARCHAR'}`.

---

## Project Structure

```text
zippto-night-owl/
├── data/
│   ├── raw/                  # Immutable raw files (gitignored; DATASET_README.md preserved)
│   └── processed/            # Cleaned datasets, store_nights grid, parquet cache (gitignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_business_analysis.ipynb
│   ├── 04_experiment_analysis.ipynb
│   └── 05_demand_forecasting.ipynb
├── src/
│   ├── cleaning.py           # M1: Cleaning, UTC->IST, dedup, refund linkage, cost grid
│   ├── unit_economics.py     # M2: Unit economics & city break-even tables
│   ├── analysis.py           # M3: DuckDB SQL execution + Pandas validation + behavior bonus
│   ├── experiment.py         # M4: ITT A/B test, SRM, balance, novelty decay
│   ├── forecasting.py        # Bonus: 5-model backtest + 4-week forecast (95% PI)
│   ├── generate_reports.py   # Matplotlib charts, 1-page CFO Memo PDF, Final Report PDF
│   └── generate_notebooks.py # Builds & executes all 5 notebooks
├── sql/
│   └── business_questions.sql # Complete DuckDB SQL for Q1–Q12
├── dashboard/
│   └── app.py                # M5: Interactive 12-section Streamlit + Plotly dashboard
├── reports/
│   ├── data_quality_report.csv
│   ├── answer_table.csv
│   ├── experiment_results.csv
│   ├── experiment_weekly.csv
│   ├── experiment_by_city.csv
│   ├── cfo_memo.pdf          # M6: Strictly 1-page CFO Decision Memo
│   ├── final_report.pdf      # Comprehensive 5-page executive analytics report
│   └── figures/              # Generated high-res charts
├── tests/
│   └── test_pipeline.py      # 14 automated validation checks
├── requirements.txt
├── PROJECT_STATUS.md
└── .gitignore
```

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place original competition CSV/JSON files in data/raw/
#    (orders.csv, customers.csv, stores.csv, riders.csv,
#     experiment_assignment.csv, cost_rider_by_hour.csv, cost_sheet.json)

# 3. Run the end-to-end analytics pipeline
python -m src.cleaning
python -m src.unit_economics
python -m src.analysis
python -m src.experiment
python -m src.forecasting
python -m src.generate_reports

# 4. Run automated validation tests
pytest -v

# 5. Launch the interactive BI dashboard
streamlit run dashboard/app.py
```

---

## Data Privacy & Repository Hygiene

Raw and processed customer-level datasets are excluded from version control via `.gitignore` to comply with competition redistribution rules and protect customer-level records. Only aggregated report CSVs, charts, PDFs, SQL, notebooks, and reproducible Python pipelines are included for GitHub submission.

---

## GitHub & Streamlit Community Cloud Deployment

1. **Create a public GitHub repo** (e.g. `zippto-night-owl`) and upload the project via Git (after installing Git) or GitHub Desktop/Web UI — verify that `*.csv` / `*.json` raw files at root, `data/raw/*`, and `data/processed/*` are **not** committed (already excluded in `.gitignore`).
2. **Deploy dashboard:** On [share.streamlit.io](https://share.streamlit.io), connect your GitHub repo, set **Main file path** to `dashboard/app.py`, and deploy. Theme settings are pre-configured in `.streamlit/config.toml` (Executive Blue & White).
   - *Note:* If deploying publicly without private customer-level data in `data/processed/`, add a read-only aggregated deployment artifact or run `streamlit run dashboard/app.py` locally with processed data.

