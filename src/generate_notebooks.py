"""Programmatically build and execute all 5 polished Jupyter notebooks.

Every notebook executes cleanly from top to bottom against the real processed
data in data/processed/ and raw files in data/raw/, embedding real outputs,
tables, and visualizations with zero hardcoded numbers.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"


def _make_nb(cells: list, filename: str) -> Path:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.13"}
    NB_DIR.mkdir(parents=True, exist_ok=True)
    path = NB_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    return path


def _execute_nb(path: Path) -> None:
    with open(path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}})
    client.execute()
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)


def build_nb1_exploration() -> Path:
    cells = [
        new_markdown_cell("# 01. Zippto Night Owl — Raw Data Exploration\n\nSystematic schema, missingness, timestamp, duplicate, refund, and referential-integrity audit of all raw source files prior to cleaning."),
        new_code_cell("import json\nfrom pathlib import Path\nimport pandas as pd\nimport numpy as np\n\nRAW = Path('../data/raw')\norders = pd.read_csv(RAW / 'orders.csv')\ncustomers = pd.read_csv(RAW / 'customers.csv')\nstores = pd.read_csv(RAW / 'stores.csv')\nriders = pd.read_csv(RAW / 'riders.csv')\nexp = pd.read_csv(RAW / 'experiment_assignment.csv')\nrider_costs = pd.read_csv(RAW / 'cost_rider_by_hour.csv')\nwith open(RAW / 'cost_sheet.json') as f:\n    cost_sheet = json.load(f)\n\nfor name, df in [('orders', orders), ('customers', customers), ('stores', stores), ('riders', riders), ('experiment_assignment', exp), ('cost_rider_by_hour', rider_costs)]:\n    print(f'{name:24s}: shape={df.shape}, nulls={int(df.isna().sum().sum())}')\nprint('\\ncost_sheet.json:', cost_sheet)"),
        new_code_cell("print('--- Order Status ---')\nprint(orders['status'].value_counts(dropna=False))\nprint('\\n--- Source System ---')\nprint(orders['source_system'].value_counts(dropna=False))\nprint('\\n--- Raw City Spellings ---')\nprint(orders['city'].value_counts(dropna=False))\nprint('\\n--- is_test flag ---')\nprint(pd.crosstab(orders['is_test'], orders['status'], margins=True))"),
        new_code_cell("print('Exact full-row duplicates:', orders.duplicated().sum())\nprint('Duplicate order_id rows to drop:', len(orders) - orders['order_id'].nunique())\nprint('Refund rows ending in -R:', orders.loc[orders['status']=='REFUNDED', 'order_id'].str.endswith('-R').sum())\nprint('Sample refund rows:')\ndisplay(orders.loc[orders['status']=='REFUNDED'].head(5))"),
        new_code_cell("print('Timestamp format check by source_system:')\nfor ss, g in orders.groupby('source_system'):\n    print(f\"  {ss}: rows={len(g):,}, ends_with_Z={g['created_at'].str.endswith('Z').sum():,}, samples={g['created_at'].head(2).tolist()}\")"),
        new_code_cell("print('Experiment assignment balance (raw):')\nprint(exp['experiment_group'].value_counts())\nprint('Stores night_enabled by city:')\ndisplay(pd.crosstab(stores['city'], stores['night_enabled'], margins=True))"),
    ]
    return _make_nb(cells, "01_data_exploration.ipynb")


def build_nb2_cleaning() -> Path:
    cells = [
        new_markdown_cell("# 02. Zippto Night Owl — Data Cleaning & Validation (M1)\n\nExecutes `src/cleaning.py`, displays the full Data Quality Report, verifies UTC→IST conversion visually, confirms zero conflicts among duplicate `order_id`s, and checks refund + store-night fixed-cost reconciliation."),
        new_code_cell("import sys, json\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.cleaning import run_cleaning_pipeline\n\norders_clean, refunds_clean, dq_report, audit = run_cleaning_pipeline()\ndisplay(dq_report)"),
        new_code_cell("print('=== AUDIT METRICS ===')\nfor k, v in audit.items():\n    print(f'{k:42s}: {v}')"),
        new_code_cell("# Verify hourly distribution alignment between app (IST) and legacy_pos (converted UTC -> IST)\nfig, ax = plt.subplots(figsize=(10, 4))\nfor ss, lbl, col in [('app', 'app (native IST)', '#1D4ED8'), ('legacy_pos', 'legacy_pos (UTC -> IST)', '#60A5FA')]:\n    sub = orders_clean.loc[orders_clean['source_system'] == ss]\n    shares = sub['order_hour'].value_counts(normalize=True).sort_index()\n    ax.plot(shares.index, shares.values * 100, marker='o', label=lbl, color=col, linewidth=2)\nax.axvspan(-0.5, 3.5, color='#DBEAFE', alpha=0.5, label='Night (00-04 IST)')\nax.set_title('Post-Normalization Order Hour Share: app (IST) vs legacy_pos (UTC → IST)')\nax.set_xlabel('Hour of Day (IST)'); ax.set_ylabel('Share of Orders (%)')\nax.set_xticks(range(24)); ax.legend(); ax.grid(axis='y', alpha=0.3)\nplt.tight_layout(); plt.show()"),
        new_code_cell("# Check store-night cost grid (16 stores x 56 nights = 896)\nsn = pd.read_csv('../data/processed/store_nights.csv')\nprint('Total store-nights:', len(sn))\nprint('Zero-order store-nights:', int((sn['night_orders_in_store_night'] == 0).sum()))\nprint('Expected fixed cost: ₹{:,.2f}'.format(sn['fixed_store_night_cost'].sum()))\nprint('Allocated fixed cost: ₹{:,.2f}'.format(orders_clean['allocated_night_store_cost'].sum()))\ndisplay(sn.groupby('city')['night_orders_in_store_night'].agg(['count', 'min', 'mean', 'max', 'sum']).round(2))"),
    ]
    return _make_nb(cells, "02_data_cleaning.ipynb")


def build_nb3_business_analysis() -> Path:
    cells = [
        new_markdown_cell("# 03. Zippto Night Owl — Unit Economics, 12 Business Questions & Customer Behavior\n\nRuns DuckDB SQL validation against Pandas, decomposes unit economics (M2), answers all 12 questions (M3), and explores night vs day customer behavior & retention cohorts (Bonus)."),
        new_code_cell("import sys\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.unit_economics import run_unit_economics\nfrom src.analysis import run_all_business_analysis\n\nue = run_unit_economics()\nba = run_all_business_analysis()\ndisplay(ba['answer_table'][['question_id', 'business_question', 'answer', 'status', 'business_interpretation']])"),
        new_code_cell("print('=== Night vs Day Unit Economics (Since Launch) ===')\ndisplay(ue['ue_by_period'][['period_label','orders','aov','net_revenue_per_order','rider_cost_per_order','packaging_cost_per_order','night_store_cost_per_order','cm_before_store_per_order','cm_per_order','cm_refund_adj_per_order','contribution_margin']].round(2))\n\nprint('=== City-Level Night Break-Even Analysis ===')\ndisplay(ue['ue_by_city_night'][['city','orders','orders_per_store_night','breakeven_orders_per_store_night','cm_before_store_per_order','night_store_cost_per_order','cm_per_order','contribution_margin']].round(2))"),
        new_code_cell("fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))\ncn = ue['ue_by_city_night'].sort_values('cm_per_order')\ncolors = ['#DC2626' if x < 0 else '#059669' for x in cn['cm_per_order']]\naxes[0].bar(cn['city'], cn['cm_per_order'], color=colors)\naxes[0].axhline(0, color='#1E293B', linestyle='--', linewidth=1)\naxes[0].set_title('Contribution Margin per Night Order by City')\naxes[0].set_ylabel('CM / Order (₹)')\n\nx = range(len(cn))\nw = 0.35\naxes[1].bar([i - w/2 for i in x], cn['orders_per_store_night'], w, label='Actual / Store-Night', color='#1D4ED8')\naxes[1].bar([i + w/2 for i in x], cn['breakeven_orders_per_store_night'], w, label='Break-Even / Store-Night', color='#94A3B8')\naxes[1].set_xticks(list(x)); axes[1].set_xticklabels(cn['city'])\naxes[1].set_title('Orders per Store-Night vs Break-Even')\naxes[1].legend()\nplt.tight_layout(); plt.show()"),
        new_code_cell("print('=== Customer Behavior Comparison (Descriptive Only) ===')\ndisplay(ba['behavior']['comparison'].round(2))\nprint('=== Night-User Weekly Retention Cohorts (%) ===')\ndisplay(ba['behavior']['cohorts'].round(1))"),
    ]
    return _make_nb(cells, "03_business_analysis.ipynb")


def build_nb4_experiment() -> Path:
    cells = [
        new_markdown_cell("# 04. Zippto Night Owl — Free Delivery A/B Experiment Analysis (M4)\n\nStrict Intention-to-Treat (ITT) analysis across all 42,000 assigned users, including SRM check, pre-experiment balance, parametric & non-parametric tests, 95% CIs, weekly novelty trend, and city-level heterogeneity."),
        new_code_cell("import sys\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.experiment import run_experiment_analysis\n\nexp_out = run_experiment_analysis()\nprint('=== EXPERIMENT DIAGNOSTICS ===')\nfor k, v in exp_out['diagnostics'].items():\n    print(f'{k:36s}: {v}')"),
        new_code_cell("display(exp_out['results'][['metric','scope','treat_mean','control_mean','abs_diff','lift_pct','p_value','stat_sig_5pct']].round(4))"),
        new_code_cell("ew = exp_out['weekly']\nfig, axes = plt.subplots(1, 2, figsize=(12, 4.2))\naxes[0].errorbar(ew['week_num'], ew['lift_pct'], yerr=[ew['lift_pct']-ew['lift_ci_95_low'], ew['lift_ci_95_high']-ew['lift_pct']], fmt='-o', color='#1D4ED8', ecolor='#93C5FD', capsize=4, linewidth=2)\naxes[0].axhline(0, color='#DC2626', linestyle='--', linewidth=1)\naxes[0].set_title('Weekly Night Orders Lift % (95% CI) — Novelty Check')\naxes[0].set_xlabel('Week Number'); axes[0].set_ylabel('Lift (%)')\n\nec = exp_out['by_city']\naxes[1].bar(ec['city'], ec['cm_diff_per_user'], color=['#DC2626' if x < 0 else '#059669' for x in ec['cm_diff_per_user']])\naxes[1].axhline(0, color='#1E293B', linestyle='--', linewidth=1)\naxes[1].set_title('Incremental Night CM / Assigned User (Treat − Control)')\naxes[1].set_ylabel('INR / Assigned User (₹)')\nplt.tight_layout(); plt.show()"),
        new_code_cell("display(ew.round(4))\ndisplay(exp_out['by_city'].round(4))"),
    ]
    return _make_nb(cells, "04_experiment_analysis.ipynb")


def build_nb5_forecasting() -> Path:
    cells = [
        new_markdown_cell("# 05. Zippto Night Owl — 4-Week Night Demand Forecasting (Bonus)\n\nCompares statistical forecasting models on a W15–W16 holdout backtest (trained on W9–W14) and generates 4-week forecasts (W17–W20) with 95% prediction intervals and explicit limitations."),
        new_code_cell("import sys\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\nsys.path.insert(0, str(Path('..').resolve()))\nfrom src.forecasting import run_demand_forecast\n\nfc = run_demand_forecast()\nprint('Best backtest model:', fc['summary']['best_backtest_model'])\nprint('OLS trend slope:', round(fc['summary']['ols_weekly_slope_orders'], 2), 'orders/wk, p =', round(fc['summary']['ols_trend_p_value'], 4))\ndisplay(fc['comparison'].round(2))"),
        new_code_cell("best = fc['summary']['best_backtest_model']\nhist = fc['historical']\nf_best = fc['forecast'].loc[fc['forecast']['model'] == best]\nfig, ax = plt.subplots(figsize=(10, 4.2))\nax.plot(hist['week_num'], hist['night_orders'], '-o', color='#0F2B5B', linewidth=2.5, label='Actual (W9-W16)')\nax.plot(pd.concat([hist['week_num'].iloc[-1:], f_best['week_num']]), pd.concat([hist['night_orders'].iloc[-1:], f_best['forecast_night_orders']]), '--o', color='#1D4ED8', linewidth=2.5, label=f'Forecast ({best})')\nax.fill_between(f_best['week_num'], f_best['pi_95_low'], f_best['pi_95_high'], color='#93C5FD', alpha=0.3, label='95% PI')\nax.set_title(f'Weekly Night Orders & 4-Week Forecast ({best})')\nax.set_xlabel('Week Number'); ax.set_ylabel('Night Orders'); ax.legend(); ax.grid(axis='y', alpha=0.3)\nplt.tight_layout(); plt.show()"),
        new_code_cell("print('=== 4-Week Forecast (All Models) ===')\ndisplay(fc['forecast'].round(1))\nprint('=== City-Level 4-Week OLS Forecast ===')\ndisplay(fc['city_forecast'].round(1))\nprint('\\n=== Key Limitations ===')\nfor lim in fc['summary']['limitations']:\n    print('-', lim)"),
    ]
    return _make_nb(cells, "05_demand_forecasting.ipynb")


def main() -> None:
    builders = [
        build_nb1_exploration,
        build_nb2_cleaning,
        build_nb3_business_analysis,
        build_nb4_experiment,
        build_nb5_forecasting,
    ]
    for fn in builders:
        path = fn()
        print(f"Built {path.name}, executing...")
        _execute_nb(path)
        print(f"Executed {path.name} OK")


if __name__ == "__main__":
    main()
