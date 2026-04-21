"""
Generator script for quarterly_forecast_exp007.ipynb
Run once from the alikhsan/ project root: python notebooks/pipeline/_gen_quarterly_notebook.py
"""
import json
from pathlib import Path

OUT_PATH = Path(__file__).parent / "quarterly_forecast_exp007.ipynb"

_cell_id_counter = [0]

def _mid():
    _cell_id_counter[0] += 1
    return f"qfe007-{_cell_id_counter[0]:03d}"

def md(text: str):
    return {
        "cell_type": "markdown",
        "id": _mid(),
        "metadata": {},
        "source": text,
    }

def code(text: str):
    return {
        "cell_type": "code",
        "id": _mid(),
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text,
    }

cells = [

# ─── Title ────────────────────────────────────────────────────────────────────
md("""\
# EXP-007 — Quarterly Planning Forecast (6-Month-Ahead)
## Al-Ikhsan Sports — Category-Level Q1 2027 Demand Planning

**Experiment:** EXP-007  
**Author:** Tan Jun Jie  
**Date:** 14 April 2026  
**Purpose:** Build a quarterly forecasting model that predicts demand for **Q1 2027** using
data available up to Q1 2026 — a 6-month data gap. Serves bulk purchasing / supplier negotiation decisions.

> ⚠️ **Key constraint:** ~12 quarters × 6 categories = ~72 data points total.
> Simple methods are expected to be competitive or superior to ML approaches.

| Section | Content |
|---------|---------|
| 1 | Setup & Data Loading |
| 2 | Aggregation — Weekly to Quarterly |
| 3 | Exploratory Data Analysis |
| 4 | Baseline Models |
| 5 | Evaluation Framework & Backtesting |
| 6 | (Optional) LightGBM on Quarterly Data |
| 7 | Final Forecast — Q1 2027 |
| 8 | Stakeholder Output |
| 9 | Conclusion & Model Selection |
"""),

# ─── Section 1 ───────────────────────────────────────────────────────────────
md("## Section 1 — Setup & Data Loading"),

code("""\
# ── Cell 1.1 — Imports & Config ────────────────────────────────────────────
from __future__ import annotations
import sys, warnings, gc
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import yaml
from scipy import stats

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")

# ── Project root ────────────────────────────────────────────────────────────
PROJECT_ROOT = next(
    (p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists()),
    Path.cwd(),
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"✓ Project root: {PROJECT_ROOT}")
print("✓ Setup complete.")
"""),

code("""\
# ── Cell 1.2 — Load Data (via project data-loader infrastructure) ───────────
from src.data.data_loader import load_datasets

CONFIG_PATH = PROJECT_ROOT / "configs" / "config_notebook.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Resolve paths relative to project root / notebooks
config["data"] = {
    k: str((PROJECT_ROOT / "notebooks" / v).resolve())
    for k, v in config["data"].items()
}

datasets = load_datasets(config["data"])

# Build flat weekly-grain DataFrame with Category (aggregate across all outlets)
sales_raw = datasets["sales"][["Skuerp", "Outlet", "Sales Date", "Sales Qty"]].copy()
sales_raw["Sales Date"] = pd.to_datetime(sales_raw["Sales Date"], errors="coerce")
sales_raw = sales_raw.dropna(subset=["Sales Date"])
sales_raw["week_start"] = sales_raw["Sales Date"].dt.to_period("W-SUN").dt.start_time

skuerp_slim = datasets["skuerp"][["Skuerp", "Category"]].drop_duplicates()

df_raw = (
    sales_raw
    .merge(skuerp_slim, on="Skuerp", how="left")
    .rename(columns={"Sales Qty": "sales_qty"})
    .dropna(subset=["Category"])
)
del sales_raw, skuerp_slim
gc.collect()

print(f"Loaded {len(df_raw):,} rows")
print(f"Date range: {df_raw['week_start'].min().date()} → {df_raw['week_start'].max().date()}")
print(f"Unique categories: {df_raw['Category'].nunique()}")
print(f"Unique outlets:    {df_raw['Outlet'].nunique()}")
print(f"Columns: {list(df_raw.columns)}")
"""),

code("""\
# ── Cell 1.3 — Filter to Core Categories ────────────────────────────────────
CORE_CATEGORIES = ["FOOTBALL", "TRAINING", "SANDAL", "RUNNING", "KIDS", "LIFESTYLE"]

df = df_raw[df_raw["Category"].isin(CORE_CATEGORIES)].copy()
del df_raw
gc.collect()

print(f"Core categories: {CORE_CATEGORIES}")
print(f"Filtered rows:   {len(df):,}")
print(f"Categories found in data: {sorted(df['Category'].unique())}")

# Verify all expected categories are present
missing_cats = [c for c in CORE_CATEGORIES if c not in df["Category"].unique()]
if missing_cats:
    print(f"⚠️  Missing categories (check name casing): {missing_cats}")
else:
    print("✓ All 6 core categories present.")
"""),

# ─── Section 2 ───────────────────────────────────────────────────────────────
md("## Section 2 — Data Aggregation: Weekly → Quarterly\n\n> Aggregates **all outlets** into a single portfolio-level quarterly figure per category. This is the right grain for bulk purchasing because suppliers ship to the chain, not to individual stores."),

code("""\
# ── Cell 2.1 — Create Quarter Column and Aggregate ───────────────────────────
df["quarter"] = df["week_start"].dt.to_period("Q")

quarterly = (
    df.groupby(["Category", "quarter"])["sales_qty"]
    .sum()
    .reset_index()
    .rename(columns={"sales_qty": "total_qty"})
)
quarterly["quarter_ts"] = quarterly["quarter"].dt.to_timestamp()
quarterly["year"]       = quarterly["quarter"].dt.year
quarterly["qtr"]        = quarterly["quarter"].dt.quarter

print(f"Quarterly data shape: {quarterly.shape}")
print(f"Quarters per category:")
for cat, n in quarterly.groupby("Category")["quarter"].nunique().items():
    q_range = quarterly[quarterly["Category"] == cat]["quarter"]
    print(f"  {cat}: {n} quarters ({q_range.min()} → {q_range.max()})")
"""),

code("""\
# ── Cell 2.2 — Pivot for Easy Viewing ───────────────────────────────────────
pivot = quarterly.pivot_table(
    index="Category",
    columns="quarter",
    values="total_qty",
    aggfunc="sum",
)
print("Quarterly Sales Summary (units — all outlets combined):")
pivot
"""),

# ─── Section 3 ───────────────────────────────────────────────────────────────
md("""\
## Section 3 — Exploratory Data Analysis (Quarterly Patterns)

> With only ~12 data points per category, **visual inspection is MORE important than any metric**.
> Answering 3 key questions:
> 1. Is there a consistent **seasonal pattern**?
> 2. Is there a **growth trend**?
> 3. Are there **anomalies** that need flagging?
"""),

code("""\
# ── Cell 3.1 — Time Series Plot per Category ─────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly["Category"] == cat].sort_values("quarter_ts")

    ax.plot(cat_data["quarter_ts"], cat_data["total_qty"], "o-", linewidth=2, markersize=8)
    ax.set_title(f"{cat}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total Qty")
    ax.tick_params(axis="x", rotation=45)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    for year in cat_data["year"].unique():
        year_start = pd.Timestamp(f"{year}-01-01")
        ax.axvline(x=year_start, color="gray", linestyle="--", alpha=0.3)

plt.suptitle("Quarterly Sales by Category — Full History", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.show()
"""),

code("""\
# ── Cell 3.2 — Seasonal Pattern Overlay (Most Important Plot) ────────────────
# Directly answers: "If I use last year's Q1 to predict this year's Q1, how reliable is that?"
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly["Category"] == cat]

    for year in sorted(cat_data["year"].unique()):
        year_data = cat_data[cat_data["year"] == year].sort_values("qtr")
        ax.plot(year_data["qtr"], year_data["total_qty"], "o-",
                label=str(year), linewidth=2, markersize=8)

    ax.set_title(f"{cat}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Total Qty")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    ax.legend()
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

plt.suptitle(
    "Seasonal Overlay — Same Category Across Years\\n"
    "(Roughly parallel lines = stable pattern = higher model confidence)",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
plt.show()
"""),

code("""\
# ── Cell 3.3 — YoY Growth Rate Table ────────────────────────────────────────
quarterly_sorted = quarterly.sort_values(["Category", "year", "qtr"])
quarterly_sorted["same_qtr_last_year"] = (
    quarterly_sorted.groupby(["Category", "qtr"])["total_qty"].shift(1)
)
quarterly_sorted["yoy_growth"] = (
    (quarterly_sorted["total_qty"] - quarterly_sorted["same_qtr_last_year"])
    / quarterly_sorted["same_qtr_last_year"]
)

yoy_summary = (
    quarterly_sorted.dropna(subset=["yoy_growth"])
    .groupby("Category")["yoy_growth"]
    .agg(["mean", "median", "std", "min", "max", "count"])
    .round(4)
)
yoy_summary.columns = ["Mean Growth", "Median Growth", "Std", "Min", "Max", "N obs"]
print("Year-over-Year Growth Rate Summary (all quarters):")
print("Tip: Std >> Mean → noisy growth → dampen the rate")
yoy_summary
"""),

code("""\
# ── Cell 3.4 — Q1-Specific Growth (Focus on Our Forecast Target) ─────────────
q1_data = quarterly_sorted[quarterly_sorted["qtr"] == 1].copy()

q1_growth = (
    q1_data.dropna(subset=["yoy_growth"])
    .groupby("Category")
    .agg(
        q1_count=("total_qty", "count"),
        q1_mean_qty=("total_qty", "mean"),
        q1_growth_mean=("yoy_growth", "mean"),
        q1_growth_median=("yoy_growth", "median"),
        q1_growth_std=("yoy_growth", "std"),
        latest_q1_qty=("total_qty", "last"),
    )
    .round(4)
)
print("Q1-Specific Growth Analysis:")
print("Key question: Q1_2027 ≈ latest_Q1 × (1 + q1_growth_mean × damping)")
q1_growth
"""),

code("""\
# ── Cell 3.5 — Coefficient of Variation per Category × Quarter ───────────────
cv_table = (
    quarterly.groupby(["Category", "qtr"])["total_qty"]
    .agg(mean="mean", std="std", count="count")
)
cv_table["cv"] = (cv_table["std"] / cv_table["mean"]).round(4)

cv_pivot = cv_table["cv"].unstack("qtr")
cv_pivot.columns = ["Q1 CV", "Q2 CV", "Q3 CV", "Q4 CV"]
print("Coefficient of Variation — Category × Quarter")
print("  CV < 0.10 = High confidence | 0.10-0.20 = Medium | > 0.20 = Low")
cv_pivot
"""),

# ─── Section 4 ───────────────────────────────────────────────────────────────
md("""\
## Section 4 — Baseline Models (Benchmarks)

> ⚠️ With ~12 data points per series, EVERY model must beat trivial baselines to justify its existence.
> Reference: Hyndman & Athanasopoulos — *Forecasting: Principles and Practice*.
"""),

code("""\
# ── Cell 4.1 — Define Baseline Forecast Methods ──────────────────────────────

def seasonal_naive(history_df, target_qtr, target_year):
    \"\"\"Seasonal Naive: forecast = same quarter last year.\"\"\"
    match = history_df[
        (history_df["qtr"] == target_qtr) &
        (history_df["year"] == target_year - 1)
    ]
    return float(match["total_qty"].values[0]) if len(match) > 0 else np.nan


def seasonal_naive_with_drift(history_df, target_qtr, target_year):
    \"\"\"Seasonal Naive + Drift: last year's same quarter plus average annual change.\"\"\"
    same_qtr = history_df[history_df["qtr"] == target_qtr].sort_values("year")
    if len(same_qtr) < 2:
        return seasonal_naive(history_df, target_qtr, target_year)
    first_val = same_qtr["total_qty"].iloc[0]
    last_val  = same_qtr["total_qty"].iloc[-1]
    n_years   = same_qtr["year"].iloc[-1] - same_qtr["year"].iloc[0]
    if n_years == 0:
        return float(last_val)
    drift_per_year = (last_val - first_val) / n_years
    years_ahead    = target_year - same_qtr["year"].iloc[-1]
    return float(last_val + drift_per_year * years_ahead)


def historical_average(history_df, target_qtr):
    \"\"\"Historical Average: mean of all same-quarter values.\"\"\"
    same_qtr = history_df[history_df["qtr"] == target_qtr]
    return float(same_qtr["total_qty"].mean())


def yoy_growth_forecast(history_df, target_qtr, target_year, damping=0.8):
    \"\"\"YoY Growth: last year's same quarter × (1 + geometric-mean growth × damping).\"\"\"
    same_qtr = history_df[history_df["qtr"] == target_qtr].sort_values("year")
    if len(same_qtr) < 2:
        return seasonal_naive(history_df, target_qtr, target_year)
    growth_rates = same_qtr["total_qty"].pct_change().dropna()
    if len(growth_rates) == 0:
        return float(same_qtr["total_qty"].iloc[-1])
    geo_mean_growth = (1 + growth_rates).prod() ** (1 / len(growth_rates)) - 1
    last_val    = float(same_qtr["total_qty"].iloc[-1])
    years_ahead = target_year - same_qtr["year"].iloc[-1]
    return last_val * (1 + geo_mean_growth * damping) ** years_ahead


# Collect into a dict for the backtest framework
forecast_methods = {
    "seasonal_naive":   seasonal_naive,
    "snaive_drift":     seasonal_naive_with_drift,
    "historical_avg":   historical_average,
    "yoy_d10":          lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=1.0),
    "yoy_d08":          lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=0.8),
    "yoy_d05":          lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=0.5),
}

print("✓ Baseline methods defined:")
for name in forecast_methods:
    print(f"  {name}")
"""),

# ─── Section 5 ───────────────────────────────────────────────────────────────
md("""\
## Section 5 — Evaluation Framework: Pattern Alignment & Backtesting

| Layer | What it tests | How |
|-------|--------------|-----|
| 1 | Visual Pattern Alignment | Overlay plot |
| 2 | Leave-One-Year-Out Backtesting | Retrodiction on each held-out year |
| 3 | Directional Accuracy | Sign test on YoY changes |
| 4 | Baseline Comparison (FVA) | WMAPE vs seasonal naive |
| 5 | Confidence Interval Calibration | Historical coverage check |
"""),

code("""\
# ── Cell 5.1 — Leave-One-Year-Out Backtesting ─────────────────────────────────

def leave_one_year_out_backtest(quarterly_df, categories, methods):
    \"\"\"
    For each category and testable year (where Q1 actual exists and there's ≥1 prior year
    of same-quarter data), forecast using only prior history and compare to actual.
    \"\"\"
    results = []
    for cat in categories:
        cat_data = quarterly_df[quarterly_df["Category"] == cat].copy()
        q1_years = sorted(cat_data[cat_data["qtr"] == 1]["year"].unique())
        testable_years = q1_years[1:]  # Skip first year — no prior Q1 to forecast from

        for ty in testable_years:
            actual_row = cat_data[(cat_data["qtr"] == 1) & (cat_data["year"] == ty)]
            if len(actual_row) == 0:
                continue
            actual = float(actual_row["total_qty"].values[0])
            history = cat_data[cat_data["year"] < ty]

            # Last actual Q1 (for direction check)
            prev_q1_rows = history[history["qtr"] == 1].sort_values("year")
            prev_q1 = float(prev_q1_rows["total_qty"].iloc[-1]) if len(prev_q1_rows) > 0 else np.nan

            for method_name, func in methods.items():
                try:
                    if method_name == "historical_avg":
                        fc = func(history, target_qtr=1)
                    else:
                        fc = func(history, target_qtr=1, target_year=ty)
                except Exception:
                    fc = np.nan

                error = (fc - actual) if not np.isnan(fc) else np.nan
                ape   = abs(error) / actual if (not np.isnan(error) and actual != 0) else np.nan

                dir_actual   = "up"   if actual > prev_q1  else "down"
                dir_forecast = "up"   if (not np.isnan(fc) and fc > prev_q1) else "down"

                results.append({
                    "Category":          cat,
                    "target_year":       ty,
                    "method":            method_name,
                    "forecast":          round(fc, 0) if not np.isnan(fc) else np.nan,
                    "actual":            actual,
                    "error":             round(error, 0) if not np.isnan(error) else np.nan,
                    "ape":               round(ape, 4)   if not np.isnan(ape)   else np.nan,
                    "direction_actual":  dir_actual,
                    "direction_forecast": dir_forecast,
                })
    return pd.DataFrame(results)


bt_results = leave_one_year_out_backtest(quarterly, CORE_CATEGORIES, forecast_methods)
print(f"Backtest results: {len(bt_results)} rows")
print(f"  Target years tested: {sorted(bt_results['target_year'].unique())}")
print(f"  Methods:             {list(bt_results['method'].unique())}")
bt_results.head(20)
"""),

code("""\
# ── Cell 5.2 — Backtest Summary Metrics ──────────────────────────────────────
bt_summary = (
    bt_results.groupby("method")
    .apply(lambda g: pd.Series({
        "WMAPE":            round(g["error"].abs().sum() / g["actual"].sum() * 100, 2),
        "MAE":              round(g["error"].abs().mean(), 0),
        "Mean_Bias":        round(g["error"].mean(), 0),
        "Median_APE_%":     round(g["ape"].median() * 100, 2),
        "N_tests":          len(g),
        "Dir_Accuracy_%":   round((g["direction_actual"] == g["direction_forecast"]).sum() / len(g) * 100, 1),
    }))
    .sort_values("WMAPE")
)

n_folds = bt_results["target_year"].nunique()
n_cats  = bt_results["Category"].nunique()

print("=" * 65)
print("BACKTEST RESULTS — Leave-One-Year-Out on Q1")
print("=" * 65)
print(f"  Backtest folds:      {n_folds} years")
print(f"  Categories:          {n_cats}")
print(f"  Total test points:   {len(bt_results) // len(forecast_methods)}")
if n_folds < 2:
    print("  ⚠️  Only 1 backtest fold — insufficient for reliable validation.")
print("=" * 65)
bt_summary
"""),

code("""\
# ── Cell 5.3 — Per-Category Backtest Results (Best Method) ───────────────────
best_method = bt_summary.index[0]
print(f"Best method (lowest WMAPE): {best_method}")
print()

cat_bt = (
    bt_results[bt_results["method"] == best_method]
    .groupby("Category")
    .apply(lambda g: pd.Series({
        "WMAPE":        round(g["error"].abs().sum() / g["actual"].sum() * 100, 2),
        "MAE":          round(g["error"].abs().mean(), 0),
        "Bias":         round(g["error"].mean(), 0),
        "Dir_Accuracy": f"{(g['direction_actual'] == g['direction_forecast']).sum()}/{len(g)}",
        "N_tests":      len(g),
    }))
)
cat_bt
"""),

code("""\
# ── Cell 5.4 — Visual Pattern Alignment ──────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly["Category"] == cat].sort_values("quarter_ts")

    ax.plot(cat_data["quarter_ts"], cat_data["total_qty"], "ko-",
            linewidth=2, markersize=8, label="Actual", zorder=3)

    cat_bt_data = bt_results[
        (bt_results["Category"] == cat) & (bt_results["method"] == best_method)
    ]
    first = True
    for _, row in cat_bt_data.iterrows():
        bt_ts = pd.Timestamp(f"{int(row['target_year'])}-01-01")
        ax.plot(bt_ts, row["forecast"], "rs", markersize=12, zorder=4,
                label="Backtest forecast" if first else "")
        ax.vlines(x=bt_ts,
                  ymin=min(row["actual"], row["forecast"]),
                  ymax=max(row["actual"], row["forecast"]),
                  colors="red", linestyles="--", alpha=0.5)
        first = False

    ax.set_title(f"{cat}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total Qty (Q1)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

plt.suptitle(
    f"Pattern Alignment — Backtest Forecasts vs Actuals\\nMethod: {best_method}",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
plt.show()
"""),

code("""\
# ── Cell 5.5 — Seasonal Shape Consistency Test ───────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly["Category"] == cat]

    for year in sorted(cat_data["year"].unique()):
        year_data = cat_data[cat_data["year"] == year].sort_values("qtr")
        if len(year_data) < 4:
            continue
        annual_total = year_data["total_qty"].sum()
        normalized = year_data["total_qty"] / annual_total * 100
        ax.plot(year_data["qtr"], normalized.values, "o-",
                label=str(year), linewidth=2, markersize=6)

    ax.axhline(y=25, color="gray", linestyle=":", alpha=0.5, label="Even split (25%)")
    ax.set_title(f"{cat}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("% of Annual Total")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    ax.legend(fontsize=7)
    ax.set_ylim(0, 55)

plt.suptitle(
    "Seasonal Shape Consistency — Each Year Normalized to 100%\\n"
    "(Overlapping lines = stable seasonal shape = higher confidence)",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
plt.show()
"""),

code("""\
# ── Cell 5.6 — Directional Accuracy Summary ──────────────────────────────────
direction_results = (
    bt_results.groupby("method")
    .apply(lambda g: pd.Series({
        "total_forecasts":      len(g),
        "direction_correct":    (g["direction_actual"] == g["direction_forecast"]).sum(),
        "direction_accuracy_%": round(
            (g["direction_actual"] == g["direction_forecast"]).sum() / len(g) * 100, 1
        ),
    }))
    .sort_values("direction_accuracy_%", ascending=False)
)
print("Directional Accuracy — Did the model predict UP or DOWN correctly?")
print("  50% = random guessing  |  >70% = useful directional signal")
direction_results
"""),

code("""\
# ── Cell 5.7 — Forecast Value Added (FVA) vs Seasonal Naive ─────────────────
snaive_wmape = bt_summary.loc["seasonal_naive", "WMAPE"]

fva_table = bt_summary[["WMAPE"]].copy()
fva_table["FVA_pp"] = (snaive_wmape - fva_table["WMAPE"]).round(2)
fva_table["FVA_%_relative"] = (
    (snaive_wmape - fva_table["WMAPE"]) / snaive_wmape * 100
).round(2)
fva_table["beats_naive"] = fva_table["FVA_pp"] > 0

print(f"Seasonal Naive WMAPE: {snaive_wmape:.2f}%")
print("FVA (pp) = Naive WMAPE − Model WMAPE  (positive = model is better)")
fva_table
"""),

# ─── Section 6 ───────────────────────────────────────────────────────────────
md("""\
## Section 6 — (Optional) LightGBM on Quarterly Data

> ⚠️ **Warning:** With ~30–50 training rows and 7 features, this model has ~4–7 rows per
> feature. Rule of thumb: need >10 rows per feature. This model is extremely FRAGILE.
> Include only for completeness; do not over-interpret results.
"""),

code("""\
# ── Cell 6.1 — Feature Engineering for Quarterly LGBM ───────────────────────
def build_quarterly_features(df):
    \"\"\"Build features at quarterly grain; each row = one category × one quarter.\"\"\"
    df = df.sort_values(["Category", "year", "qtr"]).copy()
    df["same_qtr_ly"]          = df.groupby(["Category", "qtr"])["total_qty"].shift(1)
    df["same_qtr_2y"]          = df.groupby(["Category", "qtr"])["total_qty"].shift(2)
    df["yoy_growth"]           = (df["total_qty"] - df["same_qtr_ly"]) / df["same_qtr_ly"]
    df["prev_qtr_qty"]         = df.groupby("Category")["total_qty"].shift(1)
    df["annual_total_rolling"] = (
        df.groupby("Category")["total_qty"]
        .transform(lambda x: x.rolling(4, min_periods=4).sum().shift(1))
    )
    df["category_encoded"] = pd.Categorical(df["Category"]).codes
    return df

quarterly_feat = build_quarterly_features(quarterly.copy())

feature_cols = [
    "same_qtr_ly", "same_qtr_2y", "yoy_growth",
    "prev_qtr_qty", "annual_total_rolling", "qtr", "category_encoded",
]
target_col = "total_qty"

print(f"Features built. Shape: {quarterly_feat.shape}")
print(f"NaN counts per feature:")
print(quarterly_feat[feature_cols].isna().sum().to_string())
"""),

code("""\
# ── Cell 6.2 — Train / Test Split and LGBM Training ─────────────────────────
import lightgbm as lgb

train_pool = quarterly_feat.dropna(subset=feature_cols + [target_col])
latest_year = train_pool["year"].max()
test_mask   = (train_pool["qtr"] == 1) & (train_pool["year"] == latest_year)

train_data = train_pool[~test_mask]
test_data  = train_pool[test_mask]

print(f"Training rows:  {len(train_data)}  ← VERY SMALL")
print(f"Test rows:      {len(test_data)}")
print(f"Features:       {len(feature_cols)}")
print(f"Rows/feature:   {len(train_data) / len(feature_cols):.1f}  (need >10 for reliability)")
print()

lgbm_q = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=50,
    max_depth=3,
    num_leaves=8,
    min_data_in_leaf=3,
    learning_rate=0.1,
    random_state=42,
    verbose=-1,
)
lgbm_q.fit(train_data[feature_cols], train_data[target_col])

test_preds = lgbm_q.predict(test_data[feature_cols])
lgbm_comparison = test_data[["Category", "year", "qtr", "total_qty"]].copy()
lgbm_comparison["lgbm_forecast"] = test_preds.round(0)
lgbm_comparison["error"]         = lgbm_comparison["lgbm_forecast"] - lgbm_comparison["total_qty"]
lgbm_comparison["ape_%"]         = (
    abs(lgbm_comparison["error"]) / lgbm_comparison["total_qty"] * 100
).round(2)

print(f"LGBM vs Actual — Q1 {latest_year} (holdout):")
lgbm_comparison[["Category", "total_qty", "lgbm_forecast", "error", "ape_%"]]
"""),

code("""\
# ── Cell 6.3 — Compare LGBM to Simple Methods on Same Holdout ────────────────
holdout_comparison = []

for _, row in lgbm_comparison.iterrows():
    cat = row["Category"]
    cat_history = quarterly_feat[
        (quarterly_feat["Category"] == cat) &
        (quarterly_feat["year"] < latest_year)
    ]
    holdout_comparison.append({
        "Category":       cat,
        "Actual":         row["total_qty"],
        "LGBM":           row["lgbm_forecast"],
        "Seasonal_Naive": seasonal_naive(cat_history, 1, latest_year),
        "SNaive_Drift":   seasonal_naive_with_drift(cat_history, 1, latest_year),
        "YoY_d08":        yoy_growth_forecast(cat_history, 1, latest_year, damping=0.8),
    })

holdout_df = pd.DataFrame(holdout_comparison)
print(f"Holdout comparison (Q1 {latest_year}):")
print()
for method in ["LGBM", "Seasonal_Naive", "SNaive_Drift", "YoY_d08"]:
    wmape = abs(holdout_df[method] - holdout_df["Actual"]).sum() / holdout_df["Actual"].sum() * 100
    print(f"  {method:20s} WMAPE: {wmape:.2f}%")

print()
print("⚠️  If LGBM does NOT beat Seasonal Naive → USE Seasonal Naive (simpler wins).")
holdout_df
"""),

# ─── Section 7 ───────────────────────────────────────────────────────────────
md("## Section 7 — Final Forecast: Q1 2027"),

code("""\
# ── Cell 7.1 — Generate Q1 2027 Forecast with Confidence Intervals ──────────
# Primary: yoy_d08 (damped YoY growth); checked against seasonal_naive and drift

final_forecasts = []

for cat in CORE_CATEGORIES:
    cat_data = quarterly[quarterly["Category"] == cat]

    fc_primary = yoy_growth_forecast(cat_data, target_qtr=1, target_year=2027, damping=0.8)
    fc_snaive  = seasonal_naive(cat_data, target_qtr=1, target_year=2027)
    fc_drift   = seasonal_naive_with_drift(cat_data, target_qtr=1, target_year=2027)
    fc_avg     = historical_average(cat_data, target_qtr=1)

    # Confidence intervals from historical Q1 variance
    q1_history = cat_data[cat_data["qtr"] == 1]["total_qty"]
    q1_std     = q1_history.std()
    q1_cv      = q1_std / q1_history.mean() if q1_history.mean() > 0 else np.nan

    lower_90 = max(0, fc_primary - 1.65 * q1_std)
    upper_90 = fc_primary + 1.65 * q1_std
    lower_80 = max(0, fc_primary - 1.28 * q1_std)
    upper_80 = fc_primary + 1.28 * q1_std

    if q1_cv < 0.10:
        confidence = "High"
    elif q1_cv < 0.20:
        confidence = "Medium"
    else:
        confidence = "Low"

    latest_q1_row = cat_data[cat_data["qtr"] == 1].sort_values("year").iloc[-1]
    latest_q1_qty  = float(latest_q1_row["total_qty"])
    latest_q1_year = int(latest_q1_row["year"])

    final_forecasts.append({
        "Category":              cat,
        f"Q1_{latest_q1_year}_Actual": int(latest_q1_qty),
        "Q1_2027_Forecast":      int(round(fc_primary)),
        "YoY_Change_%":          round((fc_primary / latest_q1_qty - 1) * 100, 1),
        "Lower_90":              int(round(lower_90)),
        "Upper_90":              int(round(upper_90)),
        "Range_Width_%":         round((upper_90 - lower_90) / fc_primary * 100, 1),
        "CV":                    round(float(q1_cv), 3) if not np.isnan(q1_cv) else None,
        "Confidence":            confidence,
        "SNaive_Check":          int(round(fc_snaive)) if not np.isnan(fc_snaive) else None,
        "Drift_Check":           int(round(fc_drift)),
        "HistAvg_Check":         int(round(fc_avg)),
    })

forecast_df = pd.DataFrame(final_forecasts)
print("=" * 80)
print("Q1 2027 PLANNING FORECAST — Al-Ikhsan Sports")
print("=" * 80)
forecast_df
"""),

code("""\
# ── Cell 7.2 — Visualization: Q1 History + Q1 2027 Forecast with CI Bands ───
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_q1 = quarterly[(quarterly["Category"] == cat) & (quarterly["qtr"] == 1)].sort_values("year")
    fc_row  = forecast_df[forecast_df["Category"] == cat].iloc[0]

    ax.plot(cat_q1["year"], cat_q1["total_qty"], "ko-",
            linewidth=2, markersize=10, label="Actual Q1", zorder=3)
    ax.plot(2027, fc_row["Q1_2027_Forecast"], "r*", markersize=20,
            label="Forecast", zorder=4)

    ax.fill_between(
        [2026.8, 2027.2],
        fc_row["Lower_90"], fc_row["Upper_90"],
        alpha=0.2, color="red", label="90% CI",
    )
    ax.plot(
        [cat_q1["year"].iloc[-1], 2027],
        [cat_q1["total_qty"].iloc[-1], fc_row["Q1_2027_Forecast"]],
        "r--", alpha=0.5,
    )

    conf = fc_row["Confidence"]
    yoy  = fc_row["YoY_Change_%"]
    ax.set_title(f"{cat} — {conf} Confidence ({yoy:+.1f}% YoY)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Q1 Sales (units)")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

plt.suptitle(
    "Q1 2027 Quarterly Planning Forecast — Al-Ikhsan Sports\\n"
    "(6-month-ahead estimate for bulk purchasing / supplier negotiation)",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
plt.show()
"""),

# ─── Section 8 ───────────────────────────────────────────────────────────────
md("## Section 8 — Stakeholder Output"),

code("""\
# ── Cell 8.1 — Export Forecast CSV ───────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "output" / "tiered_pipeline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Identify the latest Q1 year for output column
latest_q1_year_val = int(quarterly[quarterly["qtr"] == 1]["year"].max())

output_cols = [
    "Category",
    f"Q1_{latest_q1_year_val}_Actual",
    "Q1_2027_Forecast",
    "YoY_Change_%",
    "Lower_90",
    "Upper_90",
    "Range_Width_%",
    "Confidence",
    "SNaive_Check",
    "Drift_Check",
]
stakeholder_output = forecast_df[output_cols].copy()

out_path = OUTPUT_DIR / "q1_2027_planning_forecast.csv"
stakeholder_output.to_csv(out_path, index=False)
print(f"✓ Saved: {out_path}")
print()
stakeholder_output
"""),

md("""\
## Executive Summary — Q1 2027 Planning Forecast

**Purpose:** This forecast supports bulk purchasing decisions for Q1 2027
(January – March). It estimates total demand per category across all ~80 Al-Ikhsan outlets.

**Method:** Year-over-Year seasonal growth model with 0.8× damping factor,
validated via leave-one-year-out backtesting across historical Q1 periods.

**Key results:** *(fill in after running cells above)*
- Backtest WMAPE: **X%** (method: [best_method])  
- Forecast Value Added vs Seasonal Naive: **X pp**  
- Directional accuracy: **X%** (correctly predicted demand going up or down)

**Caveats:**
1. This is a **PLANNING-GRADE estimate**, not a precision forecast. Expect ±15–25% error.
2. The model has **NO visibility into events between Apr–Dec 2026**.
   If major market shifts occur, the forecast will not reflect them.
3. The weekly model should be re-run in **Dec 2026** to produce a refined short-term forecast.
4. Categories marked **"Low Confidence"** have high historical variance —
   use the wider confidence interval range for safety stock.
"""),

# ─── Section 9 ───────────────────────────────────────────────────────────────
md("## Section 9 — Conclusion & Model Selection"),

code("""\
# ── Cell 9.1 — Model Selection Decision Framework ───────────────────────────
print("MODEL SELECTION DECISION")
print("=" * 65)

best_wmape  = bt_summary["WMAPE"].iloc[0]
snaive_w    = bt_summary.loc["seasonal_naive", "WMAPE"]
best_dir    = bt_summary["Dir_Accuracy_%"].iloc[0]

print(f"  Best method:          {best_method}")
print(f"  Best WMAPE:           {best_wmape:.2f}%")
print(f"  Seasonal Naive WMAPE: {snaive_w:.2f}%")
print(f"  FVA:                  {snaive_w - best_wmape:+.2f} pp")
print(f"  Direction accuracy:   {best_dir:.1f}%")
print()
print("Decision rules:")
print("  1. If YoY growth (damped) beats Seasonal Naive → USE YoY")
print("  2. If LGBM beats YoY by >2pp WMAPE → USE LGBM (but flag fragility)")
print("  3. If nothing beats Seasonal Naive → USE Seasonal Naive (honest answer)")
print()
if snaive_w - best_wmape > 2:
    print(f"  ✓ DECISION: {best_method} (adds {snaive_w - best_wmape:.1f} pp over naive)")
elif snaive_w - best_wmape > 0:
    print(f"  ~ DECISION: {best_method} marginally beats naive (+{snaive_w - best_wmape:.1f} pp)")
else:
    print(f"  ✗ DECISION: Use Seasonal Naive — no method demonstrated added value.")
print()
print("Final note: This forecast is PLANNING-GRADE.")
print("Revisit with weekly model data in Dec 2026 for final replenishment.")
print("=" * 65)
"""),

]  # end cells

# ── Build notebook JSON ───────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.9.0",
        },
    },
    "cells": cells,
}

OUT_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"✓ Notebook written to: {OUT_PATH}")
print(f"  Total cells: {len(cells)}")
print(f"  Code cells:  {sum(1 for c in cells if c['cell_type'] == 'code')}")
print(f"  MD cells:    {sum(1 for c in cells if c['cell_type'] == 'markdown')}")
