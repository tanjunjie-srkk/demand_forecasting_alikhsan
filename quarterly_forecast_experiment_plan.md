# Detailed Experiment Plan — 6-Month-Ahead Quarterly Forecasting

> **Project:** Al-Ikhsan Sports — Category-Level Quarterly Demand Planning  
> **Author:** Tan Jun Jie  
> **Date:** 14 April 2026  
> **Purpose:** This plan is the specification for generating a complete Jupyter notebook (EXP-007) via copilot agent. Every cell, every output, every decision is described below.

---

## 0. Context for the Copilot Agent

**What this notebook does:**

Build a quarterly forecasting model that predicts demand for Q1 2027 using data available up to Q1 2026 — a 6-month data gap. This is a DIFFERENT model from the weekly LGBM forecaster. It operates at a quarterly grain and serves bulk purchasing / supplier negotiation decisions.

**What data is available:**

- Weekly sales data at Outlet × Category granularity, from approximately Q1 2023 to Q1 2026 (~156 weeks)
- 6 core forecastable categories: FOOTBALL, TRAINING, SANDAL, RUNNING, KIDS, LIFESTYLE
- Event calendar features (Raya, CNY, Deepavali, 11.11, 12.12, national sales)

**Why the current weekly model cannot do this:**

The weekly recursive forecaster compounds errors over each step. Predicting Q1 2027 from Q1 2026 requires ~39 recursive steps. By step 8, accuracy degrades below actionable threshold (WMAPE >30%). By step 39, the forecast is noise.

**Key constraint:** With only ~12 quarters × 6 categories = ~72 data points total, ML models will be fragile. Simple methods are expected to be competitive or superior.

---

## 1. Notebook Structure Overview

The notebook should have these sections, each as a markdown header cell followed by code cells:

```
1. Setup & Data Loading
2. Data Aggregation — Weekly to Quarterly
3. Exploratory Data Analysis (Quarterly Patterns)
4. Baseline Models (Benchmarks)
5. YoY Growth Model (Primary Approach)
6. (Optional) LightGBM on Quarterly Data
7. Evaluation Framework — Pattern Alignment & Backtesting
8. Final Forecast — Q1 2027
9. Output for Stakeholders
10. Conclusion & Caveats
```

---

## 2. Section 1 — Setup & Data Loading

### Cell 1.1 — Imports

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

print("Setup complete.")
```

### Cell 1.2 — Load Data

Load the same weekly sales dataset used by the main pipeline. The exact path depends on your project structure. Adapt as needed.

```python
# Load weekly sales data — same source as the main forecasting pipeline
# Adjust path to match your actual data location
df_raw = pd.read_csv('path/to/weekly_sales_data.csv', parse_dates=['week_start'])

# Verify expected columns
required_cols = ['week_start', 'Outlet', 'Category', 'sales_qty']
assert all(c in df_raw.columns for c in required_cols), f"Missing columns. Found: {df_raw.columns.tolist()}"

print(f"Loaded {len(df_raw):,} rows")
print(f"Date range: {df_raw['week_start'].min()} to {df_raw['week_start'].max()}")
print(f"Categories: {df_raw['Category'].nunique()}")
print(f"Outlets: {df_raw['Outlet'].nunique()}")
```

### Cell 1.3 — Filter to Core Categories

```python
CORE_CATEGORIES = ['FOOTBALL', 'TRAINING', 'SANDAL', 'RUNNING', 'KIDS', 'LIFESTYLE']
df = df_raw[df_raw['Category'].isin(CORE_CATEGORIES)].copy()
print(f"Filtered to {len(CORE_CATEGORIES)} core categories: {len(df):,} rows")
```

---

## 3. Section 2 — Data Aggregation (Weekly → Quarterly)

### Why this step matters

The weekly model operates at Weekly × Outlet × Category. The quarterly model aggregates UP to Quarterly × Category (summing across all outlets). This is the right grain for bulk purchasing because suppliers ship to the chain, not to individual stores.

### Cell 2.1 — Create Quarter Column and Aggregate

```python
# Create quarter period
df['quarter'] = df['week_start'].dt.to_period('Q')

# Aggregate: sum sales across all outlets, per category per quarter
quarterly = (
    df.groupby(['Category', 'quarter'])['sales_qty']
    .sum()
    .reset_index()
    .rename(columns={'sales_qty': 'total_qty'})
)

# Convert quarter to timestamp for easier plotting
quarterly['quarter_ts'] = quarterly['quarter'].dt.to_timestamp()

# Extract components for features later
quarterly['year'] = quarterly['quarter'].dt.year  
quarterly['qtr'] = quarterly['quarter'].dt.quarter

print(f"Quarterly data shape: {quarterly.shape}")
print(f"Quarters per category: {quarterly.groupby('Category')['quarter'].nunique().to_dict()}")
quarterly.head(10)
```

### Cell 2.2 — Pivot for Easy Viewing

```python
# Pivot table for readability
pivot = quarterly.pivot_table(
    index='Category', 
    columns='quarter', 
    values='total_qty', 
    aggfunc='sum'
)
print("Quarterly Sales Summary (units):")
pivot
```

**Expected output:** A table with ~6 rows (categories) and ~12-13 columns (quarters from Q1 2023 to Q1 2026). This is the entire dataset for the quarterly model.

---

## 4. Section 3 — Exploratory Data Analysis (Quarterly Patterns)

### Why EDA matters here

With only ~12 data points per category, you MUST visually inspect the data before building any model. You need to answer:

1. Is there a consistent seasonal pattern? (e.g., Q4 always higher than Q2)
2. Is there a growth trend? (e.g., each year higher than the last)
3. Are there any anomalies? (e.g., a quarter with unusually low sales due to COVID, lockdown, store closures)

These visual checks are MORE important than any metric when you have this little data.

### Cell 3.1 — Time Series Plot per Category

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly['Category'] == cat].sort_values('quarter_ts')
    
    ax.plot(cat_data['quarter_ts'], cat_data['total_qty'], 'o-', linewidth=2, markersize=8)
    ax.set_title(f'{cat}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Total Qty')
    ax.tick_params(axis='x', rotation=45)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    
    # Add year markers
    for year in cat_data['year'].unique():
        year_start = pd.Timestamp(f'{year}-01-01')
        ax.axvline(x=year_start, color='gray', linestyle='--', alpha=0.3)

plt.suptitle('Quarterly Sales by Category — Full History', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**What to look for:**
- Consistent peaks in the same quarter each year → seasonal pattern is stable → model can exploit this
- An upward or downward drift year-over-year → trend is present → need growth adjustment
- One quarter wildly different from same quarter in other years → anomaly → investigate before modeling

### Cell 3.2 — Seasonal Pattern Overlay (Same Quarter Across Years)

This is the MOST IMPORTANT plot in the entire notebook. It directly answers: "If I use last year's Q1 to predict this year's Q1, how reliable is that?"

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly['Category'] == cat]
    
    for year in sorted(cat_data['year'].unique()):
        year_data = cat_data[cat_data['year'] == year].sort_values('qtr')
        ax.plot(year_data['qtr'], year_data['total_qty'], 'o-', 
                label=str(year), linewidth=2, markersize=8)
    
    ax.set_title(f'{cat}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Quarter')
    ax.set_ylabel('Total Qty')
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4'])
    ax.legend()
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

plt.suptitle('Seasonal Overlay — Same Category Across Years\n(Lines should be roughly parallel if pattern is stable)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

**How to read this plot:**
- If the lines for 2023, 2024, 2025, 2026 are roughly parallel (same shape, just shifted up/down) → the seasonal pattern is STABLE → YoY model will work well
- If the lines cross each other frequently → the seasonal pattern is UNSTABLE → YoY model will be unreliable, need to flag this category as low confidence
- If the lines are consistently shifting upward year-over-year → there is a GROWTH TREND → the YoY growth rate adjustment is important

### Cell 3.3 — YoY Growth Rate Table

```python
# Compute YoY growth for each quarter within each category
quarterly_sorted = quarterly.sort_values(['Category', 'year', 'qtr'])
quarterly_sorted['same_qtr_last_year'] = (
    quarterly_sorted.groupby(['Category', 'qtr'])['total_qty'].shift(1)
)
quarterly_sorted['yoy_growth'] = (
    (quarterly_sorted['total_qty'] - quarterly_sorted['same_qtr_last_year']) 
    / quarterly_sorted['same_qtr_last_year']
)

# Summary table
yoy_summary = (
    quarterly_sorted.dropna(subset=['yoy_growth'])
    .groupby('Category')['yoy_growth']
    .agg(['mean', 'median', 'std', 'min', 'max', 'count'])
    .round(4)
)
yoy_summary.columns = ['Mean Growth', 'Median Growth', 'Std', 'Min', 'Max', 'N obs']
print("Year-over-Year Growth Rate Summary:")
yoy_summary
```

**What to look for:**
- If Std is much larger than Mean → growth is noisy → dampen the growth rate
- If Min and Max have opposite signs → some years grew, some shrank → be conservative
- If N obs is very small (< 3) → not enough history → flag as low confidence

### Cell 3.4 — Quarter-Specific Growth (Focus on Q1)

Since the target is Q1 2027, compute Q1-specific growth:

```python
q1_data = quarterly_sorted[quarterly_sorted['qtr'] == 1].copy()

q1_growth = (
    q1_data.dropna(subset=['yoy_growth'])
    .groupby('Category')
    .agg(
        q1_values_count=('total_qty', 'count'),
        q1_mean_qty=('total_qty', 'mean'),
        q1_growth_mean=('yoy_growth', 'mean'),
        q1_growth_median=('yoy_growth', 'median'),
        q1_growth_std=('yoy_growth', 'std'),
        latest_q1_qty=('total_qty', 'last')
    )
    .round(4)
)
print("Q1-Specific Growth Analysis:")
q1_growth
```

**Key question this answers:** "For FOOTBALL, Q1 has grown X% per year on average. The latest Q1 had Y units. So Q1 2027 ≈ Y × (1 + X%)."

### Cell 3.5 — Coefficient of Variation per Category per Quarter

This tells you how predictable each quarter is:

```python
cv_table = (
    quarterly.groupby(['Category', 'qtr'])['total_qty']
    .agg(mean='mean', std='std', count='count')
)
cv_table['cv'] = (cv_table['std'] / cv_table['mean']).round(4)

cv_pivot = cv_table['cv'].unstack('qtr')
cv_pivot.columns = ['Q1 CV', 'Q2 CV', 'Q3 CV', 'Q4 CV']
print("Coefficient of Variation by Category × Quarter:")
print("(Lower = more predictable. CV > 0.3 = high uncertainty)")
cv_pivot
```

---

## 5. Section 4 — Baseline Models (Benchmarks)

### Why baselines are critical

With ~12 data points per series, there is a real chance that EVERY model you try will be beaten by a trivial baseline. You need to know this BEFORE you present to stakeholders. The baselines also serve as the denominator for Forecast Value Added (FVA).

Reference: Hyndman & Athanasopoulos (Forecasting: Principles and Practice) establish that any model must beat these simple methods to justify its existence.

### Cell 4.1 — Define Baseline Methods

```python
def seasonal_naive(history_df, target_qtr, target_year):
    """
    Seasonal Naive: forecast = same quarter last year.
    For Q1 2027, forecast = Q1 2026 actual.
    """
    match = history_df[
        (history_df['qtr'] == target_qtr) & 
        (history_df['year'] == target_year - 1)
    ]
    if len(match) == 0:
        return np.nan
    return match['total_qty'].values[0]


def seasonal_naive_with_drift(history_df, target_qtr, target_year):
    """
    Seasonal Naive + Drift: last year's same quarter, plus average annual change.
    Drift = average change per year = (most_recent - earliest) / (n_years - 1)
    This is equivalent to drawing a line through first and last same-quarter obs
    and extrapolating.
    """
    same_qtr = history_df[history_df['qtr'] == target_qtr].sort_values('year')
    if len(same_qtr) < 2:
        return seasonal_naive(history_df, target_qtr, target_year)
    
    first_val = same_qtr['total_qty'].iloc[0]
    last_val = same_qtr['total_qty'].iloc[-1]
    n_years = same_qtr['year'].iloc[-1] - same_qtr['year'].iloc[0]
    
    if n_years == 0:
        return last_val
    
    drift_per_year = (last_val - first_val) / n_years
    years_ahead = target_year - same_qtr['year'].iloc[-1]
    
    return last_val + drift_per_year * years_ahead


def historical_average(history_df, target_qtr):
    """
    Historical Average: mean of all same-quarter historical values.
    For Q1 2027, forecast = mean(Q1 2023, Q1 2024, Q1 2025, Q1 2026).
    """
    same_qtr = history_df[history_df['qtr'] == target_qtr]
    return same_qtr['total_qty'].mean()


def yoy_growth_forecast(history_df, target_qtr, target_year, damping=0.8):
    """
    YoY Growth: last year's same quarter × (1 + average growth rate × damping).
    Damping shrinks the growth rate toward 0 to prevent wild extrapolation.
    """
    same_qtr = history_df[history_df['qtr'] == target_qtr].sort_values('year')
    if len(same_qtr) < 2:
        return seasonal_naive(history_df, target_qtr, target_year)
    
    # Compute geometric mean of YoY growth rates
    growth_rates = same_qtr['total_qty'].pct_change().dropna()
    if len(growth_rates) == 0:
        return same_qtr['total_qty'].iloc[-1]
    
    # Geometric mean: (1+g1)(1+g2)...(1+gn)^(1/n) - 1
    geo_mean_growth = (
        (1 + growth_rates).prod() ** (1 / len(growth_rates)) - 1
    )
    
    last_val = same_qtr['total_qty'].iloc[-1]
    years_ahead = target_year - same_qtr['year'].iloc[-1]
    
    return last_val * (1 + geo_mean_growth * damping) ** years_ahead


print("Baseline methods defined.")
```

---

## 6. Section 5 — Evaluation Framework: Pattern Alignment & Backtesting

### 6.1 The Core Problem with Evaluating This Model

You have ~3-4 Q1 observations per category (Q1 2023, Q1 2024, Q1 2025, Q1 2026). A standard train/test split would leave you with 1 test point — meaningless for computing any reliable metric.

**The solution is a multi-layered evaluation approach:**

| Layer | What it tests | How |
|-------|--------------|-----|
| Layer 1: Visual Pattern Alignment | Does the forecast follow the same seasonal shape as history? | Overlay plot |
| Layer 2: Leave-One-Year-Out Backtesting | How accurate would the model have been in the past? | Retrodiction on each held-out year |
| Layer 3: Directional Accuracy | Does the model get the direction right (up vs down)? | Sign test on YoY changes |
| Layer 4: Baseline Comparison (FVA) | Does the model beat trivial methods? | WMAPE comparison vs seasonal naive |
| Layer 5: Confidence Interval Calibration | Are the uncertainty bounds realistic? | Historical coverage check |

### Cell 5.1 — Leave-One-Year-Out Backtesting

This is the most important evaluation technique for this problem. The idea:

- Pretend you are in 2024 and need to predict Q1 2025. Use only data up to Q4 2024.
- Pretend you are in 2025 and need to predict Q1 2026. Use only data up to Q4 2025.
- For each pretend scenario, compute the error. Average across scenarios.

With 3 years of data, you get 2-3 backtest folds. It's not many, but it's honest.

```python
def leave_one_year_out_backtest(quarterly_df, categories, forecast_methods):
    """
    For each category, for each available target year (where we have actual Q1 data),
    pretend we don't have that year's data, forecast it, and compare to actual.
    
    Parameters
    ----------
    quarterly_df : DataFrame with columns [Category, year, qtr, total_qty]
    categories : list of category names
    forecast_methods : dict of {method_name: function}
        Each function signature: func(history_df, target_qtr, target_year) -> float
    
    Returns
    -------
    DataFrame with columns: Category, target_year, method, forecast, actual, error, ape
    """
    results = []
    
    for cat in categories:
        cat_data = quarterly_df[quarterly_df['Category'] == cat].copy()
        
        # Get all years that have Q1 data
        q1_years = sorted(
            cat_data[cat_data['qtr'] == 1]['year'].unique()
        )
        
        # We need at least 1 prior year to forecast, so skip the earliest year
        # as it cannot be backtested (no prior same-quarter obs exists)
        testable_years = q1_years[1:]  # e.g., [2024, 2025, 2026]
        
        for target_year in testable_years:
            # Get actual Q1 value for this year
            actual = cat_data[
                (cat_data['qtr'] == 1) & (cat_data['year'] == target_year)
            ]['total_qty'].values
            
            if len(actual) == 0:
                continue
            actual = actual[0]
            
            # History = everything BEFORE the target year
            # (simulating that we don't have the target year's data yet)
            history = cat_data[cat_data['year'] < target_year]
            
            for method_name, method_func in forecast_methods.items():
                try:
                    # Some methods need different signatures
                    if method_name == 'historical_average':
                        forecast = method_func(history, target_qtr=1)
                    else:
                        forecast = method_func(history, target_qtr=1, target_year=target_year)
                except Exception as e:
                    forecast = np.nan
                
                error = forecast - actual
                ape = abs(error) / actual if actual != 0 else np.nan
                
                results.append({
                    'Category': cat,
                    'target_year': target_year,
                    'method': method_name,
                    'forecast': round(forecast, 0) if not np.isnan(forecast) else np.nan,
                    'actual': actual,
                    'error': round(error, 0) if not np.isnan(error) else np.nan,
                    'ape': round(ape, 4) if not np.isnan(ape) else np.nan,
                    'direction_actual': 'up' if actual > history[history['qtr']==1]['total_qty'].iloc[-1] else 'down',
                    'direction_forecast': 'up' if forecast > history[history['qtr']==1]['total_qty'].iloc[-1] else 'down'
                })
    
    return pd.DataFrame(results)


# Define methods dictionary
forecast_methods = {
    'seasonal_naive': seasonal_naive,
    'snaive_drift': seasonal_naive_with_drift,
    'historical_average': historical_average,
    'yoy_growth_d08': lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=0.8),
    'yoy_growth_d05': lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=0.5),
    'yoy_growth_d10': lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=1.0),
}

# Run backtest
bt_results = leave_one_year_out_backtest(quarterly, CORE_CATEGORIES, forecast_methods)
print(f"Backtest results: {len(bt_results)} rows")
bt_results.head(20)
```

### Cell 5.2 — Backtest Summary Metrics

```python
# Compute WMAPE per method (volume-weighted, same as main pipeline)
bt_summary = (
    bt_results.groupby('method')
    .apply(lambda g: pd.Series({
        'WMAPE': (g['error'].abs().sum() / g['actual'].sum() * 100).round(2),
        'MAE': g['error'].abs().mean().round(0),
        'Mean_Bias': g['error'].mean().round(0),
        'Median_APE': (g['ape'].median() * 100).round(2),
        'N_tests': len(g),
        'Direction_Accuracy': (
            (g['direction_actual'] == g['direction_forecast']).sum() / len(g) * 100
        ).round(1)
    }))
    .sort_values('WMAPE')
)

print("="*70)
print("BACKTEST RESULTS — Leave-One-Year-Out on Q1")
print("="*70)
print(f"  Backtest folds: {bt_results['target_year'].nunique()} years")
print(f"  Categories: {bt_results['Category'].nunique()}")
print(f"  Total test points: {len(bt_results[bt_results['method'] == bt_results['method'].iloc[0]])}")
print("="*70)
bt_summary
```

### Cell 5.3 — Backtest Results per Category

```python
# Per-category WMAPE for the best method (useful for identifying weak categories)
best_method = bt_summary.index[0]  # lowest WMAPE
print(f"\nPer-Category Backtest Results — {best_method}:")

cat_bt = (
    bt_results[bt_results['method'] == best_method]
    .groupby('Category')
    .apply(lambda g: pd.Series({
        'WMAPE': (g['error'].abs().sum() / g['actual'].sum() * 100).round(2),
        'MAE': g['error'].abs().mean().round(0),
        'Bias': g['error'].mean().round(0),
        'Dir_Accuracy': f"{(g['direction_actual'] == g['direction_forecast']).sum()}/{len(g)}",
        'N_tests': len(g)
    }))
)
cat_bt
```

### Cell 5.4 — Visual Pattern Alignment Test

This is the qualitative check you asked about. It shows: does the forecast "make sense" visually?

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly['Category'] == cat].sort_values('quarter_ts')
    
    # Plot actual history
    ax.plot(cat_data['quarter_ts'], cat_data['total_qty'], 
            'ko-', linewidth=2, markersize=8, label='Actual', zorder=3)
    
    # For each backtest fold, plot the forecast point
    cat_bt_data = bt_results[
        (bt_results['Category'] == cat) & 
        (bt_results['method'] == best_method)
    ]
    for _, row in cat_bt_data.iterrows():
        bt_ts = pd.Timestamp(f"{int(row['target_year'])}-01-01")
        ax.plot(bt_ts, row['forecast'], 's', color='red', markersize=12, 
                zorder=4, label='Backtest forecast' if _ == cat_bt_data.index[0] else '')
        # Draw error line
        ax.vlines(x=bt_ts, ymin=min(row['actual'], row['forecast']), 
                  ymax=max(row['actual'], row['forecast']),
                  colors='red', linestyles='--', alpha=0.5)
    
    ax.set_title(f'{cat}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Total Qty (Q1)')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

plt.suptitle(f'Pattern Alignment — Backtest Forecasts vs Actuals\nMethod: {best_method}', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

### Cell 5.5 — Seasonal Shape Consistency Test

This answers: "Is the seasonal shape (Q1 peak, Q3 trough, etc.) consistent across years?"

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[quarterly['Category'] == cat]
    
    # Normalize each year's quarterly pattern to percentage of annual total
    for year in sorted(cat_data['year'].unique()):
        year_data = cat_data[cat_data['year'] == year].sort_values('qtr')
        if len(year_data) < 4:  # skip incomplete years
            continue
        annual_total = year_data['total_qty'].sum()
        normalized = year_data['total_qty'] / annual_total * 100
        ax.plot(year_data['qtr'], normalized.values, 'o-', label=str(year), 
                linewidth=2, markersize=6)
    
    # Add the "perfect consistency" reference (25% each quarter)
    ax.axhline(y=25, color='gray', linestyle=':', alpha=0.5, label='Even split (25%)')
    
    ax.set_title(f'{cat}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Quarter')
    ax.set_ylabel('% of Annual Total')
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4'])
    ax.legend(fontsize=7)
    ax.set_ylim(0, 50)

plt.suptitle('Seasonal Shape Consistency — Each Year Normalized to 100%\n(Parallel lines = stable seasonal pattern = high model confidence)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

**How to interpret:**
- If all year lines overlap closely → the seasonal shape is rock-solid → your Q1 proportion is reliable
- If lines diverge → seasonal mix is shifting → lower confidence in the forecast
- If Q1 is consistently ~30% of annual → you can use this as a cross-check: Q1 2027 ≈ 30% × projected 2027 annual total

### Cell 5.6 — Directional Accuracy Summary

Even if the magnitude is off, getting the DIRECTION right (demand going up vs going down YoY) is valuable for planning.

```python
direction_results = (
    bt_results.groupby('method')
    .apply(lambda g: pd.Series({
        'total_forecasts': len(g),
        'direction_correct': (g['direction_actual'] == g['direction_forecast']).sum(),
        'direction_accuracy_%': (
            (g['direction_actual'] == g['direction_forecast']).sum() / len(g) * 100
        ).round(1)
    }))
    .sort_values('direction_accuracy_%', ascending=False)
)

print("Directional Accuracy — Did the model predict UP or DOWN correctly?")
print("(50% = random guessing, >70% = useful directional signal)")
direction_results
```

### Cell 5.7 — Forecast Value Added (FVA) vs Seasonal Naive

The seasonal naive is the natural baseline for quarterly forecasting. Every other method must beat it to justify its existence.

```python
snaive_wmape = bt_summary.loc['seasonal_naive', 'WMAPE']

fva_table = bt_summary[['WMAPE']].copy()
fva_table['FVA_vs_snaive_%'] = (
    (snaive_wmape - fva_table['WMAPE']) / snaive_wmape * 100
).round(2)
fva_table['beats_snaive'] = fva_table['FVA_vs_snaive_%'] > 0

print(f"Seasonal Naive WMAPE: {snaive_wmape:.2f}%")
print("FVA = (Naive WMAPE - Model WMAPE) / Naive WMAPE × 100")
print("Positive FVA = model adds value over naive. Negative = model destroys value.\n")
fva_table
```

---

## 7. Section 6 — (Optional) LightGBM on Quarterly Data

### Cell 6.1 — Feature Engineering for Quarterly LGBM

```python
# Build features at quarterly grain
def build_quarterly_features(df):
    """
    Build features for quarterly forecasting.
    Each row = one category × one quarter.
    """
    df = df.sort_values(['Category', 'year', 'qtr']).copy()
    
    # Same quarter last year
    df['same_qtr_ly'] = df.groupby(['Category', 'qtr'])['total_qty'].shift(1)
    
    # Same quarter 2 years ago
    df['same_qtr_2y'] = df.groupby(['Category', 'qtr'])['total_qty'].shift(2)
    
    # YoY growth rate
    df['yoy_growth'] = (df['total_qty'] - df['same_qtr_ly']) / df['same_qtr_ly']
    
    # Previous quarter (lag 1 quarter)
    df['prev_qtr_qty'] = df.groupby('Category')['total_qty'].shift(1)
    
    # Annual total (sum of previous 4 quarters)
    df['annual_total_rolling'] = (
        df.groupby('Category')['total_qty']
        .transform(lambda x: x.rolling(4, min_periods=4).sum().shift(1))
    )
    
    # Category encoding
    df['category_encoded'] = pd.Categorical(df['Category']).codes
    
    return df

quarterly_feat = build_quarterly_features(quarterly.copy())
print(f"Features built. Shape: {quarterly_feat.shape}")
print(f"NaN counts:\n{quarterly_feat.isna().sum()}")
quarterly_feat.head(10)
```

### Cell 6.2 — Train/Test Split and Model Training

```python
# WARNING: This model has very few training rows.
# Print exact counts so the reader can judge reliability.

feature_cols = ['same_qtr_ly', 'same_qtr_2y', 'yoy_growth', 'prev_qtr_qty', 
                'annual_total_rolling', 'qtr', 'category_encoded']
target_col = 'total_qty'

# Drop rows with NaN features
train_pool = quarterly_feat.dropna(subset=feature_cols + [target_col])

# Hold out the latest year's Q1 for testing (simulates predicting Q1 2026)
latest_year = train_pool['year'].max()
test_mask = (train_pool['qtr'] == 1) & (train_pool['year'] == latest_year)

train_data = train_pool[~test_mask]
test_data = train_pool[test_mask]

print(f"Training rows: {len(train_data)}  (THIS IS VERY SMALL)")
print(f"Test rows: {len(test_data)}")
print(f"Features: {len(feature_cols)}")
print(f"\n⚠️  With {len(train_data)} training rows and {len(feature_cols)} features,")
print(f"   this model has approximately {len(train_data) / len(feature_cols):.1f} rows per feature.")
print(f"   Rule of thumb: need >10 rows per feature. This model is FRAGILE.")
```

```python
import lightgbm as lgb

lgbm_quarterly = lgb.LGBMRegressor(
    objective='regression',
    n_estimators=50,        # Keep very low — tiny dataset
    max_depth=3,            # Keep very shallow — prevent overfitting
    num_leaves=8,           # Much less than default 31
    min_data_in_leaf=3,     # Allow small leaves given tiny data
    learning_rate=0.1,
    random_state=42,
    verbose=-1
)

lgbm_quarterly.fit(
    train_data[feature_cols], 
    train_data[target_col]
)

# Predict on test
test_preds = lgbm_quarterly.predict(test_data[feature_cols])

# Compare to actual
lgbm_comparison = test_data[['Category', 'year', 'qtr', 'total_qty']].copy()
lgbm_comparison['lgbm_forecast'] = test_preds.round(0)
lgbm_comparison['error'] = lgbm_comparison['lgbm_forecast'] - lgbm_comparison['total_qty']
lgbm_comparison['ape'] = (abs(lgbm_comparison['error']) / lgbm_comparison['total_qty'] * 100).round(2)

print(f"\nLGBM vs Actual — Q1 {latest_year} (holdout):")
lgbm_comparison[['Category', 'total_qty', 'lgbm_forecast', 'error', 'ape']]
```

### Cell 6.3 — Compare LGBM to Simple Methods on Same Holdout

```python
# Compare all methods on the same holdout year
holdout_comparison = []

for _, row in lgbm_comparison.iterrows():
    cat = row['Category']
    cat_history = quarterly_feat[
        (quarterly_feat['Category'] == cat) & 
        (quarterly_feat['year'] < latest_year)
    ]
    
    entry = {
        'Category': cat,
        'Actual': row['total_qty'],
        'LGBM': row['lgbm_forecast'],
        'Seasonal_Naive': seasonal_naive(cat_history, 1, latest_year),
        'SNaive_Drift': seasonal_naive_with_drift(cat_history, 1, latest_year),
        'YoY_d08': yoy_growth_forecast(cat_history, 1, latest_year, damping=0.8),
    }
    holdout_comparison.append(entry)

holdout_df = pd.DataFrame(holdout_comparison)

# Compute WMAPE for each method
for method in ['LGBM', 'Seasonal_Naive', 'SNaive_Drift', 'YoY_d08']:
    wmape = (
        abs(holdout_df[method] - holdout_df['Actual']).sum() 
        / holdout_df['Actual'].sum() * 100
    )
    print(f"{method:20s} WMAPE: {wmape:.2f}%")

print("\n⚠️  If LGBM does not beat Seasonal Naive, USE Seasonal Naive.")
print("   Simpler is better when data is scarce.")
```

---

## 8. Section 7 — Final Forecast: Q1 2027

### Cell 7.1 — Generate Q1 2027 Forecast with Confidence Intervals

```python
# Select the best method based on backtest results
# (This will be determined by the backtest — use the method with lowest WMAPE)
# For now, default to yoy_growth_d08 as the primary and seasonal_naive as fallback

final_forecasts = []

for cat in CORE_CATEGORIES:
    cat_data = quarterly[quarterly['Category'] == cat]
    
    # Primary forecast
    forecast_primary = yoy_growth_forecast(cat_data, target_qtr=1, target_year=2027, damping=0.8)
    
    # Baseline comparison
    forecast_snaive = seasonal_naive(cat_data, target_qtr=1, target_year=2027)
    forecast_drift = seasonal_naive_with_drift(cat_data, target_qtr=1, target_year=2027)
    forecast_avg = historical_average(cat_data, target_qtr=1)
    
    # Confidence intervals from historical Q1 variance
    q1_history = cat_data[cat_data['qtr'] == 1]['total_qty']
    q1_std = q1_history.std()
    q1_cv = q1_std / q1_history.mean() if q1_history.mean() > 0 else np.nan
    
    # 80% CI (z=1.28) and 90% CI (z=1.65)
    lower_90 = max(0, forecast_primary - 1.65 * q1_std)
    upper_90 = forecast_primary + 1.65 * q1_std
    lower_80 = max(0, forecast_primary - 1.28 * q1_std)
    upper_80 = forecast_primary + 1.28 * q1_std
    
    # Confidence rating
    if q1_cv < 0.10:
        confidence = 'High'
    elif q1_cv < 0.20:
        confidence = 'Medium'
    else:
        confidence = 'Low'
    
    # Latest actual Q1
    latest_q1 = cat_data[cat_data['qtr'] == 1].sort_values('year')['total_qty'].iloc[-1]
    latest_q1_year = cat_data[cat_data['qtr'] == 1].sort_values('year')['year'].iloc[-1]
    
    final_forecasts.append({
        'Category': cat,
        f'Q1_{latest_q1_year}_Actual': int(latest_q1),
        'Q1_2027_Forecast': int(round(forecast_primary)),
        'YoY_Change_%': round((forecast_primary / latest_q1 - 1) * 100, 1),
        'Lower_90': int(round(lower_90)),
        'Upper_90': int(round(upper_90)),
        'Range_Width_%': round((upper_90 - lower_90) / forecast_primary * 100, 1),
        'Confidence': confidence,
        'SNaive_Check': int(round(forecast_snaive)),
        'Drift_Check': int(round(forecast_drift)),
        'Avg_Check': int(round(forecast_avg)),
    })

forecast_df = pd.DataFrame(final_forecasts)
print("="*80)
print("Q1 2027 PLANNING FORECAST — Al-Ikhsan Sports")
print("="*80)
forecast_df
```

### Cell 7.2 — Visualization: Q1 2027 Forecast with Confidence Bands

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
axes = axes.flatten()

for i, cat in enumerate(CORE_CATEGORIES):
    ax = axes[i]
    cat_data = quarterly[(quarterly['Category'] == cat) & (quarterly['qtr'] == 1)].sort_values('year')
    fc_row = forecast_df[forecast_df['Category'] == cat].iloc[0]
    
    # Historical Q1 values
    ax.plot(cat_data['year'], cat_data['total_qty'], 'ko-', 
            linewidth=2, markersize=10, label='Actual Q1', zorder=3)
    
    # Forecast point
    ax.plot(2027, fc_row['Q1_2027_Forecast'], 'r*', markersize=20, 
            label='Forecast', zorder=4)
    
    # 90% CI band
    ax.fill_between([2026.8, 2027.2], 
                     fc_row['Lower_90'], fc_row['Upper_90'],
                     alpha=0.2, color='red', label='90% CI')
    
    # Connect last actual to forecast with dashed line
    ax.plot([cat_data['year'].iloc[-1], 2027], 
            [cat_data['total_qty'].iloc[-1], fc_row['Q1_2027_Forecast']],
            'r--', alpha=0.5)
    
    ax.set_title(f"{cat} — {fc_row['Confidence']} Confidence", 
                fontsize=13, fontweight='bold')
    ax.set_ylabel('Q1 Sales (units)')
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

plt.suptitle('Q1 2027 Quarterly Planning Forecast — Al-Ikhsan Sports\n(6-month-ahead estimate for bulk purchasing)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## 9. Section 8 — Stakeholder Output

### Cell 8.1 — Export Forecast CSV

```python
# Clean output for stakeholders
output_cols = ['Category', f'Q1_{latest_q1_year}_Actual', 'Q1_2027_Forecast', 
               'YoY_Change_%', 'Lower_90', 'Upper_90', 'Confidence']
stakeholder_output = forecast_df[output_cols].copy()
stakeholder_output.to_csv('q1_2027_planning_forecast.csv', index=False)
print("Saved: q1_2027_planning_forecast.csv")
stakeholder_output
```

### Cell 8.2 — Executive Summary Cell (Markdown)

Add this as a markdown cell in the notebook:

```markdown
## Executive Summary — Q1 2027 Planning Forecast

**Purpose:** This forecast supports bulk purchasing decisions for Q1 2027 
(January – March). It estimates total demand per category across all ~80 Al-Ikhsan outlets.

**Method:** Year-over-Year seasonal growth model with 0.8× damping factor, 
validated via leave-one-year-out backtesting across 2-3 historical Q1 periods.

**Key results:**
- Backtest WMAPE: X% (method: [best_method])
- Forecast Value Added vs Seasonal Naive: X%
- Directional accuracy: X% (correctly predicted demand going up or down)

**Caveats:**
1. This is a PLANNING-GRADE estimate, not a precision forecast. 
   Expect ±15–25% error.
2. The model has NO visibility into events between Apr–Dec 2026. 
   If major market shifts occur, the forecast will not reflect them.
3. The weekly model should be re-run in Dec 2026 to produce a refined 
   short-term forecast for final replenishment.
4. Categories marked "Low Confidence" have high historical variance — 
   use the wider confidence interval range for safety stock.
```

---

## 10. Section 9 — Conclusion & Next Steps

### Cell 9.1 — Model Selection Decision

```python
# Final decision framework
print("MODEL SELECTION DECISION")
print("="*60)

# Rule: Use the simplest method that is within 2pp WMAPE of the best
# If LGBM is not >2pp better than YoY, use YoY (simpler wins)
print(f"""
Decision rules:
1. If YoY growth (damped) beats Seasonal Naive on backtest → USE YoY
2. If LGBM beats YoY by >2pp WMAPE → USE LGBM (but flag fragility)
3. If nothing beats Seasonal Naive → USE Seasonal Naive (honest answer)

Remember: with {len(train_data) if 'train_data' in dir() else '~30-50'} training rows,
ANY model is a thin estimate. The confidence intervals matter more than the point forecast.
""")
```

---

## Appendix A — Notebook Checklist for Copilot Agent

The copilot agent should verify these before marking the notebook complete:

- [ ] All 6 core categories present in output
- [ ] Quarterly aggregation sums match: verify one category manually (sum weekly → check equals quarterly)
- [ ] Seasonal overlay plot (Cell 3.2) generated and visually inspected
- [ ] Leave-one-year-out backtest has ≥2 test folds (if only 1, note insufficient validation)
- [ ] FVA computed vs seasonal naive — clearly states whether model beats naive
- [ ] Direction accuracy computed — clearly states whether model gets up/down right
- [ ] Confidence intervals computed and reasonable (not wider than the forecast itself)
- [ ] Final forecast CSV exported with all required columns
- [ ] All plots have clear titles, axis labels, and legends
- [ ] Executive summary markdown cell filled in with actual numbers
- [ ] Warning about 6-month data gap clearly stated in conclusion

---

## Appendix B — Glossary for Stakeholders

| Term | Meaning |
|------|---------|
| WMAPE | Weighted Mean Absolute Percentage Error — lower is better |
| FVA | Forecast Value Added — does the model beat the simplest approach? |
| Seasonal Naive | "Use last year's Q1 as this year's forecast" — the simplest possible method |
| YoY Growth | Year-over-Year growth rate — how much Q1 sales change each year |
| Damping | Shrinking the growth rate toward 0 to avoid overconfident extrapolation |
| 90% CI | 90% Confidence Interval — we expect the actual to fall within this range 9 out of 10 times |
| Leave-One-Year-Out | Validation method: pretend one year doesn't exist, forecast it, check accuracy |
| Directional Accuracy | Did the model correctly predict whether demand would go UP or DOWN? |
| Planning-grade | Suitable for approximate decisions (bulk orders), not precision decisions (weekly restock) |
