# Copilot Agent Prompt — Extended Quarterly Forecast (EXP-007b)

> **Project:** Al-Ikhsan Sports — Category-Level Quarterly Demand Planning  
> **Author:** Tan Jun Jie  
> **Date:** 15 April 2026  
> **Parent Notebook:** `quarterly_forecast_exp007.ipynb`  
> **Purpose:** Extend EXP-007 with additional forecasting methods that use the FULL quarterly dataset (all Q1–Q4 data), add Q2 2027 as a second forecast target, and implement top-down disaggregation to Outlet × Category for procurement-ready output.

---

## 0. Context for the Copilot Agent

### What already exists

EXP-007 built a quarterly forecasting model at **Category** level to predict Q1 2027. It tested 4 methods: Seasonal Naive, Seasonal Naive with Drift, YoY Growth (damped), and LightGBM. All of these methods (except LightGBM) use ONLY same-quarter historical data to predict the target quarter — e.g., only Q1 2023, Q1 2024, Q1 2025 to predict Q1 2027.

### What this extension adds

The original methods discard Q2, Q3, Q4 data. This extension adds **3 new methods** that leverage the FULL 14-quarter history (all quarters, all categories), while still producing Q1-specific and Q2-specific forecasts. It also adds a **top-down disaggregation layer** that converts Category-level forecasts into Outlet × Category procurement quantities.

### Critical data issue to fix first

**Q1 2026 is incomplete.** The raw data ends on 2026-01-26, meaning Q1 2026 has only ~4 weeks instead of 13. The Q1 2026 values (e.g., FOOTBALL = 10,394 vs prior Q1s of 37,000–50,000) are truncated and MUST NOT be used as-is. The notebook must handle this before any modelling.

### Data available

- Weekly sales data at Outlet × Category granularity: ~2022-12-26 to 2026-01-26 (~1.86M rows)
- 6 core categories: FOOTBALL, TRAINING, SANDAL, RUNNING, KIDS, LIFESTYLE
- ~80 active outlets (234 in raw data, but many are low-volume or inactive)
- Quarterly aggregated data: 84 rows (6 categories × 14 quarters, from Q4 2022 to Q1 2026)

### Forecast targets

- **Q1 2027** (January–March 2027) — 6 months ahead, for bulk purchasing
- **Q2 2027** (April–June 2027) — 9 months ahead, for supplier negotiation

### Final output grain

- **Category level:** Point forecasts + 90% confidence intervals (for strategic planning)
- **Outlet × Category level:** Disaggregated procurement quantities (for ordering)

---

## 1. Notebook Structure — New Sections to Add

Add these sections AFTER the existing EXP-007 content (after Section 9). The existing sections remain unchanged except for Section 0 (data fix).

```
Section 0  — Data Fix: Handle Incomplete Q1 2026
Section 10 — Method 5: STL Decomposition + Trend Extrapolation
Section 11 — Method 6: ETS (Holt-Winters Exponential Smoothing)
Section 12 — Method 7: Proportion-Based (Annual Forecast × Q-share)
Section 13 — Extended Backtest: All 7 Methods Head-to-Head
Section 14 — Q2 2027 Forecast (All Methods)
Section 15 — Top-Down Disaggregation: Category → Outlet × Category
Section 16 — Final Stakeholder Output (Q1 + Q2, Category + Outlet)
Section 17 — Conclusion & Method Selection
```

---

## 2. Section 0 — Data Fix: Handle Incomplete Q1 2026

### Why this section exists

Q1 2026 contains only ~4 weeks of data (ending 2026-01-26), not the full 13 weeks. Every model that uses Q1 2026 as an anchor will produce catastrophically low forecasts if this isn't fixed.

### Cell 0.1 — Diagnose the Truncation

```python
# Check how many weeks each quarter has
weeks_per_quarter = (
    df.groupby(['Category', 'quarter'])['week_start']
    .nunique()
    .reset_index()
    .rename(columns={'week_start': 'n_weeks'})
)

# Show Q1 2026 specifically
q1_2026_weeks = weeks_per_quarter[
    weeks_per_quarter['quarter'] == pd.Period('2026Q1', freq='Q')
]
print("Q1 2026 week count per category:")
print(q1_2026_weeks[['Category', 'n_weeks']].to_string(index=False))

# Compare to typical quarter length
typical_weeks = (
    weeks_per_quarter[weeks_per_quarter['quarter'] < pd.Period('2026Q1', freq='Q')]
    .groupby('Category')['n_weeks']
    .agg(['mean', 'min', 'max'])
    .round(1)
)
print("\nTypical weeks per quarter (pre-2026):")
print(typical_weeks)

# Flag: is Q1 2026 materially shorter?
q1_2026_avg_weeks = q1_2026_weeks['n_weeks'].mean()
typical_avg_weeks = typical_weeks['mean'].mean()
print(f"\nQ1 2026 average: {q1_2026_avg_weeks:.0f} weeks")
print(f"Typical average: {typical_avg_weeks:.0f} weeks")

if q1_2026_avg_weeks < typical_avg_weeks * 0.7:
    print("⚠️  Q1 2026 is INCOMPLETE — must be excluded or pro-rated before modelling.")
    Q1_2026_COMPLETE = False
else:
    print("✓ Q1 2026 appears complete.")
    Q1_2026_COMPLETE = True
```

### Cell 0.2 — Create Two Dataset Versions

```python
# Version A: Exclude Q1 2026 entirely (conservative, recommended for primary forecast)
quarterly_clean = quarterly[quarterly['quarter'] != pd.Period('2026Q1', freq='Q')].copy()

# Version B: Pro-rate Q1 2026 (for sensitivity check)
if not Q1_2026_COMPLETE:
    # Get actual weeks in Q1 2026 and typical weeks for Q1
    q1_2026_actual_weeks = q1_2026_weeks['n_weeks'].iloc[0]
    typical_q1_weeks = int(typical_weeks.loc[CORE_CATEGORIES[0], 'mean'])  # ~13

    quarterly_prorated = quarterly.copy()
    mask = quarterly_prorated['quarter'] == pd.Period('2026Q1', freq='Q')
    quarterly_prorated.loc[mask, 'total_qty'] = (
        quarterly_prorated.loc[mask, 'total_qty']
        / q1_2026_actual_weeks
        * typical_q1_weeks
    ).round(0).astype(int)

    print("Pro-rated Q1 2026 values:")
    print(quarterly_prorated[mask][['Category', 'total_qty']].to_string(index=False))
else:
    quarterly_prorated = quarterly.copy()

# Primary dataset for modelling = Version A (Q1 2026 excluded)
# Sensitivity dataset = Version B (Q1 2026 pro-rated)
quarterly_model = quarterly_clean.copy()
print(f"\nPrimary modelling dataset: {len(quarterly_model)} rows (Q1 2026 excluded)")
print(f"Latest Q1 available: {quarterly_model[quarterly_model['qtr'] == 1]['year'].max()}")
```

**Important:** All subsequent model fitting and backtesting should use `quarterly_model` (Version A) as the primary dataset. Version B (`quarterly_prorated`) is used ONLY in a sensitivity check at the end.

---

## 3. Section 10 — Method 5: STL Decomposition + Trend Extrapolation

### Why this method

STL (Seasonal and Trend decomposition using Loess) decomposes the full time series into three components: trend, seasonal pattern, and residual. This allows us to:
1. Estimate the **trend** using ALL 13 complete quarters (not just Q1 data)
2. Extract the **Q1-specific seasonal factor** from the seasonal component
3. Forecast Q1 2027 = extrapolated trend at Q1 2027 + Q1 seasonal factor

This is supported by Cleveland et al. (1990) — the original STL paper — and is a standard approach in FPP3 (Hyndman & Athanasopoulos, Chapter 3).

### Cell 10.1 — STL Decomposition per Category

```python
from statsmodels.tsa.seasonal import STL

def stl_forecast(history_df, target_qtr, target_year, seasonal_period=4):
    """
    STL decomposition → trend extrapolation + seasonal factor.

    Steps:
    1. Decompose the full quarterly series into trend + seasonal + residual
    2. Extrapolate the trend using a simple linear fit on the last 8 quarters
    3. Extract the seasonal factor for the target quarter
    4. Forecast = extrapolated trend + seasonal factor
    """
    # Need at least 2 full cycles (8 quarters) for reliable STL
    if len(history_df) < 8:
        return np.nan

    # Sort and create a clean time index
    ts = history_df.sort_values(['year', 'qtr']).set_index('quarter_ts')['total_qty']

    # STL decomposition
    try:
        stl = STL(ts, period=seasonal_period, robust=True)
        result = stl.fit()
    except Exception:
        return np.nan

    trend = result.trend
    seasonal = result.seasonal

    # Extrapolate trend: linear regression on last 8 trend points
    recent_trend = trend.iloc[-8:].reset_index(drop=True)
    x = np.arange(len(recent_trend))
    slope, intercept = np.polyfit(x, recent_trend.values, 1)

    # How many quarters ahead is the target?
    last_quarter_ts = ts.index[-1]
    target_ts = pd.Timestamp(f"{target_year}-{(target_qtr - 1) * 3 + 1:02d}-01")
    quarters_ahead = int((target_ts - last_quarter_ts).days / 91.25)  # approximate
    extrapolated_trend = intercept + slope * (len(recent_trend) - 1 + quarters_ahead)

    # Seasonal factor for the target quarter
    # Average the seasonal component for all instances of this quarter number
    seasonal_df = pd.DataFrame({'seasonal': seasonal, 'qtr': ts.index.quarter})
    q_seasonal = seasonal_df[seasonal_df['qtr'] == target_qtr]['seasonal'].mean()

    forecast = extrapolated_trend + q_seasonal
    return max(0, forecast)  # floor at 0


# Test on one category
test_cat = quarterly_model[quarterly_model['Category'] == 'FOOTBALL']
print(f"STL test (FOOTBALL, Q1 2027): {stl_forecast(test_cat, 1, 2027):,.0f}")
print(f"STL test (FOOTBALL, Q2 2027): {stl_forecast(test_cat, 2, 2027):,.0f}")
print("Method defined: stl_forecast()")
```

### Cell 10.2 — Visualise STL Components (FOOTBALL as Example)

```python
# Show the decomposition for one category so stakeholders can see what the model is doing
cat_data = quarterly_model[quarterly_model['Category'] == 'FOOTBALL'].sort_values(['year', 'qtr'])
ts = cat_data.set_index('quarter_ts')['total_qty']

stl = STL(ts, period=4, robust=True)
result = stl.fit()

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
result.observed.plot(ax=axes[0], marker='o', title='Observed')
result.trend.plot(ax=axes[1], marker='o', title='Trend', color='orange')
result.seasonal.plot(ax=axes[2], marker='o', title='Seasonal', color='green')
result.resid.plot(ax=axes[3], marker='o', title='Residual', color='red')

for ax in axes:
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

plt.suptitle('STL Decomposition — FOOTBALL (Full Quarterly History)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## 4. Section 11 — Method 6: ETS (Holt-Winters Exponential Smoothing)

### Why this method

ETS (Error, Trend, Seasonal) is the classical time series method for seasonal forecasting. It uses ALL quarters to simultaneously estimate the level, trend, and seasonal pattern. Unlike STL + linear trend, ETS adapts the weights automatically using maximum likelihood estimation.

This is supported by Hyndman et al. (2008) — "Forecasting with Exponential Smoothing: The State Space Approach" — and is the default recommendation in FPP3 for series with fewer than 100 observations and clear seasonality.

### Cell 11.1 — ETS Forecast Function

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def ets_forecast(history_df, target_qtr, target_year, seasonal_period=4):
    """
    Holt-Winters Exponential Smoothing with additive trend and additive seasonality.

    Uses the full quarterly series to estimate level, trend, and seasonal factors.
    Then forecasts the required number of steps ahead to reach the target quarter.
    """
    # Need at least 2 full cycles
    if len(history_df) < 8:
        return np.nan

    ts = history_df.sort_values(['year', 'qtr']).set_index('quarter_ts')['total_qty']

    # Determine steps ahead
    last_quarter = history_df.sort_values(['year', 'qtr']).iloc[-1]
    last_year, last_qtr = int(last_quarter['year']), int(last_quarter['qtr'])

    steps_ahead = (target_year - last_year) * 4 + (target_qtr - last_qtr)
    if steps_ahead <= 0:
        return np.nan

    try:
        # Try additive trend + additive seasonal first
        model = ExponentialSmoothing(
            ts,
            trend='add',
            seasonal='add',
            seasonal_periods=seasonal_period,
            damped_trend=True,  # Damped trend to avoid wild extrapolation
            initialization_method='estimated',
        ).fit(optimized=True)

        forecast = model.forecast(steps_ahead)
        return max(0, float(forecast.iloc[-1]))  # Return only the target step

    except Exception:
        try:
            # Fallback: additive trend, no seasonal (if seasonal fit fails)
            model = ExponentialSmoothing(
                ts,
                trend='add',
                seasonal=None,
                damped_trend=True,
                initialization_method='estimated',
            ).fit(optimized=True)
            forecast = model.forecast(steps_ahead)
            return max(0, float(forecast.iloc[-1]))
        except Exception:
            return np.nan


# Test
test_cat = quarterly_model[quarterly_model['Category'] == 'FOOTBALL']
print(f"ETS test (FOOTBALL, Q1 2027): {ets_forecast(test_cat, 1, 2027):,.0f}")
print(f"ETS test (FOOTBALL, Q2 2027): {ets_forecast(test_cat, 2, 2027):,.0f}")
print("Method defined: ets_forecast()")
```

### Cell 11.2 — ETS Fitted Components Visualisation

```python
cat_data = quarterly_model[quarterly_model['Category'] == 'FOOTBALL'].sort_values(['year', 'qtr'])
ts = cat_data.set_index('quarter_ts')['total_qty']

model = ExponentialSmoothing(
    ts, trend='add', seasonal='add', seasonal_periods=4,
    damped_trend=True, initialization_method='estimated'
).fit(optimized=True)

# Forecast 8 steps ahead (through Q2 2027)
fc = model.forecast(8)

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(ts.index, ts.values, 'ko-', label='Actual', markersize=8)
ax.plot(fc.index, fc.values, 'rs--', label='ETS Forecast', markersize=8)
ax.axvline(x=ts.index[-1], color='gray', linestyle=':', alpha=0.5, label='Forecast origin')
ax.set_title('ETS (Damped Holt-Winters) — FOOTBALL', fontsize=14, fontweight='bold')
ax.set_ylabel('Total Qty')
ax.legend()
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
plt.tight_layout()
plt.show()

print(f"Smoothing parameters: α={model.params['smoothing_level']:.3f}, "
      f"β={model.params['smoothing_trend']:.3f}, "
      f"γ={model.params['smoothing_seasonal']:.3f}, "
      f"φ={model.params['damping_trend']:.3f}")
```

---

## 5. Section 12 — Method 7: Proportion-Based (Annual Forecast × Q-share)

### Why this method

Instead of forecasting Q1 directly, this method:
1. Forecasts the **full-year 2027 annual demand** (using all historical annual totals — more data points, more stable estimate)
2. Computes each quarter's historical **share** of the annual total (e.g., Q1 = 28% of annual)
3. Q1 2027 forecast = Annual 2027 forecast × Q1 share percentage

This leverages more data for the annual trend (3 complete years vs 3 Q1-only points) and is a standard practice in retail planning. See Fildes & Petropoulos (2015) — "Simple versus complex selection rules for forecasting."

### Cell 12.1 — Proportion-Based Forecast Function

```python
def proportion_based_forecast(history_df, target_qtr, target_year):
    """
    Step 1: Compute annual totals for each complete year.
    Step 2: Forecast annual total for the target year using damped linear trend.
    Step 3: Compute average share of target quarter across complete years.
    Step 4: Forecast = annual forecast × quarter share.
    """
    # Only use complete years (4 quarters present)
    year_counts = history_df.groupby('year')['qtr'].nunique()
    complete_years = year_counts[year_counts == 4].index.tolist()

    if len(complete_years) < 2:
        return np.nan

    # Annual totals for complete years
    annual_totals = (
        history_df[history_df['year'].isin(complete_years)]
        .groupby('year')['total_qty']
        .sum()
        .sort_index()
    )

    # Forecast annual total: damped linear trend
    x = np.arange(len(annual_totals))
    slope, intercept = np.polyfit(x, annual_totals.values, 1)
    damping = 0.8  # Same damping philosophy as YoY method
    years_ahead = target_year - annual_totals.index[-1]
    forecast_annual = annual_totals.iloc[-1] + slope * damping * years_ahead

    # Quarter share: average proportion of target quarter across complete years
    q_shares = []
    for yr in complete_years:
        yr_data = history_df[history_df['year'] == yr]
        annual = yr_data['total_qty'].sum()
        q_val = yr_data[yr_data['qtr'] == target_qtr]['total_qty'].sum()
        if annual > 0:
            q_shares.append(q_val / annual)

    if len(q_shares) == 0:
        return np.nan

    avg_q_share = np.mean(q_shares)
    forecast = forecast_annual * avg_q_share

    return max(0, forecast)


# Test
test_cat = quarterly_model[quarterly_model['Category'] == 'FOOTBALL']
print(f"Proportion test (FOOTBALL, Q1 2027): {proportion_based_forecast(test_cat, 1, 2027):,.0f}")
print(f"Proportion test (FOOTBALL, Q2 2027): {proportion_based_forecast(test_cat, 2, 2027):,.0f}")
print("Method defined: proportion_based_forecast()")
```

### Cell 12.2 — Quarter Share Stability Check

```python
# This answers: "Is the proportion method safe? Is Q1's share stable across years?"
share_data = []
for cat in CORE_CATEGORIES:
    cat_data = quarterly_model[quarterly_model['Category'] == cat]
    year_counts = cat_data.groupby('year')['qtr'].nunique()
    complete_years = year_counts[year_counts == 4].index.tolist()

    for yr in complete_years:
        yr_data = cat_data[cat_data['year'] == yr]
        annual = yr_data['total_qty'].sum()
        for q in [1, 2, 3, 4]:
            q_val = yr_data[yr_data['qtr'] == q]['total_qty'].sum()
            share_data.append({
                'Category': cat, 'year': yr, 'qtr': q,
                'share': q_val / annual if annual > 0 else np.nan
            })

share_df = pd.DataFrame(share_data)

# Pivot: Category × Quarter → coefficient of variation of share
share_cv = (
    share_df.groupby(['Category', 'qtr'])['share']
    .agg(mean_share='mean', std_share='std')
)
share_cv['cv'] = (share_cv['std_share'] / share_cv['mean_share']).round(4)
share_cv['stable'] = share_cv['cv'] < 0.15  # <15% CV = reasonably stable

share_pivot = share_cv[['mean_share', 'cv', 'stable']].unstack('qtr')
print("Quarter Share Stability Analysis:")
print("(CV < 0.15 = stable share → proportion method is viable)")
print()
print(share_pivot.round(4))
```

---

## 6. Section 13 — Extended Backtest: All 7 Methods Head-to-Head

### Why re-run the backtest

The original backtest tested only the 4 original methods. Now we have 7 methods. They must all be evaluated on the EXACT same test points using the EXACT same data to make a fair comparison.

### Cell 13.1 — Extended Backtest

```python
# Update the methods dictionary with all 7 methods
extended_methods = {
    'seasonal_naive':     seasonal_naive,
    'snaive_drift':       seasonal_naive_with_drift,
    'historical_avg':     historical_average,
    'yoy_growth_d08':     lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=0.8),
    'yoy_growth_d05':     lambda h, tq, ty: yoy_growth_forecast(h, tq, ty, damping=0.5),
    'stl_extrapolation':  stl_forecast,
    'ets_damped':         ets_forecast,
    'proportion_based':   proportion_based_forecast,
}

# Run backtest on Q1 (same as before, but with more methods)
bt_extended_q1 = leave_one_year_out_backtest(quarterly_model, CORE_CATEGORIES, extended_methods)
print(f"Extended Q1 backtest: {len(bt_extended_q1)} rows")

# Also run backtest on Q2 (same logic, target_qtr=2)
# Need to modify the backtest function to accept target_qtr parameter
def leave_one_year_out_backtest_q(quarterly_df, categories, methods, target_qtr=1):
    """Same as original but with configurable target quarter."""
    results = []
    for cat in categories:
        cat_data = quarterly_df[quarterly_df['Category'] == cat].copy()
        q_years = sorted(cat_data[cat_data['qtr'] == target_qtr]['year'].unique())
        testable_years = q_years[1:]

        for ty in testable_years:
            actual_row = cat_data[(cat_data['qtr'] == target_qtr) & (cat_data['year'] == ty)]
            if len(actual_row) == 0:
                continue
            actual = float(actual_row['total_qty'].values[0])
            history = cat_data[cat_data['year'] < ty]

            prev_q_rows = history[history['qtr'] == target_qtr].sort_values('year')
            prev_q = float(prev_q_rows['total_qty'].iloc[-1]) if len(prev_q_rows) > 0 else np.nan

            for method_name, func in methods.items():
                try:
                    if method_name == 'historical_avg':
                        fc = func(history, target_qtr=target_qtr)
                    else:
                        fc = func(history, target_qtr=target_qtr, target_year=ty)
                except Exception:
                    fc = np.nan

                error = (fc - actual) if not np.isnan(fc) else np.nan
                ape = abs(error) / actual if (not np.isnan(error) and actual != 0) else np.nan

                dir_actual = 'up' if actual > prev_q else 'down'
                dir_forecast = 'up' if (not np.isnan(fc) and fc > prev_q) else 'down'

                results.append({
                    'Category': cat, 'target_year': ty, 'target_qtr': target_qtr,
                    'method': method_name,
                    'forecast': round(fc, 0) if not np.isnan(fc) else np.nan,
                    'actual': actual,
                    'error': round(error, 0) if not np.isnan(error) else np.nan,
                    'ape': round(ape, 4) if not np.isnan(ape) else np.nan,
                    'direction_actual': dir_actual,
                    'direction_forecast': dir_forecast,
                })
    return pd.DataFrame(results)


bt_q1 = leave_one_year_out_backtest_q(quarterly_model, CORE_CATEGORIES, extended_methods, target_qtr=1)
bt_q2 = leave_one_year_out_backtest_q(quarterly_model, CORE_CATEGORIES, extended_methods, target_qtr=2)

print(f"Q1 backtest: {len(bt_q1)} rows, {bt_q1['target_year'].nunique()} folds")
print(f"Q2 backtest: {len(bt_q2)} rows, {bt_q2['target_year'].nunique()} folds")
```

### Cell 13.2 — Extended Backtest Summary (Q1 and Q2)

```python
def summarise_backtest(bt_df, quarter_label):
    summary = (
        bt_df.groupby('method')
        .apply(lambda g: pd.Series({
            'WMAPE': round(g['error'].abs().sum() / g['actual'].sum() * 100, 2),
            'MAE': round(g['error'].abs().mean(), 0),
            'Mean_Bias': round(g['error'].mean(), 0),
            'Median_APE_%': round(g['ape'].median() * 100, 2),
            'Dir_Accuracy_%': round(
                (g['direction_actual'] == g['direction_forecast']).sum() / len(g) * 100, 1
            ),
            'N_tests': len(g),
        }))
        .sort_values('WMAPE')
    )
    print(f"\n{'='*70}")
    print(f"EXTENDED BACKTEST — {quarter_label}")
    print(f"{'='*70}")
    return summary

bt_q1_summary = summarise_backtest(bt_q1, 'Q1 (Leave-One-Year-Out)')
print(bt_q1_summary)

bt_q2_summary = summarise_backtest(bt_q2, 'Q2 (Leave-One-Year-Out)')
print(bt_q2_summary)
```

### Cell 13.3 — FVA for All Methods (Q1 and Q2)

```python
for label, summary in [('Q1', bt_q1_summary), ('Q2', bt_q2_summary)]:
    snaive_wmape = summary.loc['seasonal_naive', 'WMAPE']
    fva = summary[['WMAPE']].copy()
    fva['FVA_pp'] = (snaive_wmape - fva['WMAPE']).round(2)
    fva['FVA_%'] = ((snaive_wmape - fva['WMAPE']) / snaive_wmape * 100).round(2)
    fva['beats_naive'] = fva['FVA_pp'] > 0
    print(f"\n{label} — FVA vs Seasonal Naive (WMAPE {snaive_wmape:.2f}%):")
    print(fva)
```

### Cell 13.4 — Per-Category Best Method Selection

```python
# For each category, which method works best? Different categories may need different methods.
for label, bt_df in [('Q1', bt_q1), ('Q2', bt_q2)]:
    print(f"\n{'='*70}")
    print(f"PER-CATEGORY BEST METHOD — {label}")
    print(f"{'='*70}")

    for cat in CORE_CATEGORIES:
        cat_results = bt_df[bt_df['Category'] == cat]
        cat_summary = (
            cat_results.groupby('method')
            .apply(lambda g: pd.Series({
                'WMAPE': round(g['error'].abs().sum() / g['actual'].sum() * 100, 2),
                'Bias': round(g['error'].mean(), 0),
            }))
            .sort_values('WMAPE')
        )
        best = cat_summary.index[0]
        best_wmape = cat_summary.iloc[0]['WMAPE']
        print(f"  {cat:12s} → {best:20s} (WMAPE: {best_wmape:.1f}%)")
```

---

## 7. Section 14 — Q2 2027 Forecast (All Methods)

### Cell 14.1 — Generate Q1 and Q2 2027 Forecasts

```python
# Use the best method per quarter from backtest results
# But also generate all methods for comparison

all_forecasts = []

for target_qtr, target_label in [(1, 'Q1'), (2, 'Q2')]:
    for cat in CORE_CATEGORIES:
        cat_data = quarterly_model[quarterly_model['Category'] == cat]

        for method_name, func in extended_methods.items():
            try:
                if method_name == 'historical_avg':
                    fc = func(cat_data, target_qtr=target_qtr)
                else:
                    fc = func(cat_data, target_qtr=target_qtr, target_year=2027)
            except Exception:
                fc = np.nan

            all_forecasts.append({
                'Category': cat,
                'target_quarter': f'{target_label}_2027',
                'method': method_name,
                'forecast': round(fc, 0) if not np.isnan(fc) else np.nan,
            })

all_fc_df = pd.DataFrame(all_forecasts)

# Pivot for easy comparison
for tq in ['Q1_2027', 'Q2_2027']:
    print(f"\n{'='*70}")
    print(f"ALL METHOD FORECASTS — {tq}")
    print(f"{'='*70}")
    pivot = all_fc_df[all_fc_df['target_quarter'] == tq].pivot_table(
        index='Category', columns='method', values='forecast'
    )
    print(pivot.round(0).astype(int).to_string())
```

### Cell 14.2 — Select Best Method and Build Final Forecast Table

```python
# Method selection logic:
# 1. Use backtest winner for each quarter
# 2. If winner is within 2pp of seasonal naive, use seasonal naive (simpler)
# 3. If no method beats naive, use naive

def select_best_method(bt_summary, snaive_threshold_pp=2.0):
    snaive_wmape = bt_summary.loc['seasonal_naive', 'WMAPE']
    best_method = bt_summary.index[0]
    best_wmape = bt_summary.iloc[0]['WMAPE']

    fva = snaive_wmape - best_wmape
    if fva < snaive_threshold_pp:
        return 'seasonal_naive', snaive_wmape, 0
    return best_method, best_wmape, fva

best_q1_method, best_q1_wmape, q1_fva = select_best_method(bt_q1_summary)
best_q2_method, best_q2_wmape, q2_fva = select_best_method(bt_q2_summary)

print(f"Q1 best method: {best_q1_method} (WMAPE: {best_q1_wmape:.2f}%, FVA: {q1_fva:+.2f}pp)")
print(f"Q2 best method: {best_q2_method} (WMAPE: {best_q2_wmape:.2f}%, FVA: {q2_fva:+.2f}pp)")

# Build final forecast using selected methods
# (include CI from historical same-quarter variance)
final_output = []

for target_qtr, target_label, best_method in [(1, 'Q1', best_q1_method), (2, 'Q2', best_q2_method)]:
    for cat in CORE_CATEGORIES:
        cat_data = quarterly_model[quarterly_model['Category'] == cat]

        # Get forecast from best method
        method_func = extended_methods[best_method]
        try:
            if best_method == 'historical_avg':
                fc = method_func(cat_data, target_qtr=target_qtr)
            else:
                fc = method_func(cat_data, target_qtr=target_qtr, target_year=2027)
        except Exception:
            fc = np.nan

        # Confidence interval from historical same-quarter variance
        q_history = cat_data[cat_data['qtr'] == target_qtr]['total_qty']
        q_std = q_history.std()
        q_cv = q_std / q_history.mean() if q_history.mean() > 0 else np.nan

        lower_90 = max(0, fc - 1.65 * q_std) if not np.isnan(fc) else np.nan
        upper_90 = fc + 1.65 * q_std if not np.isnan(fc) else np.nan

        confidence = 'High' if q_cv < 0.10 else ('Medium' if q_cv < 0.20 else 'Low')

        # Latest actual for this quarter
        latest_row = cat_data[cat_data['qtr'] == target_qtr].sort_values('year').iloc[-1]

        final_output.append({
            'Category': cat,
            'Target': f'{target_label}_2027',
            'Method': best_method,
            f'{target_label}_{int(latest_row["year"])}_Actual': int(latest_row['total_qty']),
            'Forecast': int(round(fc)) if not np.isnan(fc) else None,
            'Lower_90': int(round(lower_90)) if not np.isnan(lower_90) else None,
            'Upper_90': int(round(upper_90)) if not np.isnan(upper_90) else None,
            'CV': round(float(q_cv), 3) if not np.isnan(q_cv) else None,
            'Confidence': confidence,
        })

final_fc_df = pd.DataFrame(final_output)
print("\nFINAL FORECASTS — Q1 & Q2 2027:")
final_fc_df
```

---

## 8. Section 15 — Top-Down Disaggregation: Category → Outlet × Category

### Why top-down

The client needs Outlet × Category quantities for procurement. But at the outlet level, individual series have too few data points and too much noise for reliable direct forecasting. Top-down disaggregation produces outlet-level numbers while keeping the forecasting at the more reliable category level.

Reference: Hyndman et al. (2011) — "Optimal combination forecasts for hierarchical time series"; Gross & Sohl (1990) — top-down outperforms bottom-up when lower-level data is noisy.

### Cell 15.1 — Compute Outlet Proportions

```python
# Compute each outlet's historical share of category demand
# Use the most recent 4 complete quarters for the proportion (recency-weighted)

# First, reload outlet-level data (we aggregated it away earlier)
# We need weekly data at Outlet × Category level, aggregated to quarterly
outlet_quarterly = (
    df.groupby(['Outlet', 'Category', 'quarter'])['sales_qty']
    .sum()
    .reset_index()
    .rename(columns={'sales_qty': 'total_qty'})
)
outlet_quarterly['year'] = outlet_quarterly['quarter'].dt.year
outlet_quarterly['qtr'] = outlet_quarterly['quarter'].dt.quarter

# Exclude incomplete Q1 2026
outlet_quarterly_clean = outlet_quarterly[
    outlet_quarterly['quarter'] != pd.Period('2026Q1', freq='Q')
].copy()

# Use last 4 complete quarters for proportions (most recent behavior)
latest_quarters = sorted(outlet_quarterly_clean['quarter'].unique())[-4:]
recent_outlet = outlet_quarterly_clean[
    outlet_quarterly_clean['quarter'].isin(latest_quarters)
]

# Compute proportions: outlet share of category total
outlet_totals = recent_outlet.groupby(['Outlet', 'Category'])['total_qty'].sum().reset_index()
category_totals = recent_outlet.groupby('Category')['total_qty'].sum().reset_index()
category_totals = category_totals.rename(columns={'total_qty': 'category_total'})

outlet_props = outlet_totals.merge(category_totals, on='Category')
outlet_props['proportion'] = outlet_props['total_qty'] / outlet_props['category_total']

print(f"Outlet proportions computed: {len(outlet_props)} outlet-category pairs")
print(f"Based on quarters: {[str(q) for q in latest_quarters]}")
print(f"\nSample proportions (FOOTBALL, top 5 outlets):")
sample = (
    outlet_props[outlet_props['Category'] == 'FOOTBALL']
    .sort_values('proportion', ascending=False)
    .head(5)
)
print(sample[['Outlet', 'Category', 'total_qty', 'proportion']].to_string(index=False))

# Verify proportions sum to 1.0 per category
prop_check = outlet_props.groupby('Category')['proportion'].sum()
print(f"\nProportion sums per category (should be ~1.0):")
print(prop_check.round(4))
```

### Cell 15.2 — Disaggregate Category Forecast to Outlet × Category

```python
# Merge category-level forecast with outlet proportions
disagg_rows = []

for _, fc_row in final_fc_df.iterrows():
    cat = fc_row['Category']
    target = fc_row['Target']
    cat_forecast = fc_row['Forecast']
    cat_lower = fc_row['Lower_90']
    cat_upper = fc_row['Upper_90']

    if cat_forecast is None:
        continue

    cat_outlets = outlet_props[outlet_props['Category'] == cat]

    for _, outlet_row in cat_outlets.iterrows():
        prop = outlet_row['proportion']
        disagg_rows.append({
            'Outlet': outlet_row['Outlet'],
            'Category': cat,
            'Target': target,
            'Category_Forecast': cat_forecast,
            'Outlet_Proportion': round(prop, 4),
            'Outlet_Forecast': int(round(cat_forecast * prop)),
            'Outlet_Lower_90': int(round(cat_lower * prop)) if cat_lower else None,
            'Outlet_Upper_90': int(round(cat_upper * prop)) if cat_upper else None,
            'Confidence': fc_row['Confidence'],
        })

disagg_df = pd.DataFrame(disagg_rows)
print(f"Disaggregated forecast: {len(disagg_df)} rows")
print(f"  Outlets: {disagg_df['Outlet'].nunique()}")
print(f"  Categories: {disagg_df['Category'].nunique()}")
print(f"  Targets: {disagg_df['Target'].unique()}")

# Validation: disaggregated totals should match category forecast
validation = (
    disagg_df.groupby(['Category', 'Target'])['Outlet_Forecast']
    .sum()
    .reset_index()
    .merge(final_fc_df[['Category', 'Target', 'Forecast']], on=['Category', 'Target'])
)
validation['diff'] = abs(validation['Outlet_Forecast'] - validation['Forecast'])
print(f"\nValidation — max rounding error: {validation['diff'].max()} units")
print(validation)
```

### Cell 15.3 — Flag Low-Volume Outlets

```python
# Outlets with very small proportions (<1% of category) should be flagged
# Their individual forecasts are essentially noise

disagg_df['low_volume_flag'] = disagg_df['Outlet_Proportion'] < 0.01
n_flagged = disagg_df['low_volume_flag'].sum()
print(f"Low-volume outlet-category pairs (<1% share): {n_flagged} of {len(disagg_df)}")
print(f"These have forecast quantities < {int(disagg_df[disagg_df['low_volume_flag']]['Outlet_Forecast'].quantile(0.9))} units")
print("→ Recommend using minimum order quantity rules for these, not the forecast.")
```

---

## 9. Section 16 — Final Stakeholder Output

### Cell 16.1 — Export Category-Level Forecast

```python
OUTPUT_DIR = PROJECT_ROOT / 'output' / 'quarterly_planning'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Category-level output
cat_output = final_fc_df.copy()
cat_path = OUTPUT_DIR / 'q1_q2_2027_category_forecast.csv'
cat_output.to_csv(cat_path, index=False)
print(f"✓ Saved: {cat_path}")
cat_output
```

### Cell 16.2 — Export Outlet × Category Forecast

```python
# Outlet-level output (for procurement)
outlet_path = OUTPUT_DIR / 'q1_q2_2027_outlet_category_forecast.csv'
disagg_df.to_csv(outlet_path, index=False)
print(f"✓ Saved: {outlet_path}")
print(f"  Rows: {len(disagg_df)}")
print(f"  Columns: {list(disagg_df.columns)}")
```

### Cell 16.3 — Sensitivity Check: Version A vs Version B (Pro-Rated Q1 2026)

```python
# Run the best method on BOTH datasets to check if Q1 2026 treatment matters
print("SENSITIVITY CHECK: Does Q1 2026 treatment change the forecast?")
print("="*65)

for target_qtr, label in [(1, 'Q1'), (2, 'Q2')]:
    print(f"\n{label} 2027:")
    print(f"{'Category':12s} {'Excl Q1_26':>12s} {'ProRate Q1_26':>14s} {'Diff %':>8s}")

    for cat in CORE_CATEGORIES:
        # Version A (excluding Q1 2026)
        cat_a = quarterly_model[quarterly_model['Category'] == cat]
        # Version B (pro-rated Q1 2026)
        cat_b = quarterly_prorated[quarterly_prorated['Category'] == cat]

        method_func = extended_methods[best_q1_method if target_qtr == 1 else best_q2_method]

        try:
            if (best_q1_method if target_qtr == 1 else best_q2_method) == 'historical_avg':
                fc_a = method_func(cat_a, target_qtr=target_qtr)
                fc_b = method_func(cat_b, target_qtr=target_qtr)
            else:
                fc_a = method_func(cat_a, target_qtr=target_qtr, target_year=2027)
                fc_b = method_func(cat_b, target_qtr=target_qtr, target_year=2027)
        except Exception:
            fc_a = fc_b = np.nan

        diff_pct = abs(fc_a - fc_b) / fc_a * 100 if fc_a > 0 else np.nan
        flag = ' ⚠️' if diff_pct > 10 else ''
        print(f"  {cat:12s} {fc_a:12,.0f} {fc_b:14,.0f} {diff_pct:7.1f}%{flag}")

print("\n⚠️ = >10% difference → Q1 2026 treatment materially affects forecast")
print("If many categories show ⚠️, the pro-rated version should be reviewed manually.")
```

---

## 10. Section 17 — Conclusion & Method Selection

### Cell 17.1 — Final Decision Framework

```python
print("MODEL SELECTION DECISION — EXTENDED EXPERIMENT")
print("=" * 65)
print(f"\nQ1 2027:")
print(f"  Best method:        {best_q1_method}")
print(f"  Backtest WMAPE:     {best_q1_wmape:.2f}%")
print(f"  FVA vs Naive:       {q1_fva:+.2f} pp")
print(f"\nQ2 2027:")
print(f"  Best method:        {best_q2_method}")
print(f"  Backtest WMAPE:     {best_q2_wmape:.2f}%")
print(f"  FVA vs Naive:       {q2_fva:+.2f} pp")
print(f"\nDisaggregation:")
print(f"  Method:             Top-down (category forecast × outlet proportion)")
print(f"  Outlet-category pairs: {len(disagg_df)}")
print(f"  Low-volume flags:   {disagg_df['low_volume_flag'].sum()}")
print(f"\nKey caveats:")
print(f"  1. Q1 2026 data is incomplete — excluded from primary forecast")
print(f"  2. Forecast horizon: 6 months (Q1) / 9 months (Q2) — PLANNING-GRADE only")
print(f"  3. Low-volume outlet-category pairs should use minimum order rules")
print(f"  4. Revisit with weekly model in Dec 2026 for final Q1 replenishment")
print(f"  5. Revisit with weekly model in Mar 2027 for final Q2 replenishment")
print("=" * 65)
```

---

## Appendix — Dependencies to Install

The new methods require `statsmodels` (for STL and Holt-Winters). This should already be in your environment but verify:

```python
# At the top of the notebook, add:
import statsmodels
print(f"statsmodels version: {statsmodels.__version__}")
# Requires >= 0.13 for STL
```

---

## Appendix — Literature References

| Method | Reference | Key Finding |
|--------|-----------|-------------|
| STL Decomposition | Cleveland et al. (1990), "STL: A Seasonal-Trend Decomposition Procedure Based on Loess" | Robust decomposition handles outliers; standard for extracting trend from seasonal data |
| Holt-Winters / ETS | Hyndman et al. (2008), "Forecasting with Exponential Smoothing" | State-space framework; damped trend recommended for short series |
| Damped Trend | Gardner & McKenzie (1985), "Forecasting Trends in Time Series" | Damped trends consistently beat undamped in M-competitions |
| Simple vs Complex | M4 Competition, Makridakis et al. (2018) | Simple methods competitive with ML on short individual series |
| Top-Down Disaggregation | Gross & Sohl (1990); Hyndman et al. (2011) | Top-down outperforms bottom-up when lower-level data is noisy |
| Proportion-Based | Fildes & Petropoulos (2015) | Simple allocation rules are robust for retail planning |
| Leave-One-Out CV | Bergmeir, Hyndman & Koo (2018) | Valid for stationary/trend-stationary series with limited data |
| FVA Framework | Gilliland (2010), "The Business Forecasting Deal" | Every forecasting step must prove it adds value over a simpler alternative |

---

## Checklist for Copilot Agent

- [ ] Q1 2026 truncation diagnosed and handled (Section 0)
- [ ] STL method defined and tested (Section 10)
- [ ] ETS method defined and tested (Section 11)
- [ ] Proportion method defined and tested (Section 12)
- [ ] Quarter share stability verified (Cell 12.2)
- [ ] Extended backtest run for Q1 AND Q2 with all 7+ methods (Section 13)
- [ ] FVA computed for all methods vs seasonal naive (Cell 13.3)
- [ ] Per-category best method identified (Cell 13.4)
- [ ] Q1 and Q2 2027 forecasts generated with CI (Section 14)
- [ ] Outlet proportions computed from recent 4 quarters (Cell 15.1)
- [ ] Disaggregation validation: outlet sums ≈ category totals (Cell 15.2)
- [ ] Low-volume outlets flagged (Cell 15.3)
- [ ] Sensitivity check: Version A vs Version B run (Cell 16.3)
- [ ] Category-level CSV exported (Cell 16.1)
- [ ] Outlet × Category CSV exported (Cell 16.2)
- [ ] Final decision framework printed with all metrics (Cell 17.1)
