# Al-Ikhsan Demand Forecasting — Production ML Pipeline Plan

> **Project**: Al-Ikhsan Sports — Weekly Category-Level Demand Forecasting  
> **Author**: Tan Jun Jie | Data Science & ML Engineering Lead  
> **Date**: 29 March 2026  
> **Version**: 2.0  
> **Status**: Updated — Post Stage 2 Feature Study Results

---

## Executive Summary

This document defines the end-to-end machine learning pipeline for demand forecasting at Al-Ikhsan Sports. The pipeline ingests 2–3 years of historical weekly sales data, engineers temporal and contextual features, trains gradient-boosted tree models, and produces recursive 26-week-ahead forecasts at the **Category level**. Forecasts are then disaggregated to individual SKUs — including new launches with no sales history — to inform inventory replenishment and purchase order decisions.

**Pipeline summary at a glance:**

| Aspect | Decision |
|--------|----------|
| **Aggregation** | Weekly × Category |
| **Target** | `Sales Qty` (weekly unit sales) |
| **Primary model** | LightGBM (gradient-boosted trees) |
| **Feature count** | ~20 (validated: demand lags, rolling stats, derived, calendar/holiday, marketing, category ID) |
| **Forecast horizon** | 26 weeks (recursive one-step-ahead) |
| **Validation** | Walk-forward cross-validation (3 folds) + 13-week hold-out |
| **Tuning** | Bayesian optimisation (Optuna, 100 trials) |
| **Primary metric** | WMAPE (volume-weighted mean absolute percentage error) |
| **SKU allocation** | Historical contribution ratios + rule-based analogue matching for new SKUs |

---

## Table of Contents

1. [Stage 0 — Data Dictionary](#stage-0--data-dictionary)  
2. [Stage 1 — Data Exploration & Profiling](#stage-1--data-exploration--profiling)  
3. [Stage 2 — Feature Study & Selection](#stage-2--feature-study--selection)  
4. [Stage 3 — Feature Engineering](#stage-3--feature-engineering)  
5. [Stage 4 — Data Splitting (Time-Series Aware)](#stage-4--data-splitting-time-series-aware)  
6. [Stage 5 — Model Training](#stage-5--model-training)  
7. [Stage 6 — Hyperparameter Tuning](#stage-6--hyperparameter-tuning)  
8. [Stage 7 — Evaluation Metrics & Model Assessment](#stage-7--evaluation-metrics--model-assessment)  
9. [Stage 8 — Recursive Multi-Horizon Forecasting](#stage-8--recursive-multi-horizon-forecasting)  
10. [Stage 9 — New SKU Allocation & Order Translation](#stage-9--new-sku-allocation--order-translation)  
11. [Stage 10 — Production Deployment Readiness](#stage-10--production-deployment-readiness)  
12. [Appendix A — Key Architectural Decisions](#appendix-a--key-architectural-decisions)  
13. [Appendix B — Risk Register & Mitigations](#appendix-b--risk-register--mitigations)  
14. [Appendix C — Further Considerations](#appendix-c--further-considerations)

---

## Stage 0 — Data Dictionary

### Objective

Produce a single-source-of-truth data dictionary documenting every raw dataset, its columns, data types, granularity, date coverage, quality notes, and role in the pipeline. The output will be persisted as `data_dictionary.md`.

### Thought Process

Before any modelling work, the team must have an unambiguous understanding of what data is available, how tables relate, and where quality risks exist. A formal data dictionary prevents miscommunication between data engineers, scientists, and business stakeholders. It also serves as the contract for any upstream data changes.

### Steps

1. **Profile each CSV** in `dataset/v2/` — capture column names, dtypes, row counts, null percentages, unique-value counts, min/max dates, and value distributions for key fields.
2. **Document table relationships** — define primary and foreign keys across datasets (e.g. `Skuerp` joins SALES ↔ SKUERP_MASTER ↔ GTI ↔ GTO ↔ RECEIVING; `Outlet` joins SALES ↔ OUTLET_MASTER ↔ STOCK_LOCK).
3. **Classify each dataset by role** — Primary, Supplementary, or External.
4. **Flag known quality issues** per dataset.
5. **Output** the structured data dictionary to `data_dictionary.md`.

### Dataset Inventory

#### Core Datasets (Used in Production Model)

| # | File | Grain | Records | Role | Key Columns |
|---|------|-------|---------|------|-------------|
| 1 | `POC_AI_SALES_ANALYSIS.csv` | Daily × Outlet × SKU | ~574K rows | **Primary** — target source | `Outlet`, `Skuerp`, `Sales Date`, `Sales Qty`, `Sales Amount`, `Gross Amount` |
| 2 | `POC_AI_SKUERP_MASTER.csv` | Static (1 per SKU–size) | ~150–200 SKUs | **Primary** — product attributes | `Skuerp`, `SKU`, `Size`, `Descr`, `Division`, `Brand`, `Category`, `Subcate`, `Gender`, `Color`, `Product Life Cycle`, `Inventory Type`, `Unit Retail` |
| 3 | `POC_AI_OUTLET_MASTER.csv` | Static (1 per outlet) | ~70–90 outlets | **Supplementary** — store metadata | `Outlet`, `Outlet Name`, `Kluster`, `Region`, `State`, `Shop Category`, `Property Type`, `Status`, `Store Banner`, `Area SQFT` |

#### Supplementary Datasets (Evaluated; Selectively Used)

| # | File | Grain | Role | Key Columns | Status |
|---|------|-------|------|-------------|--------|
| 4 | `POC_AI_RECEIVING_ANALYSIS.csv` | Daily × Outlet × SKU × PO | Inbound inventory | `Outlet`, `Skuerp`, `PO Number`, `PO Create Date`, `Rcv Date`, `Rcv Qty`, `Rcv Amount` | **Excluded** — weak causal signal |
| 5 | `POC_AI_CS_ANALYSIS.csv` | Monthly × Outlet × SKU | Stock snapshots | `Outlet`, `Skuerp`, `Date`, `CS Qty` | **Limited** — monthly grain misaligned |
| 6 | `POC_AI_GTI_ANALYSIS.csv` | Daily × Outlet × SKU | Goods-to-inventory | `Outlet`, `Skuerp`, `GTI Date`, `GTI Qty` | **Excluded** — low coverage, MI=0.045 |
| 7 | `POC_AI_GTO_ANALYSIS.csv` | Daily × Outlet × SKU | Goods-to-order (audited) | `Outlet`, `Skuerp`, `GTO Date`, `GTO Qty` | **Exploratory** — not yet validated |
| 8 | `POC_AI_STOCK_LOCK.csv` | Static (1 per outlet) | Shelf-space capacity | `Outlet Code`, `FTW`, `APP`, `EQT`, `Grand Total` | **Excluded** — confounder (+4.71% MAE) |
| 9 | `OUTLET STOCK LOCK BY DIV.csv` | Static | Alt capacity format | Similar to #8 | **Redundant** with #8 |

#### External Data Sources

| Source | Type | Features Derived | Integration |
|--------|------|------------------|-------------|
| Malaysian Public Holidays | `holidays` Python library | `is_holiday_week`, `holiday_count`, `is_hari_raya`, `is_cny` | Automated |
| School Calendar (MOE Malaysia) | Manual term dates | `is_school_holiday`, `is_back_to_school` | Semi-automated (annual update) |
| Al-Ikhsan Marketing Calendar | Internal Excel file | `n_promos_active`, `max_discount_pct`, promo mechanic flags | Manual ingestion, weekly granularity |
| Google Trends | `pytrends` API | Category-level search interest index | Optional — graceful fallback if unavailable |

### Known Data Quality Issues

| Issue | Severity | Dataset | Resolution |
|-------|----------|---------|------------|
| Encoding corruption (extra commas in `Descr`) | HIGH | SKUERP_MASTER | Custom `on_bad_lines` handler + multi-encoding retry (utf-8 → utf-16 → latin1 → cp1252) — **implemented** |
| Zero sales ambiguity (stockout vs. zero demand) | MEDIUM | SALES | Multi-signal stockout detection (Signals B, C, D) — **in progress** |
| Monthly grain misalignment | MEDIUM | CS_ANALYSIS | Forward-fill to weekly; acknowledged as approximate |
| Sparse GTI/GTO coverage | MEDIUM | GTI/GTO | Excluded from production features |
| Marketing calendar maintenance | LOW | External | Requires manual annual update |

### Entity Relationship Diagram (Logical)

```
POC_AI_SALES_ANALYSIS
  ├── Skuerp ──→ POC_AI_SKUERP_MASTER.Skuerp
  ├── Outlet ──→ POC_AI_OUTLET_MASTER.Outlet
  ├── Outlet ──→ POC_AI_STOCK_LOCK.Outlet Code
  └── (Skuerp, Outlet) ──→ POC_AI_RECEIVING_ANALYSIS.(Skuerp, Outlet)
                          ──→ POC_AI_CS_ANALYSIS.(Skuerp, Outlet)
                          ──→ POC_AI_GTI_ANALYSIS.(Skuerp, Outlet)
                          ──→ POC_AI_GTO_ANALYSIS.(Skuerp, Outlet)

alikhsan_marketing_features_weekly.csv
  └── week_start ──→ (joins to aggregated weekly time-series)
```

---

## Stage 1 — Data Exploration & Profiling

### Objective

Systematically profile every data source to understand distributions, anomalies, coverage gaps, and temporal dynamics **before** any feature engineering begins.

### Thought Process

Exploratory data analysis (EDA) is not an optional step — it is the foundation that determines whether downstream modelling assumptions hold. For time-series forecasting specifically, we must characterise: (a) the temporal dynamics of the target variable (trend, seasonality, stationarity), (b) the completeness and alignment of auxiliary datasets, and (c) whether zero-sales periods reflect genuine zero demand or stockouts. Skipping or under-investing in EDA leads to silent model failures that are expensive to diagnose post-deployment.

### Steps

#### 1.1 Univariate Profiling per Dataset

For each dataset:

- **Numeric columns**: compute distribution statistics (mean, median, std, skewness, kurtosis), detect outliers via IQR method and z-score, measure null rate and zero-inflation rate.
- **Categorical columns**: compute cardinality, frequency distribution, identify rare labels (<1% prevalence).
- **Date columns**: determine min/max range, detect gaps (missing weeks or months), verify temporal granularity.
- **Tooling**: `ydata-profiling` (formerly pandas-profiling) for automated HTML reports, supplemented with custom scripts for domain-specific checks.

#### 1.2 Temporal Dynamics Analysis

- Plot weekly sales aggregates segmented by Division (FTW / APP / EQT), by Subcategory, and by Brand.
- Annotate visible patterns: **trend** (long-term growth or decline), **seasonality** (week-of-year, Ramadan, Raya, CNY, school holidays, back-to-school spikes), **structural breaks** (COVID recovery, store openings/closures, new brand launches).
- Compute stationarity tests: **Augmented Dickey-Fuller (ADF)** test per aggregation group. If non-stationary, document whether differencing is required or whether lag features implicitly handle non-stationarity.
- Plot **autocorrelation (ACF)** and **partial autocorrelation (PACF)** for the top-5 aggregation groups by volume — this validates the lag structure (e.g. significant partial autocorrelation at lags 1, 4, 13, 26 supports the planned lag feature set).

#### 1.3 Cross-Dataset Coverage Audit

- **Join completeness**: What percentage of SALES SKUs exist in SKUERP_MASTER? What percentage of SALES outlets exist in OUTLET_MASTER? Flag orphan records.
- **Temporal alignment**: GTI/GTO are daily, CS is monthly, SALES are daily → document the merge strategy for each (weekly aggregation, forward-fill, or exclusion).
- **Coverage matrix**: For each SKU–Outlet pair, compute the fraction of weeks with at least one record in each supplementary dataset. Quantify how many training rows would gain a stock signal vs. receiving NaN.

#### 1.4 Stockout vs. Zero-Demand Decomposition

This is a **critical data integrity step**. Without it, the model learns that sales = 0 means demand = 0, which is false during stockouts.

Apply the multi-signal stockout detection framework (already prototyped in `notebooks/stockout_detection.py`):

| Signal | Method | Configuration |
|--------|--------|---------------|
| **B** | Zero sales when 7-day rolling avg ≥ 0.15 | Captures demand suppression |
| **C** | Consecutive zero-days exceeding 2× median inter-purchase gap (per SKU) | Velocity-adaptive threshold |
| **D** | Post-replenishment spike (>2× prior 7-day avg after goods received) | Infers prior stockout from recovery pattern |

Output columns: `stockout_flag` (binary 0/1), `stockout_signal_source` (e.g. "B,C").

#### 1.5 Demand Pattern Classification

Classify each aggregation group into one of four demand patterns using the **ADI-CV² framework** (Syntetos & Boylan, 2005):

| Pattern | ADI (avg demand interval) | CV² (squared coefficient of variation) | Implication |
|---------|---------------------------|----------------------------------------|-------------|
| **Smooth** | < 1.32 | < 0.49 | Standard regression (primary model) |
| **Erratic** | < 1.32 | ≥ 0.49 | Regression with high-variance awareness |
| **Intermittent** | ≥ 1.32 | < 0.49 | Consider Croston's method or two-stage model |
| **Lumpy** | ≥ 1.32 | ≥ 0.49 | Hardest to forecast; flag to stakeholders |

This classification informs model strategy and sets realistic accuracy expectations per segment.

### Outputs

| Deliverable | Format | Purpose |
|-------------|--------|---------|
| Profiling report per dataset | HTML | Automated EDA summary |
| Temporal dynamics plots | PNG / interactive HTML | Seasonal decomposition, ACF/PACF |
| Coverage audit matrix | CSV + summary table | Join completeness by dataset pair |
| Stockout-flagged dataset | `output/sales_with_stockout_flags.csv` | Cleaned target variable |
| Demand pattern classification | CSV (one row per agg group) | Inform model strategy per segment |

### References

- Existing work: `notebooks/data_exploration.ipynb`, `notebooks/feature_exporation.ipynb`
- Stockout detection: `notebooks/stockout_detection.py`

---

## Stage 2 — Feature Study & Selection

### Objective

Systematically evaluate candidate features using statistical and model-based importance methods, then select the optimal feature set that maximises predictive power while minimising noise and overfitting.

### Thought Process

The pipeline operates at **weekly × Category** aggregation. At this level, individual SKU attributes (Subcate, Brand, Gender, Division) are lost during aggregation — the forecasting unit is Category per week. This fundamentally changes which features carry signal: category-level aggregation **smooths** the demand series, producing stronger seasonal patterns, fewer zero-demand periods, and a higher signal-to-noise ratio. Consequently, lag/rolling features become more reliable, calendar/holiday features gain relative importance, and product attribute features are not applicable.

The Stage 2 feature study evaluated 55 candidate features across 8 families using a rigorous four-method importance framework (Pearson, MI, Tree-based, Permutation), multicollinearity assessment (VIF + correlation matrix), ablation analysis, and leakage audit.

### Results Summary (Completed)

#### Feature Importance — Four-Method Consensus

| Rank | Feature | Avg Pctile | Family |
|------|---------|-----------|--------|
| 1 | `lag_1` | 1.000 | Lag |
| 2 | `rolling_median_13w` | 0.929 | Rolling Stats |
| 3 | `rolling_median_8w` | 0.919 | Rolling Stats |
| 4 | `rolling_median_4w` | 0.863 | Rolling Stats |
| 5 | `rolling_mean_4w` | 0.858 | Rolling Stats |
| 6 | `lag_8` | 0.856 | Lag |
| 7 | `lag_2` | 0.842 | Lag |
| 8 | `rolling_mean_8w` | 0.825 | Rolling Stats |
| 9 | `lag_13` | 0.798 | Lag |
| 10 | `lag_4` | 0.793 | Lag |

**Key finding**: Lag and rolling features dominate the top-10. This is expected at category level — the smoother aggregated signal makes autoregressive features highly predictive.

#### Multicollinearity Assessment

- **57 high-correlation pairs** (|r| > 0.85) detected, primarily among lag/rolling features (predictable — lag_1, lag_2, rolling_mean_4w all track the same underlying demand signal)
- **18 features with VIF > 10**: rolling means, medians, and lags are heavily collinear with each other
- The automated collinearity filter dropped 14 features including most lags and rolling stats

**Data Scientist Note — Collinearity Interpretation**: The high VIF/correlation among lag and rolling features is **structurally expected** and does not indicate a data problem. These features are all derived from the same autoregressive process. For tree-based models (GBM/LightGBM), multicollinearity is **not harmful** — the model will internally select the best split feature at each node. However, it does inflate the apparent feature count and can distort permutation importance. Rather than mechanically dropping all correlated features, we retain a **representative subset** from each correlated cluster.

#### Leakage Audit

| Risk Level | Count | Notes |
|------------|-------|-------|
| GREEN | 31 | Safe — properly shifted or static |
| YELLOW | 7 | Marketing features (conditionally safe — promos scheduled ahead), `pct_change_1w`, `demand_slope_8w` (target-derived with shift) |
| RED | 17 | Flagged for review — primarily marketing features from CSV merge that need manual verification |

#### Ablation Analysis

Forward-additive test confirmed:
- **Lag features** form the indispensable baseline
- **Rolling stats** add marginal improvement (some redundancy with lags)
- **Calendar/Holiday features** provide meaningful seasonal signal at category level
- **Marketing features** conditionally helpful (depends on data quality)
- **Category ID** adds minimal value (few categories, tree can learn this implicitly)

### Final Feature Recommendation

Based on the combined evidence from importance ranking, multicollinearity analysis, ablation testing, and leakage audit, the recommended feature set for model training is:

#### Tier 1 — Must-Have (Always Include)

| Feature | Family | Justification |
|---------|--------|---------------|
| `lag_1` | Lag | Highest consensus rank (1.0 pctile); strongest single predictor — last week's demand is the best estimate of next week's |
| `lag_2` | Lag | Captures fortnightly pattern; second-order autoregressive signal |
| `lag_4` | Lag | Monthly demand cycle — critical for promotions that run monthly |
| `rolling_mean_4w` | Rolling Stats | Smoothed recent trend; robust to single-week noise |
| `rolling_std_4w` | Rolling Stats | Demand volatility signal; helps model adjust confidence |

#### Tier 2 — Recommended (Include for Best Performance)

| Feature | Family | Justification |
|---------|--------|---------------|
| `lag_8` | Lag | Bi-monthly pattern; captures medium-term demand persistence |
| `lag_13` | Lag | Quarterly seasonality — important for seasonal sport categories |
| `rolling_mean_8w` | Rolling Stats | Medium-term trend; captures demand shifts that 4-week window misses |
| `rolling_std_8w` | Rolling Stats | Medium-term volatility |
| `demand_slope_8w` | Derived | Trend direction indicator — captures accelerating/decelerating demand |
| `cumulative_sales` | Cumulative | Category lifecycle position — growing vs. mature categories |
| `weeks_since_first_sale` | Cumulative | Category maturity indicator |
| `pct_change_1w` | Derived | Momentum signal — direction and magnitude of recent change |
| `month` | Calendar | Coarser seasonal cycle; complements cyclical encoding |
| `sin_week` | Calendar | Cyclical annual position — captures annual seasonality without discontinuity |
| `is_ramadan` | Holiday | Major retail impact in Malaysia (4 weeks of altered buying behaviour) |
| `is_cny` | Holiday | Chinese New Year buying spike |

#### Tier 3 — Experimental (Monitor in Production)

| Feature | Family | Justification |
|---------|--------|---------------|
| `lag_26` | Lag | Half-year lag; useful for strongly seasonal categories but noisy for others |
| `cos_week` | Calendar | Paired with sin_week for full cyclical representation |
| `is_raya` | Holiday | Hari Raya week — peak demand but narrow window (may overlap with is_ramadan signal) |
| `days_to_raya` | Holiday | Ramp-up signal — but high VIF with calendar features |
| `is_school_holiday` | Holiday | School break demand effect — relevant for footwear/apparel |
| `Category_encoded` | Category ID | Static identifier — marginal value for cross-category patterns |

#### Rejected Features

| Feature Group | Reason |
|---------------|--------|
| `rolling_median_*` | Redundant with `rolling_mean_*` (r > 0.95); mean is more informative for tree splits |
| `rolling_mean_13w`, `rolling_std_13w`, `rolling_median_13w` | High collinearity with shorter windows; 13-week window too smooth for weekly forecasting |
| `zero_demand_count_4w` | Near-zero variance at category level (categories rarely have zero demand) |
| Product attributes (`Subcate_enc`, `Brand_enc`, `Gender_enc`, `Division_enc`) | Not available at category-level aggregation |
| `week_of_year` (raw) | Superseded by `sin_week`/`cos_week` cyclical encoding; raw integer creates artificial ordinality |
| Marketing features from CSV (various) | 17 RED-flagged in leakage audit; need manual verification before inclusion |

### Recommended Model Training Feature Set

**Default (Tier 1+2): 17 features**

```python
TRAINING_FEATURES = [
    # Lag (autoregressive)
    "lag_1", "lag_2", "lag_4", "lag_8", "lag_13",
    # Rolling statistics
    "rolling_mean_4w", "rolling_mean_8w", "rolling_std_4w", "rolling_std_8w",
    # Derived
    "demand_slope_8w", "pct_change_1w",
    # Cumulative
    "cumulative_sales", "weeks_since_first_sale",
    # Calendar
    "month", "sin_week",
    # Holiday
    "is_ramadan", "is_cny",
]
```

### Outputs (Completed)

| Deliverable | Location | Status |
|-------------|----------|--------|
| Feature importance matrix (4 methods × 55 candidates) | `output/feature_ranking_full.csv` | ✓ |
| Correlation heatmap | Notebook Section 4.1 | ✓ |
| VIF analysis | Notebook Section 4.2 | ✓ |
| Ablation curve | Notebook Section 5 | ✓ |
| Leakage audit checklist | `output/leakage_audit.csv` | ✓ |
| Recommended feature set | `output/recommended_features.csv` | ✓ |

### References

- Feature study notebook: `notebooks/stage2_feature_study.ipynb`
- Existing work: `notebooks/feature_exporation.ipynb` (93 features, 4 methods)
- Feature documentation: `feature_selection.md`, `feature_report.html`, `feature_selection_stakeholder.html`

---

## Stage 3 — Feature Engineering

### Objective

Transform raw data into production-ready features following the validated feature set from Stage 2. All transformations must be **deterministic**, **reproducible**, and **forward-leak-free**.

### Thought Process

The critical engineering challenge is building features that work in **two modes**: (a) batch mode during training (where all actuals are available), and (b) incremental mode during recursive inference (where only predictions exist for future lags). Every feature function must handle both. Additionally, the feature engineering module must be idempotent — running it twice on the same data produces identical results.

**Key change from v1.0**: The pipeline now operates at **weekly × Category** level. SKU-level product attributes (Subcate, Brand, Gender, Division, price_band) are not available after aggregation. Cross-series aggregates (category_avg_demand, subcategory_avg_demand) are also not applicable — Category IS the series. This simplifies feature engineering significantly.

### Steps

#### 3.1 Weekly Time-Series Construction

- Aggregate raw daily sales to **Monday-based** weekly buckets at the **Category level**.
- Sum `Sales Qty` and `Sales Amount` per `[Week Start, Category]`.
- Handle partial weeks at series boundaries (pro-rate or drop).
- Output: one row per Category per week.

#### 3.2 Demand History Features (Validated — Stage 2)

| Feature | Definition | Tier | Leak Prevention |
|---------|------------|------|-----------------|
| `lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_13` | Sales quantity shifted by N weeks | Tier 1/2 | Inherently safe (past data) |
| `lag_26` | Half-year lag | Tier 3 | Inherently safe |
| `rolling_mean_4w`, `rolling_mean_8w` | 4/8-week rolling mean of sales | Tier 1/2 | `.shift(1)` — exclude current week |
| `rolling_std_4w`, `rolling_std_8w` | 4/8-week rolling std of sales | Tier 2 | `.shift(1)` |
| `pct_change_1w` | Week-over-week % change | Tier 2 | Computed from shifted lags |
| `demand_slope_8w` | 8-week rolling linear slope | Tier 2 | `.shift(1)` before polyfit |
| `cumulative_sales` | Running total of sales since first sale | Tier 2 | Uses only past data (`.shift(1)`) |
| `weeks_since_first_sale` | Integer count from first recorded sale | Tier 2 | Static once computed |

> **Note on excluded features**: `rolling_median_*` features were excluded despite high individual importance — they are >0.95 correlated with `rolling_mean_*` and provide no additional information for tree-based models. `rolling_*_13w` features were excluded for similar redundancy with shorter windows. `zero_demand_count_4w` has near-zero variance at category level.

#### 3.3 Calendar & Seasonality Features (Validated — Stage 2)

| Feature | Encoding | Tier | Rationale |
|---------|----------|------|-----------|
| `month` | Integer (1–12) | Tier 2 | Coarser seasonal cycle |
| `sin_week` | `sin(2π × week / 52)` | Tier 2 | Cyclical encoding — smooth annual cycle |
| `cos_week` | `cos(2π × week / 52)` | Tier 3 | Paired with sin for full representation |
| `is_ramadan` | Binary | Tier 2 | Major retail impact — 4-week altered buying |
| `is_cny` | Binary | Tier 2 | Chinese New Year buying spike |
| `is_raya` | Binary | Tier 3 | Hari Raya peak — narrow window |
| `days_to_raya` | Integer (0–365) | Tier 3 | Distance to next Raya — ramp-up signal |
| `is_school_holiday` | Binary | Tier 3 | School break demand effect |

> **Note on `week_of_year`**: Rejected — raw integer creates artificial ordinality (week 52 appears "far" from week 1). Cyclical sin/cos encoding is superior.

#### 3.4 Marketing & Promotional Features (Conditional)

Marketing features from `output/alikhsan_marketing_features_weekly.csv` scored YELLOW/RED in the leakage audit. **Before including in production**, manually verify:

1. Holiday columns (`is_ramadan`, `is_raya`, `is_cny`, `is_school_holiday`) in the marketing CSV are **excluded** (already created in Section 3.3 — overlap causes duplication).
2. Promo features (`n_promos_active`, `max_discount_pct`, etc.) must reflect **planned** promotions, not realised outcomes.
3. Lead/lag promo features (`n_promos_lead_1w`) are safe only if planning horizon allows.

Once verified, include as a Tier 3 experimental set. Until then, use placeholder zeros.

#### 3.5 Category Identifier

| Feature | Encoding | Tier | Rationale |
|---------|----------|------|-----------|
| `Category_encoded` | LabelEncoder integer | Tier 3 | Static identifier for cross-category models; marginal value with few categories |

> **LightGBM upgrade note**: When migrating to LightGBM, pass `Category` as a native categorical feature — no label encoding needed.

#### 3.6 Removed Feature Groups (Not Applicable at Category Level)

| Feature Group | Reason for Removal |
|---------------|-------------------|
| **Product attributes** (`Division_enc`, `Brand_enc`, `Subcate_enc`, `Gender_enc`, `price_band`) | Lost during Category-level aggregation — individual SKU attributes don't survive |
| **Cross-series aggregates** (`category_avg_demand`, `subcategory_avg_demand`) | Category IS the series — self-referencing would be circular |
| **Sell-through rate** | Requires stock data at category level; not available from current data sources |
| **Stockout signals** | Stockouts are a SKU×Outlet phenomenon; meaningless at category aggregate level |
| **Pricing & discount** (`discount_rate`, `discount_flag`) | Realised discounts are per-transaction; not meaningful after category-level aggregation |

#### 3.7 NaN Handling Strategy

- Early rows per category with insufficient lag history (first 13 weeks if using `lag_13`): **drop from training set**.
- If dropping 13 weeks leaves fewer than 20 trainable weeks for a category, exclude that category from forecasting.
- Rolling features with `min_periods` parameter allow partial windows (e.g., `rolling_mean_4w` requires at least 2 of 4 weeks).

#### 3.8 Marketing Calendar (Conditional — Pending Leakage Verification)

Source: `output/alikhsan_marketing_features_weekly.csv` (merge on `week_start`).

**Verified safe features** (calendar-derived, always available):
- `is_ramadan`, `is_raya`, `is_cny`, `is_school_holiday` — **already created in Section 3.3** (do NOT re-merge from marketing CSV)

**Conditionally safe features** (require manual verification of planning horizon):

| Feature | Risk | Condition |
|---------|------|-----------|
| `n_promos_active`, `max_discount_pct` | YELLOW | Safe if promo plans finalised ≥4 weeks ahead |
| `has_free_gift`, `has_buy_x_get_y`, `has_combo_deal`, `is_clearance` | YELLOW | Same condition |
| `n_promos_lag_1w`, `max_discount_lag_1w` | GREEN | Lagged — always safe |
| `post_promo_dip_flag` | YELLOW | Target-derived; verify shift(1) |
| `channel_*` (ais, sw, fr, factory, lfc) | RED | Verify these are planned, not observed |

**Action**: Include marketing features as a Tier 3 experimental group only after manual verification. Use placeholder zeros until then.

#### 3.9 Stockout Adjustment (Simplified for Category Level)

At category level, individual SKU stockouts have a diluted effect (the category aggregates over many SKUs). However, if a significant portion of SKUs in a category are simultaneously stocked out, it would suppress category demand.

**Recommendation**: Skip stockout adjustment for the category-level model. The signal is too diluted to reliably detect or correct. Revisit if outlet-level or SKU-level forecasting is implemented in Phase 2.

#### 3.10 NaN Handling Strategy

- Early rows per category with insufficient lag history (first 13 weeks if using `lag_13`): **drop from training set**.
- If dropping 13 weeks leaves fewer than 20 trainable weeks for a category, exclude that category from forecasting.
- Rolling features with `min_periods` parameter allow partial windows (e.g., `rolling_mean_4w` requires at least 2 of 4 weeks).

### Files to Modify

| File | Change |
|------|--------|
| `src/features/feature_engineering.py` | Updated — parameterized with `group_col="Category"` and `target_col="Sales Qty"` |
| `src/data/data_loader.py` | Updated — `build_weekly_timeseries()` now groups by `[Week Start, Category]` |
| `configs/config.yaml` | Update `lag_features: [1,2,4,8,13]`, `rolling_windows: [4,8]` |
| `configs/config_notebook.yaml` | Already updated for Category-level |

---

## Stage 4 — Data Splitting (Time-Series Aware)

### Objective

Implement a validation strategy that **respects temporal ordering**, prevents look-ahead bias, and provides robust out-of-sample performance estimates across different market conditions.

### Thought Process

The current pipeline uses a simple last-8-weeks hold-out. This gives a single performance estimate from one market condition. Walk-forward cross-validation gives **multiple estimates across different seasons and market regimes**, which is essential for honest model assessment. A model that performs well in Q3 but collapses during Raya has a problem that 8-week hold-out might never surface.

Additionally, a 1-week **embargo gap** between train and test sets prevents information leakage through rolling/lag features that span the boundary.

### Steps

#### 4.1 Walk-Forward Cross-Validation (Primary)

Define expanding-window folds aligned to business-meaningful periods:

```
Fold 1:  Train [Week 1 ──── Week 52]  │ Embargo │  Test [Week 54 ──── Week 78]
Fold 2:  Train [Week 1 ──────── Week 78]  │ Embargo │  Test [Week 80 ──── Week 104]
Fold 3:  Train [Week 1 ──────────── Week 104]  │ Embargo │  Test [Week 106 ──── Week 130]
```

- **Minimum**: 3 folds (adjustable based on data length and business seasons).
- Fold boundaries should align with season transitions where possible (post-Raya, post-CNY, post-school-holiday).
- Report metric distribution (mean ± std) across folds.

#### 4.2 Final Hold-Out Set (Unbiased Reporting)

- Reserve the **most recent 13 weeks** (one full quarter) as the final test set.
- This set is **never** used during cross-validation, feature selection, or hyperparameter tuning.
- Report final metrics only once, on the selected best model — this is the number reported to stakeholders.

#### 4.3 Embargo Gap

- Insert a **1-week gap** between the last training week and the first test week in each fold.
- Example: if test begins at week 54, training ends at week 52 (week 53 is the embargo).
- This prevents rolling features (e.g. `rolling_mean_4w`) from containing information about test-period actuals.

#### 4.4 Per-SKU Temporal Integrity

- Ensure no SKU has training data that temporally follows its test-period start date.
- Handle **mid-series entrants** (new product launches): include in training only from their first sale date forward.
- Handle **discontinued SKUs**: include up to their last sale + a reasonable run-off period (4 weeks).

#### 4.5 Stratification Considerations

Random stratification is **forbidden** in time-series (breaks temporal order). However:
- Verify each fold's test set contains a representative mix of Divisions and demand patterns.
- If a fold's test set accidentally excludes a Division (e.g. no EQT products tested), adjust fold boundaries.

### Configuration

```yaml
# configs/config.yaml — validation section
validation:
  strategy: walk_forward       # Options: walk_forward | simple_holdout
  n_folds: 3
  embargo_weeks: 1
  final_holdout_weeks: 13
  min_train_weeks: 52          # Minimum training window per fold
```

---

## Stage 5 — Model Training

### Objective

Train demand forecasting models using engineered features and walk-forward validation, with a clear baseline comparison and model progression strategy.

### Thought Process

The principle is to **start simple, measure, then justify complexity**. Every added layer of model complexity must demonstrably improve performance on held-out data. The current POC uses scikit-learn's `GradientBoostingRegressor` — adequate for prototyping but not for production. LightGBM is the recommended upgrade: 10× faster training, native categorical handling, built-in early stopping, and leaf-wise growth for better accuracy. XGBoost serves as a parallel benchmark.

For production forecasting we also need **prediction intervals** (not just point forecasts). Quantile regression via LightGBM's `objective='quantile'` gives us 80% prediction intervals (q=0.10 to q=0.90), which are essential for safety stock calculations.

### Steps

#### 5.1 Baseline Models (Non-ML)

Any ML model that cannot beat these is adding no value:

| Baseline | Method | Purpose |
|----------|--------|---------|
| **Naive lag-1** | `ŷ(t) = y(t-1)` | Is recent history enough? |
| **Seasonal naive** | `ŷ(t) = y(t-52)` | Is year-over-year pattern enough? |
| **Exponential smoothing (ETS)** | Holt-Winters with weekly seasonality | Best purely statistical baseline |

#### 5.2 Primary Model: LightGBM

Upgrade from scikit-learn `GradientBoostingRegressor` → `lightgbm.LGBMRegressor`.

**Rationale**:
- Native categorical feature support — no need for label encoding; avoids arbitrary ordinal assumptions.
- Leaf-wise tree growth — more accurate splits than depth-wise (scikit-learn's approach).
- Built-in early stopping — automatically selects optimal tree count; prevents overfitting.
- 10× faster training — enables Bayesian hyperparameter tuning (100+ trials) in practical time.
- GPU acceleration option — available for future scaling.

**Initial hyperparameters** (informed by current GradientBoosting best):

```yaml
model:
  type: lightgbm
  params:
    n_estimators: 1000
    early_stopping_rounds: 50
    max_depth: -1                # Leaf-wise; no depth limit
    num_leaves: 31
    learning_rate: 0.05
    subsample: 0.8
    colsample_bytree: 0.8
    min_child_samples: 20
    reg_alpha: 0.1
    reg_lambda: 0.1
    random_state: 42
    verbose: -1
```

#### 5.3 Alternative Model: XGBoost

Train `xgboost.XGBRegressor` with comparable hyperparameters as a parallel benchmark. Select whichever wins on walk-forward CV.

#### 5.4 Quantile Regression for Confidence Intervals

Train separate models for quantiles q = 0.10, q = 0.50 (median), q = 0.90:

```python
# LightGBM quantile regression
lgb.LGBMRegressor(objective='quantile', alpha=0.10, ...)  # Lower bound
lgb.LGBMRegressor(objective='quantile', alpha=0.50, ...)  # Median
lgb.LGBMRegressor(objective='quantile', alpha=0.90, ...)  # Upper bound
```

This produces **80% prediction intervals** — stakeholders can see the range of plausible demand, not just a point estimate.

#### 5.5 Sample Weighting Strategy

| Weight Rule | Rationale |
|-------------|-----------|
| `sample_weight = decay^(weeks_from_end)`, decay ∈ [0.99, 0.995] | Recent data more relevant than 2-year-old data |
| Top-volume categories: `weight = 1.2` (optional) | Business-priority upweighting |

> **Note**: Stockout-based sample weighting is not applicable at category level — individual SKU stockouts are diluted in the aggregate.

#### 5.6 Training Infrastructure

- **MLflow tracking**: log all hyperparameters, metrics per fold, feature importances, learning curves, model artifacts.
- **Reproducibility**: fixed `random_state=42`, SHA-256 data fingerprints, library version pinning.
- **Staged learning curves**: log MAE/RMSE/MAPE per boosting iteration for overfitting detection.

### Files to Modify

| File | Change |
|------|--------|
| `src/models/model_factory.py` | Add `lightgbm`, `xgboost`, `quantile_lightgbm` model types |
| `src/training/trainer.py` | Add early stopping, sample weight support, quantile training |
| `requirements.txt` | Add `lightgbm>=4.0`, `xgboost>=2.0` |

---

## Stage 6 — Hyperparameter Tuning

### Objective

Systematically optimise model hyperparameters using Bayesian optimisation within walk-forward cross-validation.

### Thought Process

Grid search is computationally infeasible with 10+ hyperparameters. Random search is better but directionless. **Bayesian optimisation (Optuna)** is the modern standard: it uses a Tree-structured Parzen Estimator (TPE) to model the objective surface and focuses trials on the most promising hyperparameter regions. With walk-forward CV as the inner loop, this ensures the selected hyperparameters generalise across time periods.

An important innovation: we **co-optimise feature set and hyperparameters** jointly by including feature group toggles as categorical hyperparameters in Optuna's search space. This avoids the sequential bias of "select features first, then tune model."

### Steps

#### 6.1 Define Search Space (LightGBM)

| Parameter | Type | Range |
|-----------|------|-------|
| `num_leaves` | Integer | [15, 63] |
| `max_depth` | Integer | [-1, 12] (-1 = unlimited) |
| `learning_rate` | Log-uniform float | [0.01, 0.15] |
| `n_estimators` | Fixed | 1000 (early stopping determines actual count) |
| `subsample` | Float | [0.6, 1.0] |
| `colsample_bytree` | Float | [0.6, 1.0] |
| `min_child_samples` | Integer | [5, 50] |
| `reg_alpha` | Log-uniform float | [1e-8, 10.0] |
| `reg_lambda` | Log-uniform float | [1e-8, 10.0] |
| `sample_weight_decay` | Float | [0.98, 1.0] |

#### 6.2 Feature Set Co-Optimisation

Include as categorical hyperparameters:

| Toggle | Values | Rationale |
|--------|--------|-----------|
| `use_lag_13` | True / False | Quarterly lag adds noise for categories with <52 weeks history |
| `use_derived_features` | True / False | `pct_change_1w`, `demand_slope_8w` — target-derived, YELLOW leakage risk |
| `use_marketing_features` | True / False | Marketing calendar leakage audit pending; may have temporal alignment issues |
| `use_holiday_features` | True / False | Holiday signal may be captured by calendar features alone |

#### 6.3 Optimisation Framework

- **Engine**: Optuna v3.5+
- **Sampler**: TPE with `multivariate=True` (models parameter interactions)
- **Objective**: minimise mean MAE across walk-forward CV folds
- **Budget**: 100 trials
- **Pruning**: `MedianPruner` — stops trials that underperform median at any fold (saves ~40% compute)
- **MLflow integration**: log each trial as a nested child run under the tuning experiment

#### 6.4 Post-Tuning Validation

1. Plot **hyperparameter importance** (Optuna's `plot_param_importances`) — understand which parameters matter most.
2. Compare top-5 trials for **stability** — if top-5 have very different hyperparameters but similar MAE, the model is robust; if not, investigate.
3. **Retrain** the final model on all training data (excluding final hold-out) with the best hyperparameters.
4. Evaluate on the 13-week final hold-out — this is the reported production metric.

### Files to Create / Modify

| File | Change |
|------|--------|
| `src/tuning/optuna_tuner.py` (new) | Optuna study definition, objective function, MLflow integration |
| `configs/config.yaml` | Add `tuning` section with search space bounds and trial budget |
| `requirements.txt` | Add `optuna>=3.5` |

---

## Stage 7 — Evaluation Metrics & Model Assessment

### Objective

Define a comprehensive evaluation framework that measures forecast quality from multiple perspectives: **accuracy**, **bias**, **reliability**, **business impact**, and **robustness across segments**.

### Thought Process

A single metric (MAE) is insufficient for production. The data scientist needs MAE/RMSE for model comparison. The business needs MAPE/WMAPE for interpretability. The supply chain team needs prediction interval coverage to calibrate safety stock. And everyone needs to know if the model systematically over-forecasts or under-forecasts. This stage defines the full metric suite and the reporting protocol.

### 7.1 Primary Metrics

| Metric | Formula | Interpretation | Audience |
|--------|---------|----------------|----------|
| **MAE** | $\frac{1}{n}\sum_{i=1}^{n}\|y_i - \hat{y}_i\|$ | Average absolute error in units | Data science |
| **RMSE** | $\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$ | Penalises large errors more heavily | Data science |
| **MAPE** | $\frac{100}{m}\sum_{y_i \neq 0}\left\|\frac{y_i - \hat{y}_i}{y_i}\right\|$ | Percentage error (excludes zero sales) | Business |
| **WMAPE** | $\frac{\sum\|y_i - \hat{y}_i\|}{\sum y_i} \times 100$ | Volume-weighted % error — **primary production metric** | Business / Supply chain |
| **Bias** | $\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)$ | Systematic over/under-forecasting direction | Supply chain |
| **Coverage (80%)** | % of actuals within $[q_{0.10}, q_{0.90}]$ | Prediction interval reliability (target: 80%) | Supply chain |

### 7.2 Segmented Evaluation

Report all metrics by:
- **Division**: FTW / APP / EQT
- **Demand pattern**: Smooth / Erratic / Intermittent / Lumpy (from Stage 1.5)
- **Price band**: <MYR200 / MYR200–500 / MYR500+
- **Forecast horizon**: t+1, t+4, t+8, t+13, t+26 (for recursive forecasting)

Identify **problem segments** — groups where WMAPE > 50% or bias is consistently directional.

### 7.3 Horizon Degradation Analysis

For recursive forecasting (Stage 8):
- Plot MAE, MAPE, WMAPE at each horizon step (t+1 through t+26).
- Expect **monotonic degradation** — document the acceptable horizon boundary.
  - Example: "Forecast is actionable (WMAPE < 30%) through t+8; directional (correct trend) through t+26."
- Plot confidence interval widths across horizon — intervals should widen smoothly.

### 7.4 Business Impact Metrics

| Metric | Definition | Use Case |
|--------|------------|----------|
| **Excess inventory cost** | Over-forecast units × carrying cost per unit per week | Quantify cost of over-ordering |
| **Lost sales cost** | Under-forecast units × margin per unit | Quantify cost of stockouts caused by under-ordering |
| **Service level** | % of weeks where forecast is within ±20% of actual | Client-meaningful accuracy threshold |
| **Rank accuracy** | Spearman correlation between forecasted and actual demand ranks | Are we getting the relative ordering right? |
| **Forecast Value Added (FVA)** | Improvement in WMAPE over naive baseline | Justifies ML investment |

### 7.5 Model Comparison Protocol

1. Report all models (naive lag-1, seasonal naive, ETS, LightGBM, XGBoost) on the **same final hold-out**.
2. **Statistical significance**: Diebold-Mariano test to confirm the best model significantly outperforms the runner-up (p < 0.05).
3. Present FVA as the key summary statistic: "LightGBM reduces WMAPE by X% relative to the naive baseline."

### 7.6 Evaluation Reporting

Auto-generate an evaluation HTML report containing:
- Summary metrics table (all models × all metrics)
- Segment breakdown heatmap
- Horizon degradation curves
- Top-10 best and worst forecasted aggregation groups (with actual vs. predicted plots)
- Prediction interval calibration plot (expected 80% coverage vs. observed)
- Residual analysis: distribution of errors, autocorrelation of residuals (should be white noise)

### Files to Modify / Create

| File | Change |
|------|--------|
| `src/evaluation/evaluator.py` | Add WMAPE, Bias, Coverage, segmented evaluation, horizon metrics |
| `src/evaluation/report_generator.py` (new) | HTML report generation |

---

## Stage 8 — Recursive Multi-Horizon Forecasting

### Objective

Implement recursive (iterated one-step-ahead) forecasting to generate 26-week-ahead predictions, with proper lag and rolling feature updates at each step.

### Thought Process

Direct multi-output forecasting (training a model that predicts 26 values at once) is fragile at long horizons and requires heavy multi-output engineering. Recursive forecasting is the standard approach for tree-based models: predict t+1, feed the prediction back as the lag for t+2, update all rolling stats, repeat. The critical engineering detail is maintaining **feature parity** between training (where lags come from actuals) and inference (where lags come from predictions).

Accuracy will degrade across the horizon — this is expected and must be communicated to stakeholders. Confidence intervals widen accordingly, giving the supply chain team a realistic range for planning.

### Steps

#### 8.1 Recursive Inference Loop

For each forecast origin date, for each aggregation group:

```
h = 1:
    features = compute_features(actual_history)
    ŷ(t+1) = model.predict(features)
    append ŷ(t+1) to prediction_series

h = 2:
    update lag_1 ← ŷ(t+1)
    update lag_2 ← actual(t)     # was lag_1
    update rolling stats with ŷ(t+1)
    features = compute_features(updated_series)
    ŷ(t+2) = model.predict(features)
    append ŷ(t+2) to prediction_series

... repeat through h = 26
```

At each step, **all demand-derived features** must be updated:
- Lags: shift predicted values into lag positions
- Rolling means/stds: recompute with predicted values included
- Percent changes: recompute from updated series
- Cumulative sales: increment with predicted value
- Sell-through: set to last known value or NaN (stock data not available for future weeks)

**Exogenous features** (calendar, marketing, product attributes) use **known future values** — these are deterministic or planned in advance.

#### 8.2 Confidence Interval Propagation

Two approaches:

1. **Quantile recursion**: Run the recursive loop three times — once each for the q=0.10, q=0.50, and q=0.90 quantile models. This gives horizon-specific intervals.
2. **Fan chart widening**: Use the median model recursively for point forecasts. For intervals, estimate prediction variance at each horizon from walk-forward CV residuals and scale intervals accordingly.

**Recommendation**: Use approach (1) — quantile models are already trained (Stage 5.4) and this is the more principled method.

#### 8.3 Forecast Aggregation & Validation

- Model trains and forecasts at the **Category level**.
- After recursive forecast, disaggregate to SKU level using contribution ratios (Stage 9).
- **Validation check**: sum of disaggregated SKU forecasts must equal the category forecast (within floating-point tolerance).

#### 8.4 Practical Implementation

1. **Pre-compute forecast feature template**: create a DataFrame with all known exogenous features (calendar, marketing, product attributes) for the next 26 weeks. Only demand-derived columns are left as NaN.
2. **Incremental feature updater**: a function that takes the template + current predicted value and updates demand-derived features for the next step.
3. **Vectorise across groups**: process all aggregation groups simultaneously (no Python for-loop per group). Use pandas `groupby.apply` or batch prediction.

#### 8.5 Floor and Ceiling Constraints

- Floor: predictions cannot be negative. Clip `ŷ = max(0, ŷ)` after each recursive step.
- Ceiling (optional): predictions exceeding 3× the historical weekly max for the group are flagged as anomalies.

### Files to Create

| File | Purpose |
|------|---------|
| `src/inference/recursive_forecaster.py` (new) | Recursive loop, floor/ceiling constraints |
| `src/inference/feature_updater.py` (new) | Single-step feature update logic |
| `src/features/feature_engineering.py` | Refactor `engineer_features()` to support both batch (training) and incremental (inference) modes |

---

## Stage 9 — New SKU Allocation & Order Translation

### Objective

Distribute group-level forecasts to individual SKUs (including new launches with no sales history) and translate demand forecasts into actionable purchase order quantities.

### Thought Process

New SKUs launch every season and have zero sales history — the model cannot forecast them directly. However, every new SKU belongs to a known **Category**. The category-level forecast gives the total expected volume for that category. The task is to **allocate** that total across individual SKUs using historical analogue matching. This is a rule-based allocation for the POC — no ML needed at this stage.

### Steps

#### 9.1 Historical SKU Contribution Ratios

For each existing SKU within its Category:

$$\text{ratio}_{sku} = \frac{\text{sku\_sales}}{\text{category\_total\_sales}}$$

computed over the equivalent historical period (e.g. prior-year Q1/Q2). Average this ratio across available years for stability.

#### 9.2 New SKU Matching (Rule-Based)

For each new SKU with no sales history:

1. **Mandatory match**: Category (exact).
2. **Preferred match**: Subcategory (exact), Gender (exact).
3. **Optional refinement**: Brand, price band, material (if available in SKUERP_MASTER).

Map to 1–3 closest historical analogues. Use weighted average of their contribution ratios.

#### 9.3 Allocation + Edge Cases

| Scenario | Method | Confidence |
|----------|--------|------------|
| SKU has own sales history | Use own historical contribution ratio | HIGH |
| SKU maps to 1–3 analogues | Weighted average of analogue ratios | MEDIUM |
| No analogue found | Equal-weight: `1/N` across N new SKUs in group | LOW |
| Group has no historical data | Cannot allocate — flag for manual review | NONE |

Apply: `SKU_forecast = category_forecast × ratio_sku`

Document which SKUs used mapping ratios vs. equal-weight fallback — this gives stakeholders a clear picture of forecast confidence per SKU.

#### 9.4 MOH-to-Order Translation

From forecasted demand, compute required purchase order quantity:

$$\text{order\_qty} = (\text{target\_MOH\_weeks} \times \hat{y}_{weekly}) - \text{current\_stock\_on\_hand} + \text{safety\_stock}$$

Where:
- `target_MOH_weeks` = desired months-of-hand coverage (business parameter, e.g. 8–12 weeks)
- `ŷ_weekly` = forecasted weekly demand (point estimate or upper quantile for conservative ordering)
- `current_stock_on_hand` = latest CS/inventory snapshot
- `safety_stock` = derived from prediction interval width: `z × σ_forecast × √lead_time_weeks`

Account for **supplier lead time**: order must cover demand during lead time period.

### Files to Create

| File | Purpose |
|------|---------|
| `src/inference/sku_allocator.py` (new) | Contribution ratio computation, analogue matching, allocation |
| `src/inference/order_calculator.py` (new) | MOH-based order quantity calculation |

---

## Stage 10 — Production Deployment Readiness

### Objective

Ensure the pipeline is production-ready with automated retraining, monitoring, and stakeholder-consumable outputs.

### Steps

#### 10.1 Pipeline Orchestration

Wrap all stages into a single configurable CLI with execution modes:

```bash
python train.py --config configs/config.yaml --mode train      # Stages 3–5 + 7
python train.py --config configs/config.yaml --mode tune       # Stage 6
python train.py --config configs/config.yaml --mode forecast   # Stage 8–9
python train.py --config configs/config.yaml --mode full       # All stages
```

#### 10.2 Model Registry

- Use MLflow Model Registry with stage transitions: `None → Staging → Production`.
- Production model is the one serving forecasts. Staging model is the candidate for next cycle.
- Automatic comparison: new model must beat current production model on walk-forward CV to be promoted.

#### 10.3 Data Drift Monitoring

- Compute **Population Stability Index (PSI)** for each feature between training distribution and incoming data.
- Alert threshold: PSI > 0.2 triggers investigation; PSI > 0.25 triggers mandatory retrain.
- Monitor target distribution shift: is mean weekly demand trending outside the training range?

#### 10.4 Forecast Drift Monitoring

- Track **WMAPE** weekly as new actuals arrive.
- Trigger retrain if 4-week rolling WMAPE exceeds a pre-defined threshold (e.g. 1.5× baseline WMAPE).
- Log all monitoring metrics to MLflow for audit trail.

#### 10.5 Automated Retraining Cadence

- **Monthly retrain**: incorporate latest 4 weeks of data, re-run walk-forward CV, promote if metrics improve.
- **Quarterly full refresh**: re-run Stages 1–7 (re-evaluate features, re-tune hyperparameters).
- **Ad-hoc retrain**: triggered by data drift alerts or significant business events (new store openings, major promotions, supply chain disruptions).

#### 10.6 Stakeholder Deliverables

Weekly output CSV / Excel with:

| Column | Description |
|--------|-------------|
| `SKU` | Individual SKU identifier |
| `Aggregation_Group` | Category |
| `Forecast_Week` | Target week (w+1 through w+26) |
| `Point_Forecast` | Median demand estimate (q=0.50) |
| `Lower_Bound_80` | 10th percentile (q=0.10) |
| `Upper_Bound_80` | 90th percentile (q=0.90) |
| `Confidence_Tier` | HIGH (own history) / MEDIUM (analogue) / LOW (equal-weight) |
| `Recommended_Order_Qty` | MOH-based order (uses upper bound for conservative planning) |
| `Allocation_Method` | "historical_ratio" / "analogue_match" / "equal_weight" |

---

## Appendix A — Key Architectural Decisions

| # | Decision | Rationale | Status |
|---|----------|-----------|--------|
| 1 | Weekly aggregation, not daily | Daily data too sparse for most SKUs; weekly provides sufficient signal density | Implemented |
| 2 | **Aggregation: Weekly × Category** | Simpler than Subcategory × Gender × Price Band; smoother signal, stronger seasonal patterns, fewer zero-demand periods. Category-level produces ~5-20 forecastable series with 50–150 weeks each. | **Updated** — validated by Stage 2 |
| 3 | LightGBM over scikit-learn GradientBoosting | 10× faster, native categoricals, early stopping, leaf-wise growth | Upgrade from POC |
| 4 | Walk-forward CV over simple hold-out | Multi-condition validation; surfaces seasonal performance variation | Upgrade from POC |
| 5 | Recursive forecasting for 26-week horizon | Standard approach for tree models; direct multi-output is fragile at long horizons | To be implemented |
| 6 | **Feature set: 17 features (Tier 1+2)** | Validated by Stage 2: lags [1,2,4,8,13], rolling [mean/std 4w,8w], derived [slope,pct_change], cumulative [2], calendar [month,sin_week], holiday [ramadan,cny]. More features degraded performance. | **Validated** — Stage 2 |
| 7 | Exclude stock lock features | Empirically confirmed confounder: +4.71% MAE despite r=0.418 correlation | Validated |
| 8 | Exclude GTI/GTO/Receiving features | Low MI (0.045), sparse coverage, added noise | Validated |
| 9 | Bayesian tuning (Optuna) over grid search | 10+ hyperparameters make grid infeasible; TPE learns objective surface | New |
| 10 | **Skip stockout adjustment at category level** | Individual SKU stockouts diluted in category aggregate; signal too weak to detect/correct reliably | **Updated** — category-level decision |
| 11 | Quantile regression for prediction intervals | Essential for safety stock; LightGBM natively supports quantile objective | New |
| 12 | Outlet category (Store A/B/C/FS) deferred | Adds dimensionality; test as Phase 2 experiment after base pipeline stable | Deferred |
| 13 | Deep learning models ruled out | 50–150 weeks per series insufficient for N-BEATS, TFT, or transformer architectures | Confirmed |
| 14 | **Exclude product attributes from features** | Not available after Category-level aggregation; Subcate, Brand, Gender, Division lost during groupby | **New** — Stage 2 |
| 15 | **Cyclical encoding over raw week_of_year** | sin/cos encoding avoids artificial ordinality discontinuity at week 52→1 | **New** — Stage 2 |
| 16 | **Rolling median excluded despite high importance** | >0.95 correlated with rolling_mean; no additional information for tree splits; removing reduces collinearity without accuracy loss | **New** — Stage 2 |
| 17 | **Holiday features from marketing CSV excluded** | Duplicate with hardcoded calendar features in pipeline; caused 7× duplicate `is_ramadan` columns in correlation matrix | **New** — Stage 2 bug fix |

---

## Appendix B — Risk Register & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Stockout flags inaccurate → model learns distorted demand | HIGH | HIGH | Multi-signal detection (B, C, D) + manual validation on sample; sample weighting reduces impact |
| Recursive forecast error compounds beyond t+8 | HIGH | MEDIUM | Report confidence intervals that widen with horizon; communicate actionable horizon to stakeholders |
| Marketing calendar not updated on time | MEDIUM | MEDIUM | Graceful fallback: fill missing marketing features with 0 (no-promo assumption) |
| New SKU analogue matching too coarse | MEDIUM | MEDIUM | Track actual vs. allocated demand in first 8 weeks post-launch; refine matching rules |
| LightGBM overfits with early stopping misconfigured | LOW | HIGH | Walk-forward CV catches this; monitor train-test gap; regularisation parameters in search space |
| Concept drift (consumer behaviour shift) | LOW | HIGH | Monthly retrain cadence + PSI-based drift alerts |
| Data pipeline breaks (upstream CSV format changes) | LOW | HIGH | SHA-256 fingerprints detect changes; schema validation on ingest |

---

## Appendix C — Further Considerations

### C.1 Sub-Category-Level Forecasting (Phase 2)

The original plan proposed Subcategory × Gender × Price Band as the aggregation level. Category-level was chosen for the initial pipeline because it produces stronger signal with fewer series. **Phase 2 option**: Test Subcategory-level forecasting to provide more granular forecasts. This would re-introduce product attributes (Gender, Brand) as features and increase the number of series. **Recommendation**: Implement and test as a separate experiment after the Category-level pipeline is validated. Adopt if it improves WMAPE on key categories without excessive data sparsity. Timeline: Phase 2.

### C.1b Outlet-Level Forecasting (Phase 3)

The DEVLOG mentions adding outlet category (Store A/B/C/FS) as an additional aggregation dimension. This multiplies the number of series and reduces data per series. **Recommendation**: Implement and test as a separate experiment after the base pipeline (Category-level) is stable. If it improves specific outlet segments without degrading overall WMAPE, adopt selectively. Timeline: Phase 3.

### C.2 Google Trends Integration

The external data POC explored Google Trends via `pytrends`, but API reliability and rate limits are concerns for production. **Recommendation**: Include as an optional feature with graceful fallback (fill with NaN → impute with 0 if API unavailable). Do not make any critical feature dependent on it.

### C.3 Intermittent Demand Handling

Aggregation groups classified as "intermittent" (high ADI, low CV) may benefit from specialised methods:
- **Croston's method**: models demand occurrence and demand size separately.
- **Two-stage model**: Stage 1 = classification (will there be a sale this week?), Stage 2 = regression (if yes, how much?).

**Recommendation**: Evaluate on the intermittent segment after base pipeline is complete. Adopt if >10% WMAPE improvement on that segment.

### C.4 Hierarchical Reconciliation

If outlet-level forecasting is implemented (C.1), forecasts at different aggregation levels (SKU → Group → Division → Total) may be inconsistent. **Hierarchical reconciliation** (e.g. MinT or bottom-up) ensures coherence across levels. **Recommendation**: Implement only if outlet-level forecasting proceeds.

### C.5 Explainability

For stakeholder trust, provide per-forecast explanations:
- **SHAP values**: show which features drive each prediction up or down.
- **Feature contribution waterfall charts**: for anomalous forecasts, explain why.
- LightGBM + SHAP is well-supported and computationally efficient.

**Recommendation**: Implement SHAP-based explanation as a standard output alongside forecasts.

---

## Verification Checklist

Before declaring the pipeline production-ready, the following must pass:

| # | Check | Method | Pass Criteria |
|---|-------|--------|---------------|
| 1 | **Unit tests** | pytest | Each feature function produces correct output shapes; no future data in features |
| 2 | **Integration test** | Full pipeline on 10 SKUs × 52 weeks | All stages complete without error |
| 3 | **Baseline comparison** | Walk-forward CV | LightGBM beats naive lag-1 by >20% MAE |
| 4 | **Leakage test** | Inspect feature timestamps in train vs. test | No test-period data in training features |
| 5 | **Reproducibility** | Run pipeline twice, same config + seed | Identical metrics |
| 6 | **Recursive forecast sanity** | 26-week backtest on known historical period | Degradation curve is smooth (no jumps) |
| 7 | **Prediction interval calibration** | Coverage on hold-out | 80% CI covers 75–85% of actuals |
| 8 | **Stakeholder review** | Presentation | Domain experts validate sample forecasts |

---

## Dependencies

```
# requirements.txt additions
lightgbm>=4.0
xgboost>=2.0
optuna>=3.5
shap>=0.43
ydata-profiling>=4.6        # Automated EDA reports
holidays>=0.40              # Malaysian public holidays
```

---

> **Next step**: Upon stakeholder approval of this plan, proceed to Stage 0 (data dictionary generation) and Stage 1 (data profiling) in parallel. Estimated deliverable: data dictionary within 1 working day; full profiling within 3 working days.

---

*Document version history:*

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-03-26 | Tan Jun Jie | Initial draft — complete pipeline plan |
| 2.0 | 2026-03-29 | Tan Jun Jie | Updated with Stage 2 results: (1) Aggregation changed from Subcategory×Gender×Price Band to Category-level, (2) Feature set validated at 17 features (Tier 1+2), (3) Product attributes removed (not applicable at category level), (4) Holiday duplicate bug fixed in marketing merge, (5) Stockout adjustment removed (diluted at category level), (6) Appendix A updated with 4 new architectural decisions, (7) All downstream stages updated for category-level |
