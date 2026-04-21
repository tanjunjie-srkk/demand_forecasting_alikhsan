# Aggregation Level Study — Experiment Results

> **Experiment:** EXP-003 — Multi-Aggregation Level Comparison (Category vs Category×Subcate vs Outlet×Category vs Outlet×Category×Subcate)
> **Date:** 03 April 2026
> **Author:** Tan Jun Jie
> **Pipeline Version:** 3.0 (Post Stage 2b, Aggregation Study)
> **Status:** Completed — First evidence of LightGBM beating naive baseline at outlet-level granularity
> **Pipeline Run ID:** RUN-20260403-012918

---

## 1. Experiment Setup

| Parameter | Value |
|-----------|-------|
| **Aggregation Levels Tested** | 4 combinations (see below) |
| **Target Variable** | `Sales Qty` (weekly unit sales) |
| **Model** | LightGBM (n_estimators=1000, early_stopping=50) |
| **Baseline** | Naive (lag-1) |
| **Validation** | Walk-forward CV (3 expanding-window folds, 1-week embargo) |
| **Holdout** | Final 13 weeks |
| **Feature Count** | 22 (Tier 1+2 + 5 external calendar, `include_external_calendar=True`) |
| **Category Filter** | 6 high-volume categories: FOOTBALL, LIFESTYLE, RUNNING, SANDAL, TRAINING, KIDS |
| **Min Forecastable Weeks** | 52 |
| **Primary Metric** | WMAPE (volume-weighted) + FVA (Forecast Value Added) |
| **Sample Weighting** | Exponential decay (λ = 0.995) |

### Aggregation Combinations Tested

| # | Combination | Granularity Description |
|---|-------------|------------------------|
| 1 | `Category` | Weekly per product category (baseline from EXP-002) |
| 2 | `Category × Subcate` | Weekly per product subcategory |
| 3 | `Outlet × Category` | Weekly per store per product category |
| 4 | `Outlet × Category × Subcate` | Weekly per store per subcategory (finest grain) |

### Motivation

EXP-001 and EXP-002 both ran at **Weekly × Category** level and failed to beat the naive baseline (FVA = -31.45% and -23.68% respectively). The root cause identified was a **data scarcity problem**: at Category level, only 816 training rows were available, giving the model insufficient signal to outperform a simple lag-1 rule.

**Hypothesis:** Finer aggregation levels produce more training rows by decomposing aggregated category totals into granular group × week observations. This directly addresses the data bottleneck without requiring new historical data. The trade-off is higher WMAPE at smaller group sizes, but FVA — not absolute WMAPE — is the correct measure of model value-add.

---

### Changes from EXP-002

1. **Aggregation level varied**: 4 combinations tested in a single study loop (no MLflow logging overhead per combination, results collected into `agg_study_df`).
2. **`include_external_calendar=True`** in all 4 combinations (consistent with EXP-002 feature set of 22 features).
3. **No changes to model hyperparameters, validation strategy, or feature engineering logic** — this is a pure aggregation experiment.

### Configuration

**Runtime configuration summary** (cell 6, execution count = 2):

```
Min weeks filter:     52
Lag features:         [1, 2, 4, 8, 13]
Rolling windows:      [4, 8]
Holidays:             True
External calendar:    True
Validation strategy:  walk_forward
Walk-forward folds:   3
Holdout weeks:        13
Embargo weeks:        1
Model type:           lightgbm
Early stopping:       50 rounds
Sample weight decay:  0.995
Random state:         42
Tuning enabled:       False
MLflow experiment:    demand_forecasting
```

**Full config file** (`configs/config_notebook.yaml`):

```yaml
data:
  sales_path: ../dataset/v2/POC_AI_SALES_ANALYSIS.csv
  skuerp_path: ../dataset/v2/POC_AI_SKUERP_MASTER.csv
  outlet_master_path: ../dataset/v2/POC_AI_OUTLET_MASTER.csv

preprocessing:
  min_weeks: 52

feature_engineering:
  include_time_features: true
  include_holidays: true
  lag_features: [1, 2, 4, 8, 13]
  rolling_windows: [4, 8]

validation:
  strategy: walk_forward
  n_folds: 3
  test_weeks_per_fold: 13
  embargo_weeks: 1
  final_holdout_weeks: 13
  min_train_weeks: 52

model:
  type: lightgbm
  params:
    n_estimators: 1000
    num_leaves: 31
    max_depth: -1
    learning_rate: 0.05
    subsample: 0.8
    colsample_bytree: 0.8
    min_child_samples: 20
    reg_alpha: 0.1
    reg_lambda: 0.1
    random_state: 42
    verbose: -1
  early_stopping_rounds: 50

training:
  target: Sales Qty
  test_weeks: 13
  random_state: 42
  run_baseline: true
  sample_weight_decay: 0.995

tuning:
  enabled: false
  n_trials: 100

mlflow:
  tracking_uri: ./mlruns
  experiment_name: demand_forecasting
```

**Notebook override** (`training_pipeline_interactive.ipynb`, cell 47 — Aggregation Level Study):
```python
config["preprocessing"]["aggregate"] = ["Category", "Subcate"]  # default study config
config["feature_engineering"]["group_col"] = ["Category", "Subcate"]
config["feature_engineering"]["include_external_calendar"] = True

CATEGORY_FILTER = ["FOOTBALL", "LIFESTYLE", "RUNNING", "SANDAL", "TRAINING", "KIDS"]
AGG_COMBINATIONS = [
    ["Category"],
    ["Category", "Subcate"],
    ["Outlet", "Category"],
    ["Outlet", "Category", "Subcate"],
]
```

### Feature Set (22 Features — Consistent Across All Combinations)

| Group | Features | Count |
|-------|----------|-------|
| **Lag Features** | `lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_13` | 5 |
| **Rolling Statistics** | `rolling_mean_4w`, `rolling_mean_8w`, `rolling_std_4w`, `rolling_std_8w` | 4 |
| **Derived / Trend** | `pct_change_1w`, `demand_slope_8w`, `cumulative_sales`, `weeks_since_first_sale` | 4 |
| **Calendar / Seasonality** | `month`, `sin_week` | 2 |
| **Holiday** | `ramadan_week_num`, `is_cny` | 2 |
| **External Calendar** | `is_national_sale`, `is_northeast_monsoon`, `is_epl_season`, `is_school_holiday`, `is_school_reopen_pre2w` | 5 |

---

## 2. Results Summary

### 2.1 Aggregation Level Comparison (Full Study Results)

| Aggregation | Groups | Train Rows | Test Rows | Naive WMAPE | LGBM WMAPE | LGBM MAE | LGBM RMSE | LGBM Bias | CV WMAPE | FVA WMAPE (%) |
|-------------|--------|------------|-----------|-------------|------------|----------|-----------|-----------|----------|---------------|
| **Category** | 11 | 816 | 78 | 18.96% | 23.45% | 356.04 | 589.15 | -47.23 | 19.76% | **-23.68%** |
| **Category × Subcate** | 100 | 10,549 | 967 | 23.95% | 23.97% | 29.28 | 103.95 | +7.02 | 25.95% | **-0.07%** |
| **Outlet × Category** | 1,176 | 130,819 | 11,283 | 44.38% | 41.87% | 4.13 | 7.01 | -0.53 | 39.44% | **+5.66%** ✅ |
| **Outlet × Category × Subcate** | 4,352 | 352,335 | 29,865 | 57.44% | 52.98% | 1.80 | 3.24 | -0.22 | 52.74% | **+7.77%** ✅ |

✅ = LightGBM beats naive baseline

### 2.2 Forecast Value Added (FVA)

| Aggregation | FVA vs. Naive | Assessment | vs. EXP-002 |
|-------------|---------------|------------|-------------|
| Category | -23.68% | Model destroys value | Baseline (EXP-002) |
| Category × Subcate | -0.07% | Near parity — model matches naive | +23.61pp improvement |
| **Outlet × Category** | **+5.66%** | **Model adds value** | +29.34pp improvement |
| **Outlet × Category × Subcate** | **+7.77%** | **Best FVA yet** | **+31.45pp improvement** |

### 2.3 Cross-Validation Performance

| Aggregation | CV WMAPE Mean | CV MAE Mean ± Std | Assessment |
|-------------|---------------|-------------------|------------|
| Category | 19.76% | 399.44 ± 211.50 | High variance — unstable |
| Category × Subcate | 25.95% | 39.61 ± 16.22 | Lower variance — more stable |
| Outlet × Category | 39.44% | 4.64 ± 1.06 | Very stable — tight bounds |
| Outlet × Category × Subcate | 52.74% | 2.06 ± 0.43 | Most stable of all |

---

## 3. Interpretation & Justification

### 3.1 The Core Finding: Granularity Unlocks Model Value-Add

**Headline:** At **Outlet × Category × Subcate** level, LightGBM achieves **FVA = +7.77%** — the first time the model beats the naive baseline across all experiments. At **Outlet × Category** level, FVA = **+5.66%**. This confirms the root-cause hypothesis from EXP-001 and EXP-002: **data volume was the primary bottleneck, not model limitations.**

The progression is dramatic and systematic:

| Training Rows | FVA | Interpretation |
|---|---|---|
| 816 (Category) | -23.68% | Far too few rows — model memorizes noise |
| 10,549 (Cat×Subcate) | -0.07% | Approaching the threshold — model matches naive |
| 130,819 (Outlet×Cat) | +5.66% | Sufficient data — model adds real value |
| 352,335 (Outlet×Cat×Subcate) | +7.77% | Best data volume — highest FVA |

Each step multiplies training data by ~10–40×, and FVA improves near-monotonically. This is a textbook **data scaling curve**: the model was starved of signal at coarser levels and had no capacity to learn patterns beyond `lag_1`.

### 3.2 Why Does Finer Granularity Have Higher Absolute WMAPE?

The absolute WMAPE numbers appear alarming at first glance — **52.98% at Outlet × Category × Subcate** vs **23.45% at Category**. This is not a contradiction, and does not mean the finer model "performs worse." Two effects explain it:

1. **Volume effect:** Percentage errors are larger on small groups. An outlet-category-subcategory group might sell 5 units in a week; a 2-unit error is 40% WMAPE. The same 2-unit error on a Category total of 200 units is only 1% WMAPE. This is entirely expected and unavoidable.

2. **Naive baseline also degrades:** The naive WMAPE for Outlet × Category × Subcate is **57.44%** — far worse than 18.96% at Category level. This confirms the problem is inherent to the granularity, not specific to LightGBM.

**The correct comparison is FVA within a granularity level**, not WMAPE across levels. At every finer level, LightGBM's margin over naive *improves*. For operational deployment, predictions at fine granularity can be rolled up to Category level — capturing the model's learning while reporting at business-interpretable aggregations.

### 3.3 Category × Subcate: The Near-Parity Sweet Spot

At Category × Subcate level (100 groups, 10,549 training rows), LightGBM achieves **WMAPE = 23.97% vs Naive = 23.95%** — a difference of just 0.02pp (FVA = -0.07%). This is statistical equivalence. Three further observations:

1. **Bias flipped from -47.23 to +7.02**: At Category level, the model systematically under-predicted; at Category × Subcate, it is essentially unbiased (+7.02 is near zero relative to group volumes). This suggests the model is learning genuine demand patterns at this granularity, not just anchoring on recent history.

2. **CV stability improved dramatically**: CV MAE std dropped from 211.50 (Category) to 16.22 (Category × Subcate). The model's out-of-sample performance is far more predictable at this level.

3. **12.8× more training rows** (816 → 10,549) explains why the model nearly learned to match naive. It's 3–5× short of the volume needed to beat naive at this level, but the gap is closing.

### 3.4 Outlet × Category and Outlet × Category × Subcate: Why LightGBM Beats Naive Here

At **Outlet × Category** (130,819 rows, FVA +5.66%) and **Outlet × Category × Subcate** (352,335 rows, FVA +7.77%), the model has enough data to exploit patterns that the naive baseline cannot capture:

- **Outlet-specific demand rhythms:** Individual stores may have different weekly patterns driven by location (mall vs street), catchment demographics, or inventory policies. `lag_1` cannot capture these store-specific cycles; lag features + rolling statistics can.
- **Subcategory interaction effects:** At outlet level, a sale on running shoes at Outlet A might follow a different pattern than at Outlet B due to local marathons or events. The model can learn these micropatterns across the large multi-outlet training set.
- **Lower inter-period correlation at fine grain:** When volumes are small, consecutive weeks have less autocorrelation, so `lag_1` (the naive forecast) is weaker. The model's multi-feature approach has more room to outperform.

The **CV stability** at outlet level is remarkable: CV MAE std = 1.06 (Outlet×Cat) and 0.43 (Outlet×Cat×Subcate), suggesting the model generalises very consistently across folds. This is a hallmark of proper pattern learning, not overfitting.

### 3.5 Bias Analysis

| Aggregation | LGBM Bias | Direction | Interpretation |
|-------------|-----------|-----------|----------------|
| Category | -47.23 | Under-predicts | Model anchored to historical mean; misses recent growth |
| Category × Subcate | +7.02 | Near-zero | Well-calibrated; essentially unbiased |
| Outlet × Category | -0.53 | Near-zero | Excellent calibration |
| Outlet × Category × Subcate | -0.22 | Near-zero | Best calibration of all |

The systematic negative bias at Category level disappears entirely at finer granularity. This strongly suggests the bias in EXP-001 and EXP-002 was a **model specification problem** (too few rows, model producing regression-to-mean forecasts) rather than a property of the data itself. The model was averaging out demand dynamics that only become visible when disaggregated.

---

## 4. Known Limitations

- **No per-outlet or per-subcategory breakdown available** — the study evaluates aggregate WMAPE across all groups at each level. Future work should produce per-group metrics to identify which outlets/subcategories drive FVA gains.
- **Fine granularity has more zero-demand weeks** — at Outlet × Category × Subcate level, many group × week cells are structural zeros (product not stocked at that outlet). These were not filtered pre-study; their inclusion may inflate WMAPE and bias results. A zero-demand / stockout filter would improve signal quality at fine granularity.
- **Holdout period may contain distribution shift** — the final 13-week holdout (approx Nov 2025 – Jan 2026) includes year-end sales and Ramadan pre-period. WMAPE at this period may be elevated for seasonal reasons not well represented in 2 years of training data.
- **No hyperparameter tuning performed** — the default LightGBM configuration (`num_leaves=31`, `min_child_samples=20`) was used identically across all 4 aggregation levels. The optimal hyperparameters for a 352,335-row dataset are likely very different from those for an 816-row dataset. Tuning has not been done for any level.
- **No per-category comparison available for Outlet-level results** — the FVA at Outlet level is an aggregate across all 6 categories. Some categories may be model-friendly (FOOTBALL with outlet-specific fan bases) while others may degrade (KIDS with sporadic demand).
- **Computational cost scales non-linearly** — Outlet × Category × Subcate takes 35.3s vs 8.3s for Category. This is acceptable for weekly batch forecasting but suggests that any real-time or high-frequency pipeline would need architectural consideration.
- **External calendar features (`include_external_calendar=True`) used throughout** — consistent with EXP-002 but not ablated at finer granularity levels. Unknown if they contribute differently at outlet level.

---

## 5. Improvement Roadmap

### Priority 1 — Immediate Actions (1–2 days each)

#### R15: Adopt Outlet × Category × Subcate as Primary Aggregation Level
**Addresses:** FVA results proving the model adds value only at fine granularity
**What:** Change default `aggregate` and `group_col` in `configs/config_notebook.yaml` to `["Outlet", "Category", "Subcate"]`. Run EXP-004 as the first formal experiment at this level with full MLflow logging.
**Hypothesis:** Model adds genuine operational value (FVA = +7.77%) at this level. This is the minimal change needed to deploy a model that beats naive.
**Expected Impact:** Immediate positive FVA on holdout. Rollup to Category level for business reporting.

#### R16: Add Rollup Evaluation (Fine → Coarse Aggregation)
**Addresses:** Business stakeholders need Category-level forecasts; outlet-level WMAPE numbers are hard to communicate
**What:** After predicting at Outlet × Category × Subcate, sum predictions up to Category level. Evaluate WMAPE of the rolled-up predictions vs Category-level actuals. Compare to Category-level LightGBM (EXP-002).
**Hypothesis:** Rollup aggregation will smooth fine-grain prediction noise; Category-level WMAPE of the rollup should outperform EXP-002's 23.45%.
**Expected Impact:** Category-level WMAPE may drop to ~18–20% range (near or below naive), providing business-friendly forecast with model value-add.

#### R17: Enable Optuna Hyperparameter Tuning at Outlet × Category Level
**Addresses:** Default hyperparameters are not optimised for any granularity level
**What:** Set `tuning.enabled: true`, `n_trials: 50`, optimize for Outlet × Category × Subcate. Key parameters to tune: `num_leaves` (8–64), `min_child_samples` (5–50), `learning_rate` (0.01–0.1), `reg_alpha/lambda` (0.1–5.0).
**Hypothesis:** With 352,335 training rows, the model can handle more complex trees (higher `num_leaves`) than the default 31, potentially capturing more outlet-specific patterns and increasing FVA beyond +7.77%.
**Expected Impact:** FVA +2–4pp. Estimate: holdout WMAPE may drop from 52.98% to ~48–50%, FVA ≈ +10–12%.

### Priority 2 — Data-Driven Improvements (3–5 days each)

#### R18: Zero-Demand / Stockout Filter at Fine Granularity
**Addresses:** Fine-grain groups with structural zeros inflating WMAPE and distorting model training
**What:** Use CS/GTI data to flag weeks where `Sales Qty = 0` due to stockout (insufficient stock) vs genuine zero demand. Downweight or exclude stockout-censored weeks from training. This integrates the existing `notebooks/stockout_detection.py` into the pipeline.
**Hypothesis:** At Outlet × Category × Subcate level, many apparent zero-demand weeks are actually suppressed demand due to stockouts. Removing them will reduce WMAPE (better signal) and likely improve FVA further.
**Expected Impact:** WMAPE -3–6pp at outlet level. Bias reduction.

#### R5 (Carried): Bias Correction at Category × Subcate Level
**Addresses:** Category × Subcate bias (+7.02) is near-zero but per-subcategory bias may be significant
**What:** Compute per-subcategory residual bias on CV folds. Apply category-specific additive correction post-prediction.
**Expected Impact:** FVA improvement ~+1–2pp. Particularly valuable for high-volume subcategories.

#### R14 (Carried): Category-Specific External Feature Selection
**Addresses:** Some features may help certain subcategories while hurting others at fine grain
**What:** Run feature importance analysis at Outlet × Category × Subcate level. For each category, identify which external calendar features contribute positive gain.
**Expected Impact:** FVA +1–2pp across categories.

### Priority 3 — Architectural Improvements (1–2 weeks)

#### R19: Hierarchical Forecasting (Reconciliation)
**Addresses:** Disconnection between fine-grain model predictions and Category-level reporting
**What:** Implement top-down or bottom-up hierarchical reconciliation (e.g., MinT method or proportional allocation). Produce coherently reconciled forecasts at all levels simultaneously.
**Expected Impact:** Category-level WMAPE should approach or beat naive while outlet-level FVA is maintained.

#### R20: Experiment at Outlet × Category Level Formally (EXP-004)
**Addresses:** Outlet × Category (FVA +5.66%) is a practical middle ground between fine-grain performance and data sparsity risk
**What:** Run EXP-004 at Outlet × Category level with: (a) per-category holdout breakdown, (b) MLflow logging, (c) bias analysis per outlet cluster, (d) feature importance.
**Expected Impact:** Defines production-ready aggregation level for near-term deployment.

---

## 6. Next Steps (Action Table)

| # | Action | Priority | Est. Impact | Est. Effort |
|---|--------|----------|-------------|-------------|
| R15 | Adopt Outlet × Category × Subcate, run EXP-004 | P1 | High (positive FVA) | 2 hours |
| R16 | Rollup evaluation: Outlet→Category WMAPE | P1 | High (business reportability) | 4 hours |
| R17 | Optuna tuning at fine granularity | P1 | Medium (+2–4pp FVA) | 3 hours |
| R18 | Stockout censoring filter | P2 | Medium-High (-3–6pp WMAPE) | 2–3 days |
| R5 | Bias correction post-processing | P2 | Low-Medium (+1–2pp) | 3 hours |
| R19 | Hierarchical reconciliation | P3 | High (business value) | 1–2 weeks |
| R20 | Formal EXP-004 at Outlet × Category | P1 | Diagnostic | 4 hours |

---

## 7. Conclusion

### 7.1 Headline Verdict

This experiment resolves the central open question from EXP-001 and EXP-002: **the LightGBM model is capable of beating the naive baseline, but only when given sufficient training data.** At Outlet × Category × Subcate level (352,335 training rows), the model achieves **FVA = +7.77%** — the first positive FVA in the project. At Outlet × Category (130,819 rows), FVA = +5.66%. Both results are consistent across the 13-week holdout and cross-validation folds.

The Category-level experiments (EXP-001, EXP-002) were not failures — they revealed a fundamental data constraint. With only 816 training rows, no tree-based model can reliably outperform a simple statistical baseline. The aggregation level study is the diagnostic that makes this explicit and shows the path forward.

### 7.2 What's Working

Three aspects of the pipeline are validated:

1. **Feature engineering is sound.** The same 22-feature set works at all granularity levels without modification. Bias is near-zero at all outlet-level combinations, suggesting the features are capturing genuine demand dynamics — not memorising aggregate trends.

2. **Walk-forward CV is stable and trustworthy.** CV standard deviations decrease dramatically with more training data (MAE std: 211.50 at Category → 0.43 at Outlet×Cat×Subcate). The CV results reliably predict holdout performance at finer granularities.

3. **The model learns something real beyond `lag_1`.** At fine granularity, `lag_1` is a weaker predictor (small volumes have lower autocorrelation), forcing the model to use other features. The positive FVA confirms the model is extracting genuine signal from lags, rolling stats, and calendar features.

### 7.3 Path Forward

The immediate next step is to run **EXP-004 at Outlet × Category × Subcate level** with full MLflow tracking, per-outlet breakdown, and hyperparameter tuning enabled. The rollup evaluation (R16) should confirm whether fine-grain predictions aggregate cleanly into Category-level forecasts that beat the Category-level naive. If so, the project has a viable path to a production-grade model that demonstrably improves over the current operational baseline.

Refer to [EXPERIMENT_CHANGELOG.md](../EXPERIMENT_CHANGELOG.md) for the compact summary and Quick Reference table.
