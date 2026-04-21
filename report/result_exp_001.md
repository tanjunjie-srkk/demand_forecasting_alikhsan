# Baseline Experiment Results — v1.0

> **Experiment:** EXP-001 — Baseline LightGBM on Weekly Category-Level Forecasting  
> **Date:** 29 March 2026  
> **Author:** Tan Jun Jie  
> **Pipeline Version:** 2.0 (Post Stage 2 Feature Study)  
> **Status:** Completed — Baseline Established

---

## 1. Experiment Setup

| Parameter | Value |
|-----------|-------|
| **Aggregation Level** | Weekly × Category |
| **Target Variable** | `Sales Qty` (weekly unit sales) |
| **Model** | LightGBM (n_estimators=1000, early_stopping=50) |
| **Baselines** | Naive (lag-1), Seasonal Naive (lag-52) |
| **Validation** | Walk-forward CV (3 expanding-window folds, 1-week embargo) |
| **Holdout** | Final 13 weeks (unseen) |
| **Feature Count** | 17 (validated Tier 1 + Tier 2 from Stage 2) |
| **Forecastable Categories** | 11 (BASKETBALL, FOOTBALL, FREE GIFT, KIDS, LIFESTYLE, OTHER, OUTDOOR, RUGBY, RUNNING, SANDAL, TRAINING) |
| **Training Rows** | 1,362 (weekly × category observations) |
| **Holdout Rows** | 129 |
| **Primary Metric** | WMAPE (volume-weighted) |
| **Sample Weighting** | Exponential decay (λ = 0.995) — recent weeks weighted higher |

### Configuration

**Runtime configuration summary** (printed by pipeline notebook):

```
Min weeks filter:     52
Lag features:         [1, 2, 4, 8, 13]
Rolling windows:      [4, 8]
Holidays:             True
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
  baseline_run_name: baseline_naive
  model_run_name: lightgbm_v1
  summary_run_name: experiment_summary

tuning:
  enabled: false
  n_trials: 100

mlflow:
  tracking_uri: ./mlruns
  experiment_name: demand_forecasting
  run_description: >
    LightGBM with validated 17-feature set (Tier 1+2).
    Weekly Category-level demand forecasting.
    Walk-forward CV (3 folds) + 13-week final hold-out.
```

### Feature Set (17 Validated Features)

These 17 features survived the Stage 2 feature study process (55 candidates → 17 retained):

| Group | Features | Count |
|-------|----------|-------|
| **Lag Features** | `lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_13` | 5 |
| **Rolling Statistics** | `rolling_mean_4w`, `rolling_mean_8w`, `rolling_std_4w`, `rolling_std_8w` | 4 |
| **Derived / Trend** | `pct_change_1w`, `demand_slope_8w`, `cumulative_sales`, `weeks_since_first_sale` | 4 |
| **Calendar / Seasonality** | `month`, `sin_week` | 2 |
| **Holiday** | `is_ramadan`, `is_cny` | 2 |

**Rationale for 17 (vs. Stage 2's 12 Tier 1+2):** The automated tier filter was overly aggressive in rejecting correlated lag features. Tree-based models (LightGBM) handle collinearity natively via split-based feature selection, so we manually retained representative lags from each correlated cluster (e.g., both `lag_4` and `lag_8` were kept despite ρ > 0.9 because they capture different demand memory horizons — monthly vs. bi-monthly).

---

## 2. Results Summary

### 2.1 Model Comparison (Holdout — Final 13 Weeks)

| Model | MAE | WMAPE | RMSE | Bias |
|-------|-----|-------|------|------|
| **Naive (lag-1)** | **180.66** | **19.60%** | 483.38 | -24.36 |
| Seasonal Naive (lag-52) | 180.66 | 19.60% | 483.38 | -24.36 |
| LightGBM v1 (holdout) | 237.48 | 25.77% | **472.96** | -59.80 |
| LightGBM (CV mean ± std) | 293.09 ± 116.27 | 23.89% ± 7.45% | 526.77 ± 252.82 | -25.93 ± 18.75 |

### 2.2 Forecast Value Added (FVA)

| Metric | FVA vs. Naive |
|--------|---------------|
| WMAPE | **-31.45%** (model is worse) |
| MAE | **-31.45%** (model is worse) |

### 2.3 Cross-Validation Fold Breakdown

| Fold | MAE | WMAPE | Bias |
|------|-----|-------|------|
| Fold 1 (earliest window) | 457.34 | 34.41% | -0.83 |
| Fold 2 | 204.27 | 18.13% | -45.87 |
| Fold 3 (most recent window) | 217.66 | 19.13% | -31.10 |

### 2.4 Per-Category Holdout Performance

| Category | Weeks | Total Qty | Avg/Week | MAE | WMAPE | Bias | Assessment |
|----------|-------|-----------|----------|-----|-------|------|------------|
| FOOTBALL | 13 | 34,591 | 2,661 | 374.37 | **14.07%** | -219.68 | Good |
| LIFESTYLE | 13 | 41,099 | 3,161 | 939.72 | **29.72%** | +333.52 | Moderate |
| RUNNING | 13 | 15,843 | 1,219 | 331.23 | **27.18%** | -105.83 | Moderate |
| SANDAL | 13 | 11,575 | 890 | 193.84 | **21.77%** | -129.36 | Acceptable |
| TRAINING | 13 | 9,035 | 695 | 148.54 | **21.37%** | -143.74 | Acceptable |
| KIDS | 13 | 5,489 | 422 | 121.73 | **28.83%** | -81.28 | Moderate |
| BASKETBALL | 13 | 566 | 44 | 64.14 | **147.32%** | -64.14 | Poor — low vol |
| OUTDOOR | 13 | 454 | 35 | 64.96 | **186.01%** | -64.96 | Poor — low vol |
| FREE GIFT | 12 | 194 | 16 | 56.94 | **352.21%** | -56.94 | Poor — sporadic |
| RUGBY | 13 | 33 | 2.5 | 65.40 | **2,576.49%** | -65.40 | Unforecastable |

### 2.5 Feature Importance (LightGBM Split-Based)

| Rank | Feature | Splits | Interpretation |
|------|---------|--------|----------------|
| 1 | `lag_1` | 346 | Dominant — last week is strongest signal |
| 2 | `lag_13` | 154 | Quarterly memory |
| 3 | `lag_4` | 151 | Monthly memory |
| 4 | `pct_change_1w` | 139 | Week-over-week momentum |
| 5 | `sin_week` | 129 | Annual seasonality proxy |
| 6 | `lag_8` | 117 | Bi-monthly memory |
| 7 | `rolling_mean_4w` | 104 | Short-term trend |
| 8 | `rolling_mean_8w` | 102 | Medium-term trend |
| 9 | `rolling_std_4w` | 102 | Volatility signal |
| 10 | `demand_slope_8w` | 90 | Trend direction |
| 11 | `rolling_std_8w` | 86 | Medium-term volatility |
| 12 | `lag_2` | 84 | Bi-weekly memory |
| 13 | `weeks_since_first_sale` | 79 | Product lifecycle stage |
| 14 | `cumulative_sales` | 64 | Category maturity |
| 15 | `month` | 53 | Calendar effect |
| 16 | `is_ramadan` | 0 | No contribution |
| 17 | `is_cny` | 0 | No contribution |

---

## 3. Interpretation & Justification

### 3.1 The Model Underperforms vs. Naive Baseline

This is the headline finding: **LightGBM's holdout WMAPE (25.77%) is worse than the naive baseline (19.60%)**, yielding a negative FVA of -31.45%. In forecasting practice, a negative FVA means the ML model *destroys value* compared to simply repeating last week's sales.

**My hypothesis for why this happens:**

1. **The naive bar is deceptively high.** A naive WMAPE of ~20% at weekly category-level means week-to-week sales patterns at Al-Ikhsan are reasonably stable. When the underlying signal is already well-captured by "last week repeats," there is very little incremental signal for a complex model to learn. This is common in steady-state retail with no strong promotions or seasonality.

2. **Only ~1 year of history.** The seasonal naive baseline (lag-52) produces *identical* results to the naive (lag-1), confirming that the holdout period's lag-52 values fall outside the available data window. This means the model has zero completed seasonal cycles to learn from — a fundamental limitation.

3. **11 categories is extremely few for a tree model.** LightGBM excels when it can cross-learn patterns across hundreds or thousands of time series. With only 11 categories, the model has limited ability to generalise. It memorises training patterns and adds noise during inference.

### 3.2 Low-Volume Categories Are Poisoning Aggregate Metrics

Four categories (RUGBY, FREE GIFT, BASKETBALL, OUTDOOR) average fewer than 50 units/week. These are essentially **random noise** — a 2.5 units/week category (RUGBY) can never be meaningfully forecasted at the weekly level.

If we exclude these 4 categories and recompute WMAPE only on the remaining 7 high-volume categories:
- FOOTBALL: 14.07%, TRAINING: 21.37%, SANDAL: 21.77%, RUNNING: 27.18%, KIDS: 28.83%, LIFESTYLE: 29.72%
- These are all within the **14–30% range**, which is considered acceptable-to-moderate for weekly retail fashion/sportswear forecasting.

**Thought:** The aggregate WMAPE is misleading here. The model's per-category performance on high-volume categories is actually usable — the aggregate is dragged up by categories that contribute < 1% of total volume but produce > 100% WMAPE.

### 3.3 Feature Importance Tells a Coherent Story

The feature importance ranking is **domain-sensible**:

- **`lag_1` dominates (346 splits)** — this is expected. In stable weekly retail, what sold last week is the strongest predictor of this week. However, this also explains why the model struggles to beat naive: the most important feature *is* the naive prediction itself.
- **`lag_13` and `lag_4` are strong** — the model is learning quarterly and monthly demand patterns, which is encouraging because it shows temporal structure exists.
- **`pct_change_1w` and `sin_week` contribute meaningfully** — momentum and annual cyclicality are real signals.
- **`is_ramadan` and `is_cny` have zero importance** — this is the most actionable finding. Two hypotheses:
  - (a) The holiday features are binary flags with too few positive instances in the training data (Ramadan occurs once/year, CNY once/year) — with only ~1 year of data, the model sees at most 1 occurrence and can't learn a pattern.
  - (b) The Ramadan window (4 weeks before Hari Raya) may not align with Al-Ikhsan's actual demand surge timing. Sports retail is different from food/fashion — the spending pattern around Raya may be more diffuse.

### 3.4 Systematic Negative Bias

The model's holdout bias is **-59.80** (vs. the naive baseline's -24.36). This means the model systematically *under-predicts* by ~60 units per category per week on average.

**Implication for supply chain:** If this model were deployed for replenishment ordering, it would chronically under-order, leading to stockouts. The bias is particularly dangerous for high-volume categories: FOOTBALL has bias of -219.68 (under-predicting by 220 units/week from a base of ~2,660/week).

**Counter-observation:** LIFESTYLE is the one category with **positive bias (+333.52)**, meaning the model over-predicts. This aligns with LIFESTYLE being the highest-volume category (41K units in 13 weeks) and potentially showing demand deceleration that the model hasn't captured.

### 3.5 CV Instability

The CV fold results show high variability:
- Fold 1 (earliest, smallest training window): WMAPE 34.41%
- Fold 2: WMAPE 18.13%
- Fold 3 (most recent): WMAPE 19.13%

The WMAPE standard deviation of 7.45% against a mean of 23.89% gives a coefficient of variation (CV) of ~31%. Fold 1 is dramatically worse because the earliest fold has the least training data (expanding window starts small). Folds 2 and 3 are much closer to the naive baseline, suggesting that **with more training data, the model improves substantially**.

**Thought:** This is actually an encouraging sign — it means data volume, not model architecture, is the bottleneck. Adding more historical data should naturally improve performance.

### 3.6 Actual vs. Predicted Plot Analysis

The scatter plot (actual vs. predicted on holdout) shows:
- Points cluster well along the diagonal for low-to-mid volume predictions (0–2,000 units).
- Systematic under-prediction for high-volume weeks (3,000–6,500 actual vs. 2,500–4,500 predicted) — the model "compresses" towards the mean.
- The residual histogram is approximately normal but left-skewed (mean bias = -59.8), confirming the systematic under-estimation.

This compression behavior is classic for tree models with insufficient depth or leaf samples — the model averages high-demand observations with moderate ones, pulling extreme predictions towards the center.

---

## 4. Key Observations & Takeaways

| # | Observation | Severity | Actionable? |
|---|------------|----------|-------------|
| 1 | LightGBM WMAPE (25.77%) > Naive (19.60%) — negative FVA | **Critical** | Yes — model needs improvement before deployment |
| 2 | Seasonal naive = naive (identical results) | **High** | Indicates < 1 year of usable seasonal data |
| 3 | 4 of 11 categories are noise (< 50 units/week) | **High** | Filter or aggregate these categories |
| 4 | Holiday features (`is_ramadan`, `is_cny`) have zero importance | **Medium** | Re-examine holiday window definition or remove |
| 5 | Systematic under-prediction (Bias = -59.80) | **Medium** | Investigate bias correction or asymmetric loss |
| 6 | CV Fold 1 is dramatically worse than Folds 2–3 | **Medium** | More training data would help; min_train_weeks may need increase |
| 7 | High-volume categories perform acceptably (14–30% WMAPE) | **Positive** | Model adds partial value for some segments |
| 8 | `lag_1` dominates feature importance (2.5× next feature) | **Info** | Expected — confirms stable week-to-week demand |

---

## 5. Recommendation Plan — Improving Pipeline Accuracy

Based on the baseline results, I propose the following prioritised improvement roadmap. Each recommendation is linked to a specific observation from the results above.

### Priority 1 — Quick Wins (1–2 days each)

#### R1: Filter Non-Forecastable Categories
**Addresses:** Observation #3  
**What:** Introduce a minimum volume threshold (e.g., ≥ 50 units/week average, or ≥ 2,600 units over the 13-week holdout). Exclude RUGBY (~2.5/wk), FREE GIFT (~16/wk), BASKETBALL (~44/wk), OUTDOOR (~35/wk) from the LightGBM training. Either:
- (a) Exclude them entirely and default to naive for those categories, or
- (b) Merge them into an "OTHER" bucket.

**Expected Impact:** Aggregate WMAPE should drop from 25.77% to approximately 20–23% just by removing the noise categories from the evaluation denominator. The model's training will also improve because it won't waste splits trying to fit noise patterns.

**Hypothesis:** These low-volume categories have high variance relative to their mean (coefficient of variation > 100%). No historical pattern-based model can reliably forecast them. A naive or business-rule approach is more appropriate.

#### R2: Volume-Weighted Evaluation Overhaul
**Addresses:** Observation #3, #7  
**What:** Change the primary reporting metric from category-averaged WMAPE to a **global WMAPE** (sum of all absolute errors / sum of all actual values across all categories). Currently, RUGBY's 2,576% WMAPE counts equally with FOOTBALL's 14.07%, which is misleading.

**Expected Impact:** The global WMAPE will better reflect the model's actual business value, since FOOTBALL + LIFESTYLE alone represent ~63% of total volume.

#### R3: Remove Zero-Importance Holiday Features
**Addresses:** Observation #4  
**What:** Remove `is_ramadan` and `is_cny` from the feature set. They consume model complexity without contributing. Re-introduce them only when 2+ years of holiday cycles are available.

**Expected Impact:** Marginal improvement via reduced noise. More importantly, this simplifies the pipeline.

### Priority 2 — Data-Driven Improvements (3–5 days each)

#### R4: Acquire More Historical Data
**Addresses:** Observation #2, #6  
**What:** Request 2–3 years of sales history from Al-Ikhsan's data warehouse. This is the single most impactful change.

**Rationale / Hypothesis:** With only ~1 year, the model has:
- Zero completed seasonal cycles → can't learn Ramadan/CNY/back-to-school effects
- Limited training data for early CV folds → Fold 1's high WMAPE (34.4%) vs Folds 2–3 (~18–19%)
- No seasonal naive benchmark to compare against

With 2+ years, the seasonal naive would become a meaningful benchmark, holiday features would have enough positive instances to learn from, and CV folds would all have sufficient training data.

**Expected Impact:** Based on the CV fold trend (Fold 1: 34.4% → Fold 3: 19.1%), doubling the data volume could bring LightGBM WMAPE below the naive baseline.

#### R5: Bias Correction Post-Processing
**Addresses:** Observation #5  
**What:** Apply a simple additive or multiplicative bias correction to the model's predictions:
- Option A: Add the mean bias (+59.8) to all predictions.
- Option B: Train a thin recalibration layer on the CV residuals.
- Option C: Use quantile regression (LightGBM objective = `quantile`, alpha = 0.55) to naturally shift the prediction distribution upward.

**Hypothesis:** The systematic under-prediction is likely caused by the sample weighting (recent weeks weighted higher via exponential decay) combined with possible demand growth trends. If the most recent weeks have higher sales than historical average, the model trained on the full history will be biased downward.

**Expected Impact:** Could reduce WMAPE by 2–4 percentage points by eliminating the systematic component of the error.

#### R6: Category-Specific Models
**Addresses:** Observation #1, #7  
**What:** Instead of one global LightGBM model trained on all categories together, train separate models for each high-volume category. This allows each model to specialize in its category's unique demand patterns.

**Hypothesis:** The global model forces all categories to share the same tree structures. FOOTBALL's demand pattern (high volume, stable) differs fundamentally from KIDS (moderate, seasonal) and LIFESTYLE (high volume, volatile). Separate models eliminate cross-category interference.

**Trade-off:** Fewer training samples per model (~120–130 rows per category). This might not be viable until more historical data is available. Consider a **hierarchical approach**: global model as fallback, category-specific model used only when sufficient data exists.

### Priority 3 — Architectural Exploration (1–2 weeks each)

#### R7: Simpler Models First
**What:** Before tuning LightGBM further, establish baselines with:
- **Exponential Smoothing (ETS)** — Holt-Winters with additive/multiplicative seasonality
- **ARIMA / Auto-ARIMA** — per-category univariate models
- **Linear Regression** with the same 17 features

**Hypothesis:** On short time series (< 2 years) with only 11 categories, statistical models that explicitly model level/trend/seasonality may outperform tree-based ML models. LightGBM's strength is cross-series learning, which is limited here.

**Expected insight:** If ETS/ARIMA beats LightGBM, it confirms the issue is data volume, not feature engineering.

#### R8: Feature Engineering Iteration
**What:** Explore additional feature engineering:
- **Interaction features:** `lag_1 × sin_week` (seasonally adjusted lag)
- **Category embeddings:** Target-encode category as a numeric feature for the global model
- **Promotion/markdown features:** If Al-Ikhsan's marketing calendar data becomes available
- **Day-of-month effects:** Pay-day effects (Malaysian salary cycle around 25th–28th)
- **Trend decomposition residuals:** STL decomposition → use residual component as feature

**Hypothesis:** The current feature set is purely autoregressive (lags, rolling stats). Adding interaction terms and external signals could provide the incremental lift needed to beat naive.

#### R9: Hyperparameter Tuning with Optuna
**What:** The tuner module (`src/training/tuner.py`) was built but disabled in this baseline run. Enable it with:
- 100 trials, TPE sampler
- Search space: `num_leaves` [15–150], `learning_rate` [0.01–0.3], `min_child_samples` [5–50], `feature_fraction` [0.5–1.0], `lambda_l1` [0–10], `lambda_l2` [0–10]

**Hypothesis:** The current default parameters (num_leaves=31, learning_rate=0.05) may be too conservative. Higher num_leaves could help capture the high-volume categories' patterns, while stronger regularization could prevent overfitting on low-volume ones.

**Caution:** Tuning should come *after* fixing the data issues (R1, R4). Tuning on a flawed dataset will just overfit to the noise.

#### R10: Explore SKU-Level Aggregation
**What:** Revisit the decision to model at category level. At SKU level, the model would have hundreds of time series to cross-learn from, which is LightGBM's sweet spot.

**Trade-off:** Individual SKU series are much noisier and sparser. A **hierarchical reconciliation approach** (model at SKU level, reconcile to category level) could combine the best of both worlds.

### Priority 4 — Advanced Methods (Research / Long-Term)

#### R11: Temporal Fusion Transformer (TFT)
**What:** The project has existing TFT notebook experiments (`note/TFT-model.ipynb`). TFT is designed for multi-horizon forecasting with known/unknown future inputs and can handle short histories via transfer learning.

**When:** Only pursue after R4 (more data) is completed. TFT with < 1 year of data is unlikely to outperform simple baselines.

#### R12: Ensemble / Stacking
**What:** Combine naive baseline, ETS, and LightGBM in a simple average or weighted ensemble. In forecasting, ensembles almost always improve over individual models.

**Expected Impact:** A simple 50/50 blend of naive + LightGBM would give WMAPE ≈ 22.5% — already better than LightGBM alone, though still slightly worse than pure naive. A learned weighting (e.g., optimise blend on CV) could potentially beat naive.

---

## 6. Next Steps (Immediate Action Items)

| # | Action | Owner | Priority | Est. Impact |
|---|--------|-------|----------|-------------|
| 1 | Implement R1 (filter non-forecastable categories) | DS | P1 | WMAPE −3-5pp |
| 2 | Implement R2 (global WMAPE metric) | DS | P1 | Better reporting |
| 3 | Implement R3 (remove holiday features) | DS | P1 | Marginal |
| 4 | Request 2+ years of sales history from client | PM/DS | P2 | WMAPE −5-10pp |
| 5 | Implement R5 (bias correction) | DS | P2 | WMAPE −2-4pp |
| 6 | Run R7 (ETS/ARIMA baselines) | DS | P3 | Diagnostic |
| 7 | Run R9 (Optuna tuning) after R1 | DS | P3 | WMAPE −1-3pp |
| 8 | Update plan.md with revised strategy | DS | P1 | Documentation |

---

## 7. Conclusion

This baseline experiment establishes the performance floor. The LightGBM model in its current form does **not** beat the naive baseline (FVA = -31.45%), making it unsuitable for production deployment.

However, the results are **not discouraging** from a data science perspective:
1. The pipeline infrastructure is solid — walk-forward CV, proper data leakage prevention, comprehensive metrics.
2. High-volume categories individually achieve acceptable WMAPE (14–30%).
3. The CV fold trend shows clear improvement with more training data.
4. Feature importance is domain-sensible and leak-free.

The path forward is **data-driven, not model-driven**: acquire more history, filter noise categories, fix the evaluation framework, then iterate on model complexity. The quick wins (R1–R3) can be implemented immediately and should bring the reported performance much closer to acceptable levels.

---

*This document will be updated after each subsequent experiment iteration. See `EXPERIMENT_CHANGELOG.md` for the running log of all changes.*
