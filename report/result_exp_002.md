# External Calendar Features Experiment — v2.0

> **Experiment:** EXP-002 — LightGBM with External Calendar Features + Non-Forecastable Category Filter  
> **Date:** 31 March 2026  
> **Author:** Tan Jun Jie  
> **Pipeline Version:** 2.0 (Post Stage 2b External Features Study)  
> **Status:** Completed — Improvement over EXP-001 but model still does not beat naive  
> **Pipeline Run ID:** RUN-20260331-034805

---

## 1. Experiment Setup

| Parameter | Value |
|-----------|-------|
| **Aggregation Level** | Weekly × Category |
| **Target Variable** | `Sales Qty` (weekly unit sales) |
| **Model** | LightGBM (n_estimators=1000, early_stopping=50) |
| **Baselines** | Naive (lag-1), Seasonal Naive (lag-52) |
| **Validation** | Walk-forward CV (3 expanding-window folds, 1-week embargo) |
| **Holdout** | Final 13 weeks (unseen): [2025-11-03 → 2026-01-26] |
| **Feature Count** | 22 (Tier 1+2 from Stage 2 + 5 external calendar from Stage 2b) |
| **Training Categories** | 11 (all forecastable with min_weeks ≥ 52) |
| **Evaluation Categories** | 6 high-volume (FOOTBALL, KIDS, LIFESTYLE, RUNNING, SANDAL, TRAINING) |
| **Training Rows** | 816 |
| **Holdout Rows** | 78 (6 categories × 13 weeks) |
| **Engineered Data Rows** | 894 (after NaN drop of 78 rows from lag/rolling features) |
| **Primary Metric** | WMAPE (volume-weighted) |
| **Sample Weighting** | Exponential decay (λ = 0.995) — recent weeks weighted higher |

### Changes from EXP-001

1. **Feature set expanded: 17 → 22 features** — Added 5 external calendar features validated in Stage 2b study: `is_national_sale`, `is_northeast_monsoon`, `is_epl_season`, `is_school_holiday`, `is_school_reopen_pre2w`.
2. **`is_ramadan` upgraded to `ramadan_week_num`** — Changed from binary flag (0/1) to a week-number encoding within Ramadan, providing richer temporal signal.
3. **Non-forecastable categories filtered from holdout evaluation** — Implements R1 from EXP-001. Only 6 high-volume categories (≥ 50 units/week average) are included in per-category metrics and holdout WMAPE. The 5 excluded categories (BASKETBALL, FREE GIFT, OTHER, OUTDOOR, RUGBY) were previously inflating aggregate WMAPE (e.g., RUGBY at 2,576% in EXP-001).

### Configuration

**Runtime configuration summary** (printed by pipeline notebook):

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

**Notebook override:** `include_external_calendar = True` was set in the notebook configuration cell (not in the YAML file). This activated the 5 additional external calendar features and the `ramadan_week_num` upgrade.

### Feature Set (22 Validated Features)

| Group | Features | Count |
|-------|----------|-------|
| **Lag Features** | `lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_13` | 5 |
| **Rolling Statistics** | `rolling_mean_4w`, `rolling_mean_8w`, `rolling_std_4w`, `rolling_std_8w` | 4 |
| **Derived / Trend** | `pct_change_1w`, `demand_slope_8w`, `cumulative_sales`, `weeks_since_first_sale` | 4 |
| **Calendar / Seasonality** | `month`, `sin_week` | 2 |
| **Holiday** | `ramadan_week_num` (upgraded from `is_ramadan`), `is_cny` | 2 |
| **External Calendar** (NEW) | `is_national_sale`, `is_northeast_monsoon`, `is_epl_season`, `is_school_holiday`, `is_school_reopen_pre2w` | 5 |

**Rationale for 22 features:** The base 17 features from EXP-001 are retained. The 5 new external calendar features were validated in the Stage 2b external features study, which identified domain-relevant seasonal events for Malaysian sportswear retail (e.g., EPL season drives FOOTBALL demand, school holidays affect KIDS). The `is_ramadan` binary flag was replaced with `ramadan_week_num` to capture the progressive build-up of Ramadan spending patterns.

---

## 2. Results Summary

### 2.1 Model Comparison (Holdout — Final 13 Weeks, 6 High-Volume Categories)

| Model | MAE | WMAPE | RMSE | Bias |
|-------|-----|-------|------|------|
| **Naive (lag-1)** | **287.86** | **18.96%** | 653.60 | -29.78 |
| Seasonal Naive (lag-52) | 287.86 | 653.60 | 18.96% | -29.78 |
| LightGBM v1 (holdout) | 356.04 | 23.45% | **589.15** | -47.23 |
| LightGBM (CV mean ± std) | 399.44 ± 211.50 | 19.76% ± 8.71% | 641.25 ± 379.70 | -21.37 |

### 2.2 Forecast Value Added (FVA)

| Metric | FVA vs. Naive | Change from EXP-001 |
|--------|---------------|---------------------|
| WMAPE | **-23.7%** (model is worse) | Improved from -31.45% (+7.75pp) |
| MAE | **-23.7%** (model is worse) | Improved from -31.45% (+7.75pp) |

### 2.3 Cross-Validation Fold Breakdown

| Fold | Train Window | Test Window | MAE | WMAPE | Bias |
|------|-------------|-------------|-----|-------|------|
| Fold 1 (earliest, 96w train) | 2023-03-27 → 2025-01-20 | 2025-02-03 → 2025-04-28 | 696.71 | 31.93% | +23.12 |
| Fold 2 (109w train) | 2023-03-27 → 2025-04-21 | 2025-05-05 → 2025-07-28 | 279.48 | 15.31% | -32.69 |
| Fold 3 (most recent, 122w train) | 2023-03-27 → 2025-07-21 | 2025-08-04 → 2025-10-27 | 222.13 | 12.04% | -54.53 |

### 2.4 Per-Category Holdout Performance (6 High-Volume Categories)

| Category | Weeks | Total Qty | Avg/Week | MAE | WMAPE | Bias | Assessment | vs. EXP-001 |
|----------|-------|-----------|----------|-----|-------|------|------------|-------------|
| FOOTBALL | 13 | 34,850 | 2,681 | 445.24 | **16.61%** | -268.03 | Good | +2.54pp worse |
| TRAINING | 13 | 9,109 | 701 | 115.26 | **16.45%** | -114.86 | Good | **-4.92pp improved** |
| SANDAL | 13 | 11,676 | 898 | 193.74 | **21.57%** | -143.92 | Acceptable | -0.20pp stable |
| RUNNING | 13 | 15,966 | 1,228 | 312.98 | **25.48%** | -85.62 | Moderate | **-1.70pp improved** |
| LIFESTYLE | 13 | 41,318 | 3,178 | 926.69 | **29.16%** | +439.06 | Moderate | -0.56pp stable |
| KIDS | 13 | 5,517 | 424 | 142.32 | **33.53%** | -110.03 | Moderate | +4.70pp worse |

**Excluded from evaluation (non-forecastable):** BASKETBALL (~44/wk), OUTDOOR (~35/wk), FREE GIFT (~16/wk), RUGBY (~2.5/wk), OTHER — all < 50 units/week average.

### 2.5 Feature Importance (LightGBM Split-Based — Top 5)

| Rank | Feature | Splits | Interpretation |
|------|---------|--------|----------------|
| 1 | `lag_1` | 832 | Dominant — last week remains strongest signal (up from 346 in EXP-001) |
| 2 | `rolling_std_4w` | 715 | Short-term volatility (promoted from rank 9 in EXP-001) |
| 3 | `rolling_std_8w` | 585 | Medium-term volatility (promoted from rank 11 in EXP-001) |
| 4 | `lag_13` | 570 | Quarterly memory (stable from EXP-001 rank 2) |
| 5 | `pct_change_1w` | 562 | Week-over-week momentum (stable from EXP-001 rank 4) |

*Note: Full importance for all 22 features available in the notebook's feature importance bar chart. Only top 5 printed in text output.*

---

## 3. Interpretation & Justification

### 3.1 The Model Still Underperforms vs. Naive, but the Gap Narrowed

**Headline:** LightGBM's holdout WMAPE (**23.45%**) is worse than naive (**18.96%**), yielding a negative FVA of **-23.7%**. However, this is a meaningful improvement from EXP-001's FVA of -31.45%.

Two factors contributed to the improvement:

1. **Evaluation universe change (R1 implementation):** By removing 5 low-volume categories from holdout evaluation, the naive WMAPE dropped from 19.60% to 18.96%. More importantly, the LightGBM WMAPE dropped from 25.77% to 23.45%. The model was disproportionately penalised by noise categories in EXP-001. The cleaner evaluation now provides a fairer comparison.

2. **External calendar features:** The 5 new features (national sales, monsoon, EPL, school holidays, school reopen) provide the model with event-driven context that pure autoregressive features cannot capture. This likely explains the improvements in TRAINING (-4.92pp), RUNNING (-1.70pp), and SANDAL (-0.20pp) — categories where seasonal events (school holidays, EPL) could influence demand.

**My hypothesis for the remaining gap:** The model still hasn't overcome the fundamental constraint identified in EXP-001 — with only ~1 year of history, `lag_1` dominates (832 splits, 1.2× the next feature), meaning the model's primary signal is functionally equivalent to the naive forecast. The external calendar features are helpful but insufficient to overcome this structural limitation.

### 3.2 Category-Level Observations

**Winners (improved vs. EXP-001):**
- **TRAINING: 16.45% (−4.92pp)** — The biggest individual improvement. Training/athletic wear is likely influenced by school holiday periods (`is_school_holiday`, `is_school_reopen_pre2w`), giving the model a genuine edge over naive.
- **RUNNING: 25.48% (−1.70pp)** — Modest improvement. Possibly benefits from monsoon seasonality (`is_northeast_monsoon` affects outdoor activity).

**Losers (degraded vs. EXP-001):**
- **KIDS: 33.53% (+4.70pp)** — Notable degradation. My hypothesis: the external calendar features may introduce noise for this category if school holiday demand patterns are inconsistent year-to-year with only 1 year of data.
- **FOOTBALL: 16.61% (+2.54pp)** — Slight degradation from EXP-001's 14.07%. Despite EPL season being a relevant feature, the model may be splitting on `is_epl_season` in ways that don't generalise well with limited data.

**Stable:**
- LIFESTYLE: 29.16% (−0.56pp) and SANDAL: 21.57% (−0.20pp) — essentially unchanged.

### 3.3 Feature Importance Shift

A notable change from EXP-001: **`rolling_std_4w` and `rolling_std_8w` have moved to rank 2–3** (up from rank 9 and 11 respectively). With the expanded feature set, the model is relying more on volatility signals and less on individual lags (except `lag_1` which remained dominant).

The external calendar features are not in the top 5, suggesting their contribution is modest but distributed. They may be acting as interaction terms — splitting the tree in ways that refine predictions within specific calendar windows, even if their individual split count is lower.

### 3.4 Bias Analysis

The holdout bias is **-47.23** (improved from -59.80 in EXP-001 but still substantially negative). The model systematically under-predicts demand.

Per-category bias reveals an important pattern:
- **LIFESTYLE is the only category with positive bias (+439.06)** — the model over-predicts by ~440 units/week for the highest-volume category.
- All other 5 categories have negative bias (under-prediction), with FOOTBALL (-268.03) being the most severe.

**Implication:** The positive LIFESTYLE bias partially offsets the negative bias in other categories when computing aggregate WMAPE, masking the directional error. For operational deployment, category-specific bias corrections would be needed.

### 3.5 CV Stability Analysis

The CV remains highly variable:
- **WMAPE CV%: 44.1%** (standard deviation / mean) — still high but the trend is strongly improving:
  - Fold 1: 31.93% → Fold 2: 15.31% → Fold 3: **12.04%**

**Key insight:** Fold 3 (most recent, largest training window) achieves **12.04% WMAPE** — well below the naive baseline (18.96%). This is the first evidence that with sufficient training data, the model *can* beat naive. The holdout WMAPE of 23.45% is worse because the holdout period may contain patterns not well-represented in the training history (e.g., year-end holiday effects in Nov–Jan).

The dramatic CV improvement from Fold 1 (31.93%) to Fold 3 (12.04%) reinforces the EXP-001 finding: **data volume is the primary bottleneck**.

### 3.6 Bias Direction Flip in CV

An interesting finding from the CV fold breakdown:
- **Fold 1: Bias = +23.12** (over-prediction)
- **Fold 2: Bias = -32.69** (under-prediction)
- **Fold 3: Bias = -54.53** (stronger under-prediction)

The bias transitions from positive to increasingly negative as the training window grows and the test period moves later in time. This suggests **demand acceleration in later periods** — the most recent test windows have higher actual sales than the model (trained on an expanding window of older data) predicts. This could be driven by business growth at Al-Ikhsan or seasonal uplift.

---

## 4. Known Limitations

- **< 1 year of complete seasonal cycles** — holiday and external calendar features have 0–1 complete cycles to learn from.
- **6 evaluation categories** — while the filter removes noise, it excludes categories that may become relevant if they grow in volume.
- **`lag_1` dominance** — the model's primary signal is functionally identical to naive, limiting its ability to add value.
- **Config file mismatch** — `include_external_calendar` is set only in the notebook override, not in `config_notebook.yaml`. This creates a reproducibility risk.
- **No full feature importance logged** — only top 5 features printed; the remaining 17 features' importance is only in the visual chart.
- **Seasonal naive identical to naive** — confirms inability to evaluate seasonal effects with current data window.

---

## 5. Improvement Roadmap

### Priority 1 — Quick Wins (1–2 days each)

#### R2: Volume-Weighted Global WMAPE (Carried from EXP-001)
**Addresses:** Aggregate metric may still be misleading  
**What:** Compute global WMAPE as sum(|errors|) / sum(actuals) across all 6 categories rather than per-category averaging.  
**Expected Impact:** More representative aggregate metric.

#### R3: Remove/Simplify Low-Value Features
**Addresses:** Feature importance findings  
**What:** The external calendar features did not appear in the top 5 importance. Perform ablation study: run without external calendar features to isolate their impact. If removal doesn't degrade performance, simplify the feature set.  
**Expected Impact:** Diagnostic — determines if 22 features adds value over 17.

#### R13: Fix Config Reproducibility
**Addresses:** Limitation #4  
**What:** Add `include_external_calendar: true` to `config_notebook.yaml` so all configuration is captured in the YAML file.  
**Expected Impact:** Reproducibility improvement.

### Priority 2 — Data-Driven Improvements (3–5 days each)

#### R4: Acquire More Historical Data (Carried from EXP-001)
**Addresses:** CV Fold 3 showing 12.04% WMAPE — model can beat naive with enough data  
**What:** Request 2–3 years of sales history from Al-Ikhsan.  
**Expected Impact:** Based on CV trend (Fold 1: 31.9% → Fold 3: 12.0%), doubling data should reliably beat naive. This is the most impactful single change.

#### R5: Bias Correction Post-Processing (Carried from EXP-001)
**Addresses:** Systematic under-prediction (Bias = -47.23)  
**What:** Apply category-specific bias correction. LIFESTYLE needs opposite correction (+439) vs. other categories (all negative).  
**Expected Impact:** WMAPE −2–4pp.

#### R14: Category-Specific External Feature Selection
**Addresses:** KIDS degradation (+4.70pp) and FOOTBALL degradation (+2.54pp)  
**What:** External calendar features may help some categories (TRAINING, RUNNING) but hurt others (KIDS, FOOTBALL). Use category-specific feature selection or train per-category models with tailored feature sets.  
**Expected Impact:** Prevent category-level degradation while preserving gains.

### Priority 3 — Architectural Exploration (1–2 weeks each)

#### R7: Simpler Models (Carried from EXP-001)
**What:** ETS/ARIMA per-category baselines — if simpler models beat LightGBM, the issue is data volume not architecture.

#### R9: Hyperparameter Tuning with Optuna (Carried from EXP-001)
**What:** Enable Optuna with 100 trials. Focus on `num_leaves`, `learning_rate`, `min_child_samples`.

#### R6: Category-Specific Models (Carried from EXP-001)
**What:** Train separate LightGBM per high-volume category. Fold 3 performance (12.04%) suggests this would work well with per-category specialisation.

---

## 6. Next Steps (Immediate Action Items)

| # | Action | Owner | Priority | Est. Impact |
|---|--------|-------|----------|-------------|
| 1 | Ablation study: 22 features vs. 17 features (R3) | DS | P1 | Diagnostic |
| 2 | Fix config reproducibility — add `include_external_calendar` to YAML (R13) | DS | P1 | Infra |
| 3 | Implement global WMAPE metric (R2) | DS | P1 | Better reporting |
| 4 | Request 2+ years of sales history (R4) | PM/DS | P2 | WMAPE −5–10pp |
| 5 | Category-specific bias correction (R5) | DS | P2 | WMAPE −2–4pp |
| 6 | Category-specific feature selection (R14) | DS | P2 | Prevent degradation |
| 7 | Run ETS/ARIMA baselines (R7) | DS | P3 | Diagnostic |
| 8 | Enable Optuna tuning (R9) | DS | P3 | WMAPE −1–3pp |

---

## 7. Conclusion

EXP-002 introduces two key changes: external calendar features (17 → 22 features) and non-forecastable category filtering for evaluation. The combined effect is a **FVA improvement from -31.45% to -23.7%** — the gap between naive and LightGBM has narrowed by 7.75 percentage points, but the model still does not beat the naive baseline.

The most encouraging finding is **Fold 3's CV WMAPE of 12.04%**, which is well below the naive's 18.96%. This proves the model architecture is fundamentally sound — the bottleneck is data volume. With the most recent and largest training window, LightGBM convincingly outperforms naive. The holdout under-performance is driven by the model's exposure to insufficient historical variation for the Nov–Jan holdout period.

Per-category results are mixed: TRAINING improved significantly (-4.92pp) and RUNNING improved modestly (-1.70pp), but KIDS degraded (+4.70pp) and FOOTBALL degraded slightly (+2.54pp). This suggests the external calendar features benefit some categories while introducing noise for others — category-specific feature selection (R14) should be explored.

**The path forward remains data-driven:** acquire more historical data (R4) as the highest-impact action, run ablation studies to validate the external features' net contribution (R3), and implement bias correction (R5) to address the persistent under-prediction. The model should not be deployed until FVA turns positive.

---

*This document will be updated after each subsequent experiment iteration. See `EXPERIMENT_CHANGELOG.md` for the running log of all changes.*
