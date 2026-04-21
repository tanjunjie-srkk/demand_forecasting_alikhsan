# Experiment Changelog

> **Project:** Al-Ikhsan Demand Forecasting  
> **Timeline:** Mar 25 – Apr 25, 2026  
> **Owner:** Tan Jun Jie  
> **Best WMAPE so far:** 18.96% (Naive baseline, Category eval) | LightGBM best overall: 39.10% (EXP-006, Quantile Boost, Outlet×Cat) | LightGBM best FVA: +7.77% (EXP-003, Outlet×Cat×Subcate) | CV Fold 3 best: 12.04%

---

## How to Use This File

Each entry follows: **What changed → Why → What happened → Keep or revert?**

Entries are auto-appended by `ExperimentLogger` (see `src/tracking/experiment_logger.py`).  
You can also add entries manually — just follow the format below.

**Keep entries short.** One change = one entry. Don't combine multiple changes.

---

## Quick Reference: Best Metrics by Phase

| # | Date | Change Summary | MAE | RMSE | WMAPE | Verdict |
|---|------|----------------|-----|------|-------|---------|
| EXP-001 | 2026-03-29 | Baseline LightGBM v1 (17 features, walk-forward CV) | 237.48 | 472.96 | 25.77% | INVESTIGATE |
| — | 2026-03-29 | Naive baseline (lag-1) — benchmark | 180.66 | 483.38 | 19.60% | BASELINE |
| **EXP-002** | **2026-03-31** | **LightGBM + 5 external calendar features (22 total), 6-cat eval** | **356.04** | **589.15** | **23.45%** | **INVESTIGATE** |
| — | 2026-03-31 | Naive baseline (6-cat eval) — benchmark | 287.86 | 653.60 | 18.96% | BASELINE |
| **EXP-003** | **2026-04-03** | **Aggregation level study: 4 combinations, first positive FVA (+7.77%)** | **1.80** | **3.24** | **52.98%** | **KEEP (Outlet×Cat×Subcate)** |
| EXP-004 | 2026-04-03 | Aggregation study + bugfix | 4.09 | 6.95 | 41.09% | KEEP |
| **EXP-005** | **2026-04-04** | **First Optuna tuning — LightGBM at Outlet × Category (100 trials, best CV MAE 4.50)** | **4.13** | **7.01** | **41.87%** | **INVESTIGATE** |
| EXP-006 | 2026-04-12 | Spike & Drop diagnosis: model switch RF→LGBM, is_event_window fix, 9-variant feature experiment, Quantile Boost prototype | 4.09* | 6.95* | 39.10% | KEEP (Quantile Boost) |
| **EXP-007** | **2026-04-17** | **Quarterly Planning Forecast: Q1 & Q2 2027 (9 methods, top-down disaggregation)** | **6,971 (Q1) / 2,415 (Q2)** | **N/A** | **28.93% (Q1) / 10.01% (Q2)** | **KEEP** |
---

| 2 | 2026-03-30 | experiment_summary | 180.66 | 483.38 | 39.32 | INVESTIGATE |

| 3 | 2026-03-31 | experiment_summary | 287.86 | 653.60 | 19.28 | INVESTIGATE |

| 4 | 2026-03-31 | experiment_summary | 287.86 | 653.60 | 19.28 | INVESTIGATE |

| 5 | 2026-03-31 | experiment_summary | 287.86 | 653.60 | 19.28 | INVESTIGATE |

| 6 | 2026-03-31 | experiment_summary | 287.86 | 653.60 | 19.28 | INVESTIGATE |

| 7 | 2026-04-03 | experiment_summary | 29.26 | 144.47 | 45.52 | INVESTIGATE |

| 8 | 2026-04-04 | experiment_summary | 4.13 | 7.01 | 83.23 | KEEP |

| 9 | 2026-04-07 | experiment_summary | 4.10 | 7.02 | 76.05 | KEEP |

## Changelog Entries

<!-- FORMAT:
### EXP-{number}: {short title}
- **Date:** YYYY-MM-DD
- **Phase:** data_cleaning | feature_engineering | feature_selection | model_training | hyperparameter_tuning | evaluation | bugfix | infrastructure
- **Change:** What you did (1-2 sentences)
- **Rationale:** Why you did it
- **Result:** Metrics or observations (1-2 sentences)
- **Verdict:** KEEP | REVERT | NEUTRAL | INVESTIGATE
- **MLflow Run:** {run_name or run_id}
-->

<!-- ── Entries below this line are auto-appended ── -->



### EXP-001: Baseline LightGBM v1 — Weekly Category-Level Forecasting
- **Date:** 2026-03-29
- **Phase:** model_training + evaluation
- **Change:** First end-to-end pipeline run. LightGBM (n_estimators=1000, early_stopping=50) with 17 validated features (lags, rolling stats, derived, calendar, holiday). Walk-forward CV (3 folds, 1-week embargo) + 13-week holdout. Naive (lag-1) and Seasonal Naive (lag-52) baselines. 11 forecastable categories. 1,362 training rows, 129 holdout rows.
- **Rationale:** Establish performance baseline before any tuning or data iteration. Validate that the pipeline runs end-to-end with proper data leakage prevention.
- **Result:**
  - **Naive WMAPE: 19.60%** | MAE: 180.66 | RMSE: 483.38 | Bias: -24.36
  - **Seasonal Naive: identical to naive** (confirms < 1 year of seasonal data available)
  - **LightGBM Holdout WMAPE: 25.77%** | MAE: 237.48 | RMSE: 472.96 | Bias: -59.80
  - **LightGBM CV: WMAPE 23.89% ± 7.45%** | MAE 293.09 ± 116.27
  - **FVA vs. Naive: -31.45%** (model is worse than naive)
  - Per-category: FOOTBALL 14.07%, TRAINING 21.37%, SANDAL 21.77%, RUNNING 27.18%, KIDS 28.83%, LIFESTYLE 29.72% — high-volume categories are in acceptable range
  - 4 categories unforecastable: RUGBY (2,576%), FREE GIFT (352%), OUTDOOR (186%), BASKETBALL (147%) — all < 50 units/week
  - Holiday features (`is_ramadan`, `is_cny`) had zero importance — insufficient holiday cycles in training data
  - Feature importance: `lag_1` dominant (346 splits), followed by `lag_13` (154), `lag_4` (151), `pct_change_1w` (139)
  - Systematic negative bias (-59.80) — model under-predicts, stock-out risk
  - CV Fold 1 (34.4%) >> Fold 2 (18.1%) ≈ Fold 3 (19.1%) — performance improves with more training data
- **Verdict:** INVESTIGATE — Model does not beat naive baseline. Pipeline infrastructure validated. Root causes identified: insufficient data history, low-volume category noise, evaluation metric misleading. See [result_exp_001.md](report\result_exp_001.md) for full analysis and improvement roadmap.
- **Next actions:** R1 (filter non-forecastable categories), R2 (global WMAPE), R3 (remove holiday features), R4 (request more data), R5 (bias correction)
- **MLflow Run:** lightgbm_v1 (logged in Stage 8)

### EXP-2: experiment_summary
- **Date:** 2026-03-30
- **Phase:** model_training
- **Change:** LightGBM with validated 17-feature set (Tier 1+2). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=lightgbm, features=17, folds=3, holdout=13w
- **Result:** Best: baseline_naive — MAE=180.66, WMAPE=19.60%, FVA=-31.4%
- **Verdict:** INVESTIGATE
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260329-071701
- **Metrics:** MAE=180.6589, RMSE=483.3817, MAPE=39.3185, WMAPE=19.6040

### EXP-3: experiment_summary
- **Date:** 2026-03-31
- **Phase:** model_training
- **Change:** LightGBM with validated 22-feature set (Tier 1+2 + Stage 2b external calendar). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=lightgbm, features=17, folds=3, holdout=13w
- **Result:** Best: baseline_naive — MAE=287.86, WMAPE=18.96%, FVA=-20.2%
- **Verdict:** INVESTIGATE
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260329-071701
- **Metrics:** MAE=287.8590, RMSE=653.6024, MAPE=19.2758, WMAPE=18.9579

### EXP-4: experiment_summary
- **Date:** 2026-03-31
- **Phase:** model_training
- **Change:** LightGBM with validated 22-feature set (Tier 1+2 + Stage 2b external calendar). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=lightgbm, features=22, folds=3, holdout=13w
- **Result:** Best: baseline_naive — MAE=287.86, WMAPE=18.96%, FVA=-23.7%
- **Verdict:** INVESTIGATE
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260331-034805
- **Metrics:** MAE=287.8590, RMSE=653.6024, MAPE=19.2758, WMAPE=18.9579

### EXP-5: experiment_summary
- **Date:** 2026-03-31
- **Phase:** model_training
- **Change:** LightGBM with validated 22-feature set (Tier 1+2 + Stage 2b external calendar). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=lightgbm, features=22, folds=3, holdout=13w
- **Result:** Best: baseline_naive — MAE=287.86, WMAPE=18.96%, FVA=-23.7%
- **Verdict:** INVESTIGATE
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260331-034805
- **Metrics:** MAE=287.8590, RMSE=653.6024, MAPE=19.2758, WMAPE=18.9579

### EXP-002: External Calendar Features + Non-Forecastable Category Filter
- **Date:** 2026-03-31
- **Phase:** feature_engineering + evaluation
- **Change:** Expanded feature set from 17 → 22 by adding 5 Stage 2b external calendar features (`is_national_sale`, `is_northeast_monsoon`, `is_epl_season`, `is_school_holiday`, `is_school_reopen_pre2w`). Upgraded `is_ramadan` → `ramadan_week_num`. Filtered holdout evaluation to 6 high-volume categories only (≥ 50 units/week), implementing R1 from EXP-001.
- **Rationale:** External calendar features capture domain-relevant seasonal events for Malaysian sportswear retail. Non-forecastable category filter removes noise categories (BASKETBALL, FREE GIFT, OTHER, OUTDOOR, RUGBY) that inflated aggregate WMAPE in EXP-001.
- **Result:**
  - **Naive WMAPE: 18.96%** | MAE: 287.86 | RMSE: 653.60 | Bias: -29.78
  - **LightGBM Holdout WMAPE: 23.45%** | MAE: 356.04 | RMSE: 589.15 | Bias: -47.23
  - **LightGBM CV: WMAPE 19.76% ± 8.71%** | MAE 399.44 ± 211.50
  - **FVA vs. Naive: -23.7%** (improved from EXP-001's -31.45%, still negative)
  - Per-category: TRAINING **16.45%** (−4.92pp improved), FOOTBALL 16.61% (+2.54pp), SANDAL 21.57% (stable), RUNNING 25.48% (−1.70pp), LIFESTYLE 29.16% (stable), KIDS 33.53% (+4.70pp worse)
  - Feature importance: `lag_1` dominant (832 splits), `rolling_std_4w` (715), `rolling_std_8w` (585), `lag_13` (570), `pct_change_1w` (562)
  - **CV Fold 3 WMAPE: 12.04%** — first evidence model CAN beat naive with sufficient training data
  - Systematic negative bias (-47.23) — improved from -59.80 but still under-predicting
  - LIFESTYLE only category with positive bias (+439.06) — over-predicts highest-volume category
- **Verdict:** INVESTIGATE — FVA improved by 7.75pp but model still does not beat naive. External calendar features help some categories (TRAINING -4.92pp) but hurt others (KIDS +4.70pp). Fold 3 CV WMAPE of 12.04% is very encouraging. Data volume remains the primary bottleneck. See [result_exp_002.md](report/result_exp_002.md) for full analysis.
- **Next actions:** R3 (ablation study 22 vs 17 features), R13 (fix config reproducibility), R4 (more data), R5 (bias correction), R14 (category-specific feature selection)
- **MLflow Run:** experiment_summary (Pipeline Run ID: RUN-20260331-034805)

### EXP-6: experiment_summary
- **Date:** 2026-03-31
- **Phase:** model_training
- **Change:** LightGBM with validated 22-feature set (Tier 1+2 + Stage 2b external calendar). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=lightgbm, features=22, folds=3, holdout=13w
- **Result:** Best: baseline_naive — MAE=287.86, WMAPE=18.96%, FVA=-23.7%
- **Verdict:** INVESTIGATE
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260331-034805
- **Metrics:** MAE=287.8590, RMSE=653.6024, MAPE=19.2758, WMAPE=18.9579

### EXP-7: experiment_summary
- **Date:** 2026-04-03
- **Phase:** model_training
- **Change:** LightGBM with validated 22-feature set (Tier 1+2 + Stage 2b external calendar). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=lightgbm, features=22, folds=3, holdout=13w
- **Result:** Best: baseline_naive — MAE=29.26, WMAPE=23.95%, FVA=-0.1%
- **Verdict:** INVESTIGATE
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260403-012918
- **Metrics:** MAE=29.2575, RMSE=144.4669, MAPE=45.5160, WMAPE=23.9548


### EXP-003: Aggregation Level Study — First Positive FVA at Outlet Granularity
- **Date:** 2026-04-03
- **Phase:** evaluation + feature_engineering
- **Change:** Ran a 4-way aggregation level comparison (Category / Category×Subcate / Outlet×Category / Outlet×Category×Subcate) using the same 22-feature set and LightGBM config from EXP-002. No model or feature changes — pure granularity experiment.
- **Rationale:** EXP-001 and EXP-002 identified data volume as the primary bottleneck (only 816 training rows at Category level). Finer aggregation decomposes totals into more group×week observations, multiplying training data by 12–431× without requiring new historical data. Hypothesis: sufficient rows will allow the model to outperform naive.
- **Result:**
  - **Category**: Naive WMAPE=18.96%, LightGBM=23.45%, FVA=-23.68% (baseline, 816 rows)
  - **Category×Subcate**: Naive WMAPE=23.95%, LightGBM=23.97%, FVA=-0.07% (near parity, 10,549 rows)
  - **Outlet×Category**: Naive WMAPE=44.38%, LightGBM=41.87%, **FVA=+5.66%** ✅ (130,819 rows)
  - **Outlet×Category×Subcate**: Naive WMAPE=57.44%, LightGBM=52.98%, **FVA=+7.77%** ✅ (352,335 rows — best yet)
  - Bias near-zero at all outlet-level combinations (−0.22 to −0.53) vs −47.23 at Category level
  - CV MAE std drops from 211.50 (Category) to 0.43 (Outlet×Cat×Subcate) — model stability improves with data volume
  - Data scaling curve is near-monotonic: FVA improves consistently as rows increase from 816 → 352,335
- **Verdict:** KEEP — Outlet×Category×Subcate is the recommended aggregation level. First confirmation that LightGBM adds genuine predictive value over naive when data volume is sufficient. The absolute WMAPE is higher at finer grain (volume effect) but FVA is the correct measure of model value-add. See [result_exp_003.md](report/result_exp_003.md) for full analysis.
- **Next actions:** R15 (adopt Outlet×Cat×Subcate as primary level), R16 (rollup evaluation), R17 (Optuna tuning at fine level), R18 (stockout filter), R20 (formal EXP-004)
- **MLflow Run:** Not logged (study cell uses tracker=None for speed)

### EXP-004: Aggregation Level Study + filter_forecastable_skus Bugfix
 
- **Date:** 2026-04-03
- **Phase:** `evaluation` + `data_cleaning`
- **Change:** Fixed a critical duplication bug in `filter_forecastable_skus` that produced 89,965 duplicate training rows when `group_col` was a multi-column list (e.g. `["Outlet", "Category"]`). Root cause was incorrect multi-column `.isin()` filtering on a MultiIndex, replaced with an unambiguous merge-based filter. Simultaneously conducted a systematic comparison of four aggregation levels (Category, Category × Subcate, Outlet × Category, Outlet × Category × Subcate) across three `min_weeks` thresholds (26, 64, 81 weeks) to identify the optimal forecast granularity.
- **Rationale:** Aggregation level determines the number of forecastable groups, training data volume, and whether cross-sectional learning is feasible. Prior experiments operated at Category level where ML consistently failed to beat naive. This study tests whether finer granularity unlocks ML value. Bug investigation was triggered by `pct_present > 100%` anomaly detected during sparsity diagnostics.
- **Result:**
  - **Naive WMAPE: 44.08%** (Outlet × Category) | MAE: — | RMSE: — | Bias: —
  - **LightGBM Holdout WMAPE: 41.09%** | MAE: 4.09 | RMSE: 6.95 | Bias: −0.45
  - **LightGBM CV: WMAPE 39.71% ± 6.40%** | MAE: 4.67 ± 1.06
  - **FVA vs. Naive: +6.77%** (positive — ML adds genuine value at Outlet × Category) ✅
  - Aggregation level results summary:
 
    | Level | Groups | Naive WMAPE | LGBM WMAPE | FVA | Bias | CV Stability |
    |---|---|---|---|---|---|---|
    | Category | 11 | 18.96% | 23.45% | **−23.7%** ❌ | −47.23 | Unstable (CV CoV 53%) |
    | Category × Subcate | 108 | 23.96% | 24.76% | **−3.4%** ❌ | +8.34 | Moderate (34%) |
    | Outlet × Category | 1,310 | 44.08% | 41.09% | **+6.8%** ✅ | −0.45 | Stable (16%) |
    | Outlet × Cat × Subcate | 6,315 | 56.54% | 52.36% | **+7.4%** ✅ | −0.19 | Most stable (12%) |
 
  - Threshold sensitivity: removing sparse groups (`min_weeks` = 26 → 64 → 81) had **near-zero impact** on WMAPE or FVA at any level — sparse groups are not the performance bottleneck
  - Revenue coverage analysis at Outlet × Cat × Subcate: sparse groups (< 50% coverage) account for only **10.6% of total revenue** — dense groups dominate at 89.4%
  - Outlet × Cat × Subcate WMAPE locked at ~52–54% across all thresholds — confirmed as structural floor from inherent subcategory demand volatility, not a data quality issue
  - Category-level Bias = −47.23 consistently across all threshold settings — severe systematic over-forecasting, root cause not yet investigated
  - Bug fix confirmed: **0 duplicate rows** post-fix across all four aggregation levels; metrics numerically identical pre- and post-fix (duplication inflated row counts, not label values)
 
- **Verdict:** KEEP — **Outlet × Category locked as production granularity** with `min_weeks = 26`. Only level with positive FVA, near-zero bias, and stable CV. Threshold filtering adds no value; keep all groups. See [`result_exp_004.md`](report\result_exp_004.md) for full analysis and improvement roadmap.
- **Next actions:** R1 (Optuna hyperparameter tuning at Outlet × Category), R2 (lock config), R3 (re-enable external calendar features), R4 (per-group WMAPE diagnostic), R5 (Category bias root cause investigation)
- **MLflow Run:** Not logged (`tracker=None` — study run)
### EXP-8: experiment_summary
- **Date:** 2026-04-04
- **Phase:** model_training
- **Change:** LightGBM with validated 22-feature set (Tier 1+2 + Stage 2b external calendar). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=lightgbm, features=22, folds=3, holdout=13w
- **Result:** Best: lightgbm_v1 — MAE=4.13, WMAPE=41.87%, FVA=+5.7%
- **Verdict:** KEEP
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260404-101451
- **Metrics:** MAE=4.1342, RMSE=7.0131, MAPE=83.2291, WMAPE=41.8666

### EXP-005: First Optuna Hyperparameter Tuning — LightGBM at Outlet × Category
- **Date:** 2026-04-04
- **Phase:** hyperparameter_tuning
- **Change:** First Optuna Bayesian optimisation run (TPE sampler, 100 trials, MedianPruner) on LightGBM at Outlet × Category aggregation level. Tuner co-optimises 9 LightGBM hyperparameters (`num_leaves`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_samples`, `reg_alpha`, `reg_lambda`) plus 2 feature group toggles (`use_derived`, `use_holidays`). Walk-forward CV (3 folds, 1-week embargo) used as the inner-loop objective (minimise mean CV MAE).
- **Rationale:** EXP-004 confirmed Outlet × Category as the production aggregation level with positive FVA (+6.77%). Default LightGBM params (EXP-004) yielded CV MAE=4.64 ± 1.06. Optuna tuning explores the hyperparameter space to narrow the gap to naive and improve CV stability. Co-optimising feature toggles tests whether removing derived or holiday features reduces noise.
- **Result:**
  - **Naive Holdout WMAPE: 44.38%** | MAE: 4.38 | RMSE: 7.69 | Bias: −0.16
  - **LightGBM (default params) Holdout WMAPE: 41.87%** | MAE: 4.13 | RMSE: 7.01 | Bias: −0.53
  - **LightGBM (default params) CV: WMAPE 39.44% ± 6.32%** | MAE 4.64 ± 1.06
  - **FVA vs. Naive (holdout, default params): +5.65%** ✅ — model adds value at Outlet × Category
  - **Best Optuna CV MAE: 4.5000** — marginal improvement over default CV MAE 4.64 (−0.14 units, −3.0%)
  - 100 trials completed in **148 seconds** — fast iteration enabled by median pruning (underperforming trials cut early)
  - Tuned params available in notebook kernel variable `tuning_result` (see Stage 7b output); not yet retrained on holdout
  - CV fold trend: Fold 1 WMAPE=47.38% → Fold 2=39.04% → Fold 3=31.91% — consistent improvement with more training data; model is data-hungry, not a hyperparameter problem
  - Bias near-zero at Outlet × Category level (−0.53 holdout, −0.12 CV mean) — stark improvement over Category-level −47.23 in EXP-001/002
  - Feature importance (split-based): `lag_1` dominant (260 splits), `sin_week` (210), `rolling_mean_8w` (168), `ramadan_week_num` (165), `weeks_since_first_sale` (140) — seasonal cyclicality and Ramadan now visible, unlike EXP-001/002
- **Verdict:** INVESTIGATE — Optuna found a marginally better CV configuration (MAE 4.50 vs 4.64), but the gain is small. The dominant bottleneck remains data volume (CV fold trend is monotonically improving). Retrain with tuned params and compare holdout WMAPE before declaring improvement. Best params must be captured from notebook kernel and saved to config before kernel restart.
- **Next actions:** R1 (extract and save best Optuna params to config), R2 (clear stage6 checkpoint, retrain with tuned params, compare holdout WMAPE), R3 (add DecisionTree as benchmark model for comparison), R4 (per-category WMAPE breakdown for tuned model), R5 (log tuning run to MLflow for traceability)
- **MLflow Run:** Not logged (tuning in-memory only) — Pipeline Run ID: RUN-20260404-101451
- **Best Optuna Parameter:**


Best CV MAE: 4.5000
Trials completed: 100

Best hyperparameters:
  num_leaves: 26
  max_depth: 4
  learning_rate: 0.02643662141554449
  subsample: 0.777805334702169
  colsample_bytree: 0.6147579649993988
  min_child_samples: 31
  reg_alpha: 4.256718785092617e-06
  reg_lambda: 2.29582509773451
  use_derived: True
  use_holidays: False

### EXP-9: experiment_summary
- **Date:** 2026-04-07
- **Phase:** model_training
- **Change:** LightGBM with validated 22-feature set (Tier 1+2 + Stage 2b external calendar). Weekly Category-level. Walk-forward CV (3 folds) + 13-week holdout.
- **Rationale:** Model=random_forest, features=22, folds=3, holdout=13w
- **Result:** Best: lightgbm_v1 — MAE=4.10, WMAPE=41.48%, FVA=+6.5%
- **Verdict:** KEEP
- **MLflow Run:** experiment_summary
- **Pipeline Run ID:** RUN-20260405-014400
- **Metrics:** MAE=4.0956, RMSE=7.0182, MAPE=76.0539, WMAPE=41.4755


### EXP-006: Spike & Drop Diagnosis — Model Switch, Event Feature Engineering, Quantile Boost Prototype
 
- **Date:** 2026-04-12
- **Phase:** feature_engineering + model_training + evaluation
- **Change:** Full diagnostic and feature engineering session targeting the model's inability to capture sales spikes and drops during seasonal events (Raya, CNY, Deepavali). Nine model variants tested across five stages: (1) RF vs LGBM head-to-head comparison, (2) `is_event_window` redefinition from 96.5% → 8.3% coverage via event tier classification, (3) incremental feature engineering (P0–P4: `event_lift_lag1y`, `event_urgency`, `post_event_decay`, `lag1_ratio`, sample weights), (4) fix phase addressing forward-fill bug and weight multiplier tuning (5×, 10×, 15×), (5) RF/LGBM blend and Quantile Boost post-processing. Quantile Boost selected as prototype.
 
- **Rationale:** Supervisor feedback identified feature dominance collapse — `lag_1` so dominant that the model rationally ignores event signals, failing precisely on spike and drop weeks. Production model confirmed as RandomForestRegressor (not LightGBM as assumed). Four diagnostic checks run first to confirm root causes before any fixes were applied: SHAP segmentation, segmented WMAPE by week type, event calendar completeness check, and Raya history coverage check.
 
- **Result:**
 
  **Production baseline (RF, original):**
  - hard_drop WMAPE: **123.67%** | hard_spike WMAPE: **43.43%** | normal: **18.12%** | overall: **41.95%**
 
  **Model switch finding (RF vs clean LGBM, identical features):**
  - RF: drops=142.64%, spikes=39.87%, normal=26.41%, overall≈62.8%
  - LGBM: drops=89.55%, spikes=52.66%, normal=15.20%, overall≈44.6%
  - **LGBM wins on drops and normal weeks. RF wins on spikes. −18.2pp overall favours LGBM.**
 
  **is_event_window fix:**
  - Root cause: OR logic across 24 flags including `is_payday_week` (12×/year), `is_epl_season` (9 months) caused 96.5% of weeks to be flagged as event weeks
  - Fix: Tiered classification — Tier 1 (true spikes: raya_week, cny_week, deepavali_week, is_1111_week, is_1212_week only), Tier 2 (halo effects), Tier 3 (ambient)
  - `is_national_sale` demoted from Tier 1 after frequency check revealed it fires 74 weeks continuously (Malaysia Mid-Year + Year-End Mega Sale campaigns)
  - Result: **8.3% event week coverage** (11,276 / 136,343 rows) ✅
 
  **Feature engineering results (all vs Production):**
 
  | Model | hard_drop | hard_spike | normal | overall |
  |---|---|---|---|---|
  | Production (RF) | 123.67% | 43.43% | 18.12% | 41.95% |
  | P0 — LGBM baseline | 85.45% | 53.54% | 15.85% | 39.75% |
  | P1 — +event_lift_lag1y | 88.70% | 52.46% | 14.78% | 39.52% |
  | P2 — +event_urgency/decay | 87.60% | 52.00% | 15.27% | 39.33% |
  | P3 — +sample_weights 5× | 86.49% | 53.46% | 15.27% | 39.81% |
  | P4 — +lag1_ratio transform | 86.98% | 52.90% | 15.17% | 39.58% |
  | Fix A — scoped lift | 86.79% | 53.66% | 15.31% | 39.87% |
  | FB_10x — 10× weights | 88.58% | 52.15% | 14.80% | 39.35% |
  | Blend α=0.6 | 93.10% | 51.19% | 15.47% | 40.04% |
  | **Quantile Boost** | **87.70%** | **52.07%** | **15.09%** | **39.10%** ✅ |
 
  **Extrapolation ceiling confirmed (critical finding):**
  - Max actual on hard_spike rows: **186.0 units**
  - Max LGBM prediction across ALL variants: **78.0 units**
  - Under-forecast rate on hard_spike rows: **97.7%**
  - Tripling sample weight (5× → 15×) moved ceiling by only 3.4 units — ceiling is structural, not a tuning problem
 
  **lag_1 dominance status: NOT SOLVED**
  - lag_1 SHAP on event weeks after all features: **2.04** (down from 4.35 pre-experiment)
  - Best event feature SHAP on event weeks: **0.11** (ramadan_week_num)
  - Dominance ratio: **18.6×** (target: < 5×)
  - Zero event-related features appeared in top 10 SHAP on event weeks after P1–P4
 
  **Quantile Boost vs Production (selected prototype):**
  - hard_drop: 123.67% → 87.70% (**−35.97pp** ✅)
  - soft_drop: 46.15% → 27.07% (**−19.08pp** ✅)
  - normal: 18.12% → 15.09% (**−3.03pp** ✅)
  - soft_spike: 20.22% → 27.68% (**+7.46pp** ❌)
  - hard_spike: 43.43% → 52.07% (**+8.64pp** ❌)
  - overall: 41.95% → 39.10% (**−2.85pp** ✅)
 
  **Quantile Boost mechanics:** LGBM (FB_10x base) predictions multiplied by historical mean category × event_type sales ratio on event weeks (event_urgency > 0.25). Mean applied lift multiplier = 1.007. 40 category × event_type combinations computed. Non-event weeks unchanged.
 
- **Verdict:** KEEP (Quantile Boost as prototype) — Overall WMAPE improved 2.85pp vs Production. Drop forecasting dramatically improved (−35.97pp hard_drop). Spike forecasting remains unsolved — all LGBM variants were worse than Production RF on hard_spike due to confirmed extrapolation ceiling (max predicted 78 vs max actual 186). Quantile Boost is a correct temporary patch but not a structural solution. Spike problem requires dedicated next-sprint work. See [result_exp_006.md](report/result_exp_006.md) for full analysis.
 
- **Next actions:**
  - R1: Build separate spike-only model trained exclusively on Tier 1 event rows (expected hard_spike −15 to −20pp)
  - R2: Implement quantile regression (q=0.90) on event weeks to overcome extrapolation ceiling (expected hard_spike −10 to −15pp)
  - R3: Build outlet-level event lift features (not just category-level) to strengthen event SHAP signal
  - R4: Restrict Quantile Boost application to exact Tier 1 event weeks (is_event_window == 1) rather than event_urgency > 0.25 to reduce false positive boosting on pre-event weeks
  - R5: Run walk-forward CV on Quantile Boost before production integration decision
 
- **MLflow Run:** Not logged — experimental notebook session (2026-04-12)


### EXP-008: Quarterly Planning Forecast — Q1 & Q2 2027 (6-Month-Ahead Bulk Ordering)
- **Date:** 2026-04-17
- **Phase:** model_training (new pipeline — quarterly grain, separate from weekly LGBM)
- **Change:** Built a standalone quarterly forecasting pipeline to predict Q1 2027 and Q2 2027 demand at Category level for bulk purchasing. Tested 9 methods across 3 families: same-quarter methods (Seasonal Naive, Drift, Historical Average, YoY Growth ×3 damping levels), full-series methods (STL Decomposition, ETS Holt-Winters, Proportion-Based), and LightGBM. Added top-down disaggregation to Outlet × Category (193 outlets). Fixed NaN bug in YoY growth lambdas (keyword argument mismatch) and hardened backtest to detect and report method failures transparently.
- **Rationale:** Weekly LGBM pipeline cannot reach Q1 2027 (39 recursive steps → noise by step 8). Quarterly model makes a single direct prediction per target quarter, avoiding error accumulation. Procurement needs 6-month-ahead estimates for supplier negotiation.
- **Result:**
  - **Seasonal Naive WMAPE: 33.83% (Q1)** | MAE: 8,152 | Bias: +2,538
  - **Seasonal Naive WMAPE: 19.40% (Q2)** | MAE: 4,659 | Bias: +1,120
  - **Q1 Winner — historical_avg WMAPE: 28.93%** | MAE: 6,971 | Bias: +1,824 | Dir. Accuracy: 61.1%
  - **Q2 Winner — proportion_based WMAPE: 10.01%** | MAE: 2,415 | Bias: +1,096 | Dir. Accuracy: 66.7%
  - **FVA vs Naive: +4.90pp (Q1)** | **+9.39pp (Q2)** — both winners beat naive
  - Per-category Q1: FOOTBALL 24.25% (Acceptable), LIFESTYLE 24.84% (Acceptable), SANDAL 31.43% (Moderate), RUNNING 33.42% (Moderate), KIDS 34.78% (Moderate), TRAINING 40.65% (Poor)
  - Per-category Q2: KIDS 1.70%, FOOTBALL 2.17%, LIFESTYLE 2.63%, RUNNING 4.49%, TRAINING 13.23%, SANDAL 13.50% — all Good or better
  - Q1 2025 anomaly detected: TRAINING +92%, KIDS +91%, LIFESTYLE +59%, SANDAL +49% above Q1 avg — probable Raya/promotional event, not structural growth
  - Only 2/9 methods beat naive on Q1; only 2/9 beat naive on Q2 — confirms simple methods dominate on short series
  - Disaggregation: 2,280 outlet × category × quarter rows, 193 active outlets, all validation sums pass (max rounding error ±15 units)
- **Verdict:** KEEP — First production-ready quarterly planning forecast. historical_avg (Q1) and proportion_based (Q2) both demonstrate positive FVA. Pipeline is self-contained and reproducible.
- **Next actions:** R1 (investigate Q1 2025 anomaly with business team), R2 (re-run with Q2 2026 actuals in July), R3 (add low-volume outlet flags), R4 (test ensemble of Q1 methods), R5 (event-adjusted proportions)
- **MLflow Run:** Not logged — standalone quarterly notebook session (2026-04-17)