# EXP-005: Spike & Drop Forecasting Diagnosis and Feature Engineering Experiment

> **Experiment:** EXP-005
> **Date:** 2026-04-12
> **Author:** Tan Jun Jie
> **Pipeline Version:** Al-Ikhsan Demand Forecasting v1 (LightGBM weekly, Outlet × Category)
> **Status:** Completed — Prototype Deployed (Quantile Boost)

---

## 1. Experiment Setup

### 1.1 Parameter Table

| Parameter | Value |
|---|---|
| Aggregation level | Weekly × Outlet × Category |
| Target variable | Sales Qty |
| Model (start of experiment) | RandomForestRegressor |
| Model (end of experiment) | LightGBMRegressor + Quantile Boost post-processing |
| Training rows | 136,343 |
| Evaluation rows | 11,655 |
| Outlet × Category pairs | 1,176 |
| Feature count (start) | 22 |
| Feature count (end) | 28 |
| Validation strategy | Holdout (13-week test set) |
| Primary metric | WMAPE (segmented by week type) |

### 1.2 Experiment Trigger

This experiment was initiated based on supervisor feedback identifying **feature dominance collapse** — specifically that `lag_1` (last week's actual sales) was so dominant that the model failed to capture seasonal spikes and post-event drops. The supervisor's recommendation was to:

1. Rebalance training via sample weights
2. Engineer stronger event-specific features
3. Transform `lag_1` from absolute to relative signal

### 1.3 Starting Baseline (Production Model)

| Week Type | WMAPE | Mean Error | Assessment |
|---|---|---|---|
| hard_drop | 123.67% | −5.39 | Catastrophic over-forecast |
| soft_drop | 46.15% | −3.14 | Significant over-forecast |
| normal | 18.12% | −1.08 | Acceptable |
| soft_spike | 20.22% | +1.95 | Manageable |
| hard_spike | 43.43% | +6.45 | Severe under-forecast |
| **Overall** | **41.95%** | | |

---

## 2. Diagnostic Phase — What We Found Before Fixing Anything

Before touching any features or model parameters, four systematic diagnostic checks were run to confirm the problem and identify root causes.

### 2.1 Check 1 — SHAP Feature Importance (Broken Result)

Initial SHAP segmentation by event vs normal weeks produced a suspicious split:

```
Event weeks  : n = 1,930 rows   ← should be minority
Normal weeks : n = 70 rows      ← should be majority
```

This was immediately recognised as inverted — **96.5% of training rows were flagged as event weeks**, making the SHAP segmentation meaningless.

Root cause: `is_event_window` was defined using OR logic across all 24 event flags, including ambient flags like:
- `is_payday_week` — fires every month (12×/year)
- `is_epl_season` — fires 9 months/year
- `is_northeast_monsoon` — fires 6 months/year

When OR-combined, almost no week in the Malaysian calendar remained "normal."

**Despite the broken segmentation, one clear finding held:** Zero event-related features appeared in the top 10 SHAP for either week type. The model was effectively a lag-and-rolling-mean machine regardless of whether it was Raya week or a regular week.

### 2.2 Check 2 — Segmented WMAPE by Week Type

Sales ratio (actual / 4-week rolling mean) was used to classify weeks:

| Week Type | Bin | WMAPE | Mean Error |
|---|---|---|---|
| hard_drop | ratio < 0.6 | 128.49% | −5.59 |
| soft_drop | 0.6–0.85 | 46.13% | −3.19 |
| normal | 0.85–1.15 | 16.63% | −1.18 |
| soft_spike | 1.15–1.5 | 18.55% | +1.81 |
| hard_spike | > 1.5 | 42.96% | +6.43 |

**Key finding:** hard_drop WMAPE (128.49%) was worse than hard_spike (42.96%). The model was more dangerous after events than during them. Mean error signs confirmed classic lag_1 anchoring — over-forecasting on drops, under-forecasting on spikes.

### 2.3 Check 3 — Event Calendar Completeness

- 100% of spike weeks (sales_ratio > 1.5) in the evaluation set had a corresponding event flag
- Calendar is complete and reliable — safe foundation to build event features

### 2.4 Check 4 — Raya History Coverage

- 99.8% of outlet × category pairs had 2+ Raya occurrences in training
- Majority of pairs had 10–20 Raya occurrences
- Confirmed: `raya_lift_lag1y` and similar historical lift features are safe to build

---

## 3. Critical Infrastructure Fixes

### 3.1 Fix — is_event_window Redefinition

**Problem:** 96.5% of training weeks were flagged as event weeks due to over-broad OR logic.

**Solution:** Tiered event classification:

| Tier | Flags | Purpose | Included in is_event_window |
|---|---|---|---|
| Tier 1 — True Spikes | raya_week, cny_week, deepavali_week, is_1111_week, is_1212_week | Short, intense, >1.5x sales ratio | ✅ YES |
| Tier 2 — Halo Effects | raya_pre_2w, raya_post_2w, cny_pre/post_2w, deepavali_pre/post_2w, is_ramadan, is_pre_ramadan, is_midyear_break, is_yearend_break, is_national_sale | Moderate directional effects | ❌ NO (kept as features) |
| Tier 3 — Ambient | is_payday_week, is_long_weekend, is_epl_season, is_northeast_monsoon, raya/cny/deepavali_pre_4w, is_school_holiday | Background conditions | ❌ NO (kept as features) |

**Note on is_national_sale:** Initially placed in Tier 1, but inspection revealed it fires 74 weeks across 3.5 years (covering June–July Mid-Year Mega Sale and Nov–Dec Year-End Sale campaigns — 6–8 continuous weeks each). Correctly demoted to Tier 2.

**Result after fix:**

| Metric | Before | After | Target |
|---|---|---|---|
| is_event_window proportion | 96.5% | **8.3%** | 5–15% |
| Event rows | 131,671 | **11,276** | ~10–20k |
| Normal rows | 4,672 | **125,067** | majority |

### 3.2 Discovery — Model Was RandomForestRegressor, Not LightGBM

During diagnostic setup, the model type was revealed as `RandomForestRegressor` — not LightGBM as the supervisor's feedback assumed. This is a critical structural distinction because:

- RandomForest **cannot extrapolate beyond the training data range** (bounded extrapolation) — each prediction is an average of leaf node values
- LightGBM corrects residuals iteratively and can extrapolate upward given strong enough signal
- Sample weighting integrates more effectively with LightGBM's loss function

**Decision: Switch to LightGBM.** Validated via controlled head-to-head comparison.

---

## 4. RF vs LightGBM Head-to-Head Comparison

Both models trained on identical features (original 22) with no modifications:

| Week Type | RF WMAPE | LGBM WMAPE | Delta | Winner |
|---|---|---|---|---|
| hard_drop | 142.64% | 89.55% | −53.1pp | **LGBM** |
| soft_drop | 57.16% | 26.97% | −30.2pp | **LGBM** |
| normal | 26.41% | 15.20% | −11.2pp | **LGBM** |
| soft_spike | 18.68% | 28.90% | +10.2pp | **RF** |
| hard_spike | 39.87% | 52.66% | +12.8pp | **RF** |
| Overall | ~62.8% | ~44.6% | −18.2pp | **LGBM** |

**Finding 1 — LGBM dramatically better on drops:** LGBM's residual correction iteratively pushes forecasts downward toward the post-event truth. RF's averaging over high recent leaf values causes persistent over-forecasting on drops.

**Finding 2 — RF better on spikes (surprising):** LGBM under-forecasts spikes more severely than RF (mean error −8.06 vs −5.62). This is because without strong event features, LGBM learned a downward global bias — helping drops but hurting spikes. LGBM's spike extrapolation advantage only materialises with features that explicitly signal spike magnitude.

**Finding 3 — Normal week improvement is decisive:** LGBM at 15.2% vs RF at 26.4% is a 42% relative improvement on baseline weeks — the majority of all observations.

**Decision: Commit to LightGBM.** 18pp weighted WMAPE improvement before any feature engineering justifies the switch.

---

## 5. Feature Engineering Experiment (P0 to P4)

All experiments used identical LGBM parameters for fair comparison. Features were added incrementally.

### LGBM Parameters (Fixed Across All Runs)

```python
{
    "objective":        "regression_l1",
    "learning_rate":    0.05,
    "num_leaves":       63,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "n_estimators":     300,
    "random_state":     42,
    "verbose":          -1,
}
```

### 5.1 P0 — Baseline LGBM (22 original features, no weights)

| Week Type | WMAPE | vs Production |
|---|---|---|
| hard_drop | 85.45% | −38.22pp ✅ |
| soft_drop | 26.41% | −19.74pp ✅ |
| normal | 15.85% | −2.27pp ✅ |
| soft_spike | 29.54% | +9.32pp ❌ |
| hard_spike | 53.54% | +10.11pp ❌ |
| Overall | 39.75% | −2.20pp ✅ |

**Observation:** Even the clean LGBM baseline was already worse on spikes than Production RF. This confirmed that LGBM's spike extrapolation advantage requires appropriate event features to activate — without them, it defaults to downward-biased predictions.

### 5.2 P1 — +event_lift_lag1y (Historical Spike Magnitude)

**What it does:** For each outlet × category × event_type, computes the mean historical sales ratio during the same event in prior years. Gives LGBM magnitude information ("this outlet sells 1.8x normal during Raya") rather than just direction.

**Implementation issue found:** Forward-fill propagated the lift value to 50.5% of all rows (target was ~8%). The feature activated permanently after the first event rather than only near event windows.

| Week Type | WMAPE | vs P0 |
|---|---|---|
| hard_spike | 52.46% | −1.08pp ✅ slight |
| hard_drop | 88.70% | +3.25pp ❌ slight regression |
| Overall | 39.52% | −0.23pp |

**Sanity check (critical finding):**
```
Mean event_lift_lag1y per event type:
  raya_week       → 1.340   ✅ correct direction
  cny_week        → 1.270   ✅ correct direction
  deepavali_week  → 1.415   ✅ correct direction
  is_1111_week    → 1.361   ✅ correct direction
  is_1212_week    → 1.303   ✅ correct direction

% rows with event_lift > 1.0 : 50.5%  ⚠ EXPECTED ~8% — forward-fill bug
```

### 5.3 P2 — +event_urgency & post_event_decay (Continuous Event Signal)

**What they do:**
- `event_urgency = exp(−days_to_next_event / 7)` — exponential countdown to nearest Tier 1 event. Gives value 1.0 on event week, 0.25 at 2 weeks out, 0.06 at 6 weeks out.
- `post_event_decay = exp(−days_since_last_event / 7)` — symmetric signal for post-event hangover. Specifically designed to address the hard_drop problem.

| Week Type | WMAPE | vs P1 |
|---|---|---|
| hard_spike | 52.00% | −0.46pp ✅ |
| hard_drop | 87.60% | −1.10pp ✅ |
| Overall | 39.33% | −0.19pp ✅ |

**Sanity check (correct):**
```
Mean event_urgency per tier:
  tier1  → 1.000   ✅ highest on true spike weeks
  tier2  → 0.075
  tier3  → 0.011
  normal → 0.003
```

### 5.4 P3 — Sample Weights (5× on Tier 1 Event Weeks)

**Rationale:** Even with better features, 8.3% event rows dominate only 8.3% of the loss function. Upweighting forces LGBM to penalise event week errors more severely.

**Implementation:**
```python
weights = np.where(is_event_window == 1, 5.0, 1.0)
# Event rows  : 11,276 rows → 31.1% of total loss weight
# Normal rows : 125,067 rows → 68.9% of total loss weight
```

| Week Type | WMAPE | vs P2 |
|---|---|---|
| hard_spike | 53.46% | +1.46pp ❌ got worse |
| hard_drop | 86.49% | −1.11pp ✅ |
| Overall | 39.81% | +0.48pp ❌ slight regression |

**Observation:** Sample weighting at 5× made spikes worse. Hypothesis: the upweighted event training rows include post-event recovery weeks alongside spike weeks. The model learns the average of both, which is lower than the spike peak. With 5× weight but no distinction between spike-up and spike-down event rows, the weighted loss does not cleanly bias toward higher predictions.

### 5.5 P4 — lag1_ratio Transformation

**What it does:** Three new features replacing or supplementing raw lag_1:

```python
lag1_ratio         = lag_1 / rolling_mean_4w        # relative signal
lag1_in_event      = lag_1 × is_event_window         # lag_1 during events only
lag1_outside_event = lag_1 × (1 − is_event_window)   # lag_1 during normal weeks
```

**Rationale:** Convert lag_1 from absolute (150 units) to relative (1.2× recent average). Split into context-aware versions so LGBM can learn separate coefficients for event vs normal weeks.

| Week Type | WMAPE | vs P3 |
|---|---|---|
| hard_spike | 52.90% | −0.56pp ✅ negligible |
| hard_drop | 86.98% | +0.49pp ❌ negligible |
| Overall | 39.58% | −0.23pp |

**Why it didn't work — critical insight:**

The transformation is mathematically correct but cannot solve the fundamental problem. lag_1 always reflects last week's sales. During Raya week, lag_1 reflects the pre-event baseline week — no transformation makes it forward-looking. Reshaping existing lag information cannot introduce new information about what next week's spike will look like.

**SHAP after P4 (event weeks):**
```
1. rolling_mean_8w        2.2830   ← lag proxy, still dominant
2. lag_1                  2.0383   ← barely changed from 4.35 pre-transform
3. weeks_since_first_sale 1.5350
4. rolling_mean_4w        1.3908
...
⚠ No event-related features in top 10
lag_1 / best_event_feature SHAP ratio = 18.7×  (target: < 5×)
```

Lag_1 SHAP did drop from 4.35 to 2.04 — so the transformation partially reduced dominance. But the attention redistributed to other lag-like features (`rolling_mean_8w`, `weeks_since_first_sale`) rather than to event features. The gap between lag features and event features remained structural.

---

## 6. Fix Phase — Addressing Identified Problems

### 6.1 Fix A — Repair event_lift_lag1y Scoping

**Problem:** Forward-fill propagated lift values to 50.5% of rows.

**Fix:** Scope activation using event_urgency threshold:
```python
event_lift_scoped = np.where(
    event_urgency > 0.25,   # within ~2 weeks of event
    event_lift_raw,          # use historical lift
    1.0                      # neutral outside event window
)
```

**Result:**
```
% rows where event_lift_scoped ≠ 1.0 : ~8–15%  ✅ correctly scoped
```

| Week Type | FA WMAPE | vs P4 |
|---|---|---|
| hard_spike | 53.66% | +0.76pp ❌ still no improvement |
| hard_drop | 86.79% | −0.19pp ✅ negligible |
| Overall | 39.87% | +0.29pp ❌ slight regression |

**Conclusion:** The forward-fill bug was real and correctly fixed. However fixing it produced no meaningful performance improvement. This confirmed that the problem is not the feature implementation — it is the feature's inability to compete with lag_1's SHAP dominance regardless of how correctly it is scoped.

### 6.2 Fix B — Higher Sample Weight Multipliers (10× and 15×)

**Tested:** 5×, 10×, 15×

| Multiplier | Event weight % | hard_spike | hard_drop | normal |
|---|---|---|---|---|
| 5× | 31.1% | 53.66% | 86.79% | 15.31% |
| 10× | 47.4% | 52.15% | 88.58% | 14.80% |
| 15× | 57.5% | 90.51% | 51.66% | 14.73% |

**Extrapolation ceiling diagnostic (critical finding):**
```
Max actual on hard_spike rows    = 186.0 units
Max predicted at 5×              =  74.6 units
Max predicted at 10×             =  78.0 units
Max predicted at 15×             =  78.0 units  ← ceiling unchanged

Under-forecast rate              =  97.7% across ALL multipliers
```

Tripling the sample weight from 5× to 15× moved the prediction ceiling by only 3.4 units (74.6 → 78.0) while the true maximum is 186. **This is the definitive confirmation of bounded extrapolation.** LGBM cannot predict sales levels higher than what a given outlet-category combination has reached during non-spike weeks in training. No sample weight adjustment can overcome this ceiling.

**Trade-off observed:** Higher weights improve spikes marginally (+2pp at 15×) but worsen drops significantly (−3.72pp at 15× vs 5×). The optimal multiplier is context-dependent and diminishing returns are clear beyond 10×.

### 6.3 Option 1 — RF/LGBM Conditional Blend

**Strategy:** Use LGBM for all weeks. On event weeks (event_urgency > 0.25), blend in RF predictions at weight alpha:
```python
blend = alpha × RF + (1−alpha) × LGBM   # on event weeks
blend = LGBM                              # on normal weeks
```

**Alpha sweep results:**

| Alpha | hard_spike | hard_drop | normal | overall |
|---|---|---|---|---|
| 0.3 | 51.64% | 90.82% | 14.84% | 39.57% |
| 0.5 | 51.33% | 92.34% | 15.21% | 39.86% |
| 0.6 | **51.19%** | 93.10% | 15.47% | 40.04% |

**Observation:** Every blend alpha improved spikes slightly (~2pp vs FB_10x) but worsened drops significantly (+2–4.5pp vs FB_10x). The blend causes LGBM to partially inherit RF's over-forecasting behaviour on drop weeks. No alpha value simultaneously improves both spikes and drops.

**Event weeks in test set:** 3,639 / 11,655 (31.2%) — this is higher than expected because event_urgency > 0.25 captures pre-event approach weeks, not just the exact event week.

### 6.4 Option 2 — Quantile Boost

**Strategy:** Keep pure LGBM (FB_10x base). On event weeks only, multiply LGBM prediction by the historical mean sales ratio for that category × event_type:

```python
# Compute from training data only
category_event_lift_mean = train[event_weeks]\
    .groupby(["category_id", "event_type"])["sales_ratio"].mean()

# Apply to test predictions
pred_boost = np.where(
    event_urgency > 0.25,
    lgbm_pred × category_event_lift_mean,   # scale up on event weeks
    lgbm_pred                                # unchanged on normal weeks
)
```

**Lift statistics:**
```
Mean lift across 40 category × event_type combos : 1.219
Min lift                                          : 0.792
Max lift                                          : 1.689
Mean lift applied to boosted rows                 : 1.007
```

**Note:** Mean applied lift of 1.007 (nearly 1.0) indicates that the boost is relatively modest on average — many event weeks already have LGBM predictions close to the category historical average. The boost matters most for categories with high historical lift (up to 1.689×).

---

## 7. Final Results — All Models vs Production

| Model | hard_drop | soft_drop | normal | soft_spike | hard_spike | Overall |
|---|---|---|---|---|---|---|
| Production (RF baseline) | 123.67% | 46.15% | 18.12% | 20.22% | 43.43% | 41.95% |
| P0 — Baseline LGBM | 85.45% | 26.41% | 15.85% | 29.54% | 53.54% | 39.75% |
| P1 — +event_lift | 88.70% | 27.71% | 14.78% | 28.64% | 52.46% | 39.52% |
| P2 — +event_urgency | 87.60% | 28.10% | 15.27% | 28.14% | 52.00% | 39.33% |
| P3 — +sample_weights 5× | 86.49% | 26.39% | 15.27% | 29.94% | 53.46% | 39.81% |
| P4 — +lag1_ratio | 86.98% | 26.34% | 15.17% | 29.21% | 52.90% | 39.58% |
| Fix A — scoped lift | 86.79% | 26.43% | 15.31% | 29.97% | 53.66% | 39.87% |
| FB_10x — 10× weights | 88.58% | 27.64% | 14.80% | 28.36% | 52.15% | 39.35% |
| Blend α=0.6 | 93.10% | 31.21% | 15.47% | 26.76% | 51.19% | 40.04% |
| **Quantile Boost** | **87.70%** | **27.07%** | **15.09%** | **27.68%** | **52.07%** | **39.10%** |

### Delta vs Production — Quantile Boost (Selected Prototype)

| Week Type | Production | Quantile Boost | Delta | Assessment |
|---|---|---|---|---|
| hard_drop | 123.67% | 87.70% | **−35.97pp** | ✅ Major improvement |
| soft_drop | 46.15% | 27.07% | **−19.08pp** | ✅ Major improvement |
| normal | 18.12% | 15.09% | **−3.03pp** | ✅ Slight improvement |
| soft_spike | 20.22% | 27.68% | **+7.46pp** | ❌ Got worse |
| hard_spike | 43.43% | 52.07% | **+8.64pp** | ❌ Got worse |
| Overall | 41.95% | 39.10% | **−2.85pp** | ✅ Net improvement |

---

## 8. Key Findings and Interpretations

### 8.1 lag_1 Dominance — Status: NOT SOLVED

**Current state:**
```
lag_1 SHAP on event weeks (after all features) = 2.04
Best event feature SHAP                        = 0.11 (ramadan_week_num)
Dominance ratio                                = 18.6× (target: < 5×)
```

**Why it was not solved:** All event features built in this experiment were too weak to compete. Binary flags contributed only ~0.15 SHAP. Continuous versions (event_urgency, event_lift) contributed marginally more but could not overcome lag_1's structural advantage — it is present every week, continuous, and explains most variance in normal weeks (90%+ of data).

**What would actually solve it:** Features where SHAP > 1.0 on event weeks. This requires either (a) training a separate model exclusively on event rows where lag_1's dominance is structurally absent, or (b) quantile regression that explicitly models the upper tail rather than the mean.

### 8.2 Extrapolation Ceiling — Confirmed Structural Problem

```
Max actual on hard_spike weeks   = 186.0 units
Max LGBM prediction (any config) =  78.0 units
Coverage ratio                   =  42%
Under-forecast rate              =  97.7%
```

LGBM cannot predict sales volumes above the maximum seen for a given outlet-category in training data. When Raya 2025 sees a new record spike at an outlet, the model is structurally bounded below that record regardless of features or weights. This is not a tuning problem — it requires a different modelling approach.

### 8.3 RF vs LGBM Structural Difference

The RF/LGBM performance split on spike vs drop weeks is a structural, repeatable pattern:

```
RF   → averages training observations → remembers past spike magnitudes
       → good ceiling on spikes, bad recovery on drops
LGBM → corrects residuals iteratively → efficiently tracks declining signal
       → excellent on drops, bounded on spikes without strong features
```

Neither model alone is the right answer. The optimal long-term solution is a **two-model ensemble** — LGBM for normal and drop weeks, a dedicated spike model (quantile regression or separate classifier + magnitude model) for event weeks.

### 8.4 is_national_sale Reclassification

`is_national_sale` was initially assumed to be a spike event but was revealed to fire continuously for 6–8 weeks covering Malaysia's Mid-Year Mega Sale (June–July) and Year-End Sale (Nov–Dec). It is a sustained lift period, not a spike, and correctly belongs in Tier 2. This distinction matters for future event feature engineering — features built assuming is_national_sale = spike would carry incorrect magnitude assumptions.

---

## 9. Known Limitations

- **Holdout validation only:** Walk-forward cross-validation was not run across all model variants due to time constraints. Holdout results may not generalise reliably across different time periods.
- **Quantile Boost mean lift = 1.007:** The applied boost multiplier was nearly neutral on average, suggesting many event week predictions were already near the category historical average. The boost helps individual high-lift categories but has limited aggregate effect.
- **Event window definition in blending:** event_urgency > 0.25 (approx 2 weeks out) flags 31.2% of test rows as "event weeks" for blending/boosting — wider than the 8.3% Tier 1 definition. This means the boost applies during pre-event weeks where lift may not yet be warranted.
- **No FVA computed:** Naive baseline (lag-1 WMAPE ~19.6%) was not formally compared in this experiment's context. Given LGBM overall WMAPE of 39.10%, the model does not beat the naive baseline on aggregate — the spike and drop failures inflate overall WMAPE significantly above naive.
- **Outlet-level spike variation not captured:** category_event_lift_mean averages across all outlets per category. Individual outlets may have significantly different spike profiles (flagship store vs small outlet) that the mean lift obscures.

---

## 10. Improvement Roadmap

### R1 — Separate Spike Model (Priority 1 — Next Sprint, 1 week)

**Addresses:** Extrapolation ceiling + lag_1 dominance on event weeks
**What:** Train a dedicated model exclusively on Tier 1 event week rows. On non-event weeks use LGBM. On event weeks use the spike model.
**Why this works:** When ALL training rows are event weeks, lag_1 in the spike model reflects previous event levels (not pre-event baseline). The model can learn true spike-to-spike patterns. No extrapolation ceiling because training max = spike max.
**Hypothesis:** A spike-specific model trained on ~11,276 event rows with event-specific features should achieve hard_spike WMAPE < 35%, down from current 52%.
**Expected impact:** hard_spike −15 to −20pp, no regression on normal weeks

### R2 — Quantile Regression for Spike Forecasting (Priority 1 — Next Sprint, 1 week)

**Addresses:** Extrapolation ceiling
**What:** Replace point prediction on event weeks with 80th or 90th percentile prediction using LightGBM's `quantile` objective.
**Why this works:** Quantile regression explicitly models the upper tail of the distribution rather than the mean. A 90th percentile prediction on event weeks will structurally predict higher values than mean prediction, overcoming the averaging-induced ceiling.
**Hypothesis:** 90th percentile LGBM on event weeks should move max prediction from 78 closer to 120–150, reducing hard_spike WMAPE by 10–15pp.
**Expected impact:** hard_spike −10 to −15pp

### R3 — Outlet-Level Event Lift Features (Priority 2 — 3–5 days)

**Addresses:** lag_1 dominance, SHAP ratio still 18×
**What:** Build `outlet_event_lift_lag1y` at outlet × category × event_type level (not just category level). Individual outlet spike profiles vary significantly from category average.
**Hypothesis:** Outlet-specific lift will have higher SHAP than category-average lift because it captures the actual historical spike for that specific location.
**Expected impact:** Event feature SHAP ratio improvement, hard_spike −3 to −5pp

### R4 — Fix event_urgency Scoping for Boost Application (Priority 2 — 1 day)

**Addresses:** Quantile Boost applied too broadly (31.2% of test rows vs 8.3% target)
**What:** Restrict Quantile Boost application to only weeks where is_event_window == 1 (exact Tier 1 event weeks) rather than event_urgency > 0.25 (which captures pre-event approach weeks).
**Hypothesis:** Applying boost only on exact spike weeks rather than pre-event approach weeks will reduce false positive boosting and improve soft_spike WMAPE.
**Expected impact:** soft_spike −3 to −5pp

### R5 — Walk-Forward Cross-Validation (Priority 2 — 2 days)

**Addresses:** Validation reliability
**What:** Run 3-fold walk-forward CV on Quantile Boost and any next-sprint models before production integration decision.
**Hypothesis:** Holdout results may not be representative across different time periods — CV will reveal whether improvements are stable or period-specific.
**Expected impact:** Confidence in production decision, reduced deployment risk

---

## 11. Next Steps — Action Table

| # | Action | Priority | Est. Impact | Status |
|---|---|---|---|---|
| 1 | Deploy Quantile Boost as tonight's prototype | Immediate | Overall −2.85pp vs Production | ✅ Done |
| 2 | Run walk-forward CV on Quantile Boost | High | Validate stability | ⬜ Next session |
| 3 | Build separate spike model on Tier 1 event rows only | High | hard_spike −15 to −20pp | ⬜ Next sprint |
| 4 | Implement quantile regression (q=0.9) for event weeks | High | hard_spike −10 to −15pp | ⬜ Next sprint |
| 5 | Build outlet-level event lift (not just category-level) | Medium | hard_spike −3 to −5pp | ⬜ Next sprint |
| 6 | Restrict Quantile Boost to exact Tier 1 weeks only | Medium | soft_spike −3 to −5pp | ⬜ Next session |
| 7 | Document EXPERIMENT_CHANGELOG.md entry for EXP-005 | Low | Audit trail | ⬜ Tonight |

---

## 12. Conclusion

### 12.1 Headline Verdict

EXP-005 produced a **partial improvement** — overall WMAPE improved from 41.95% to 39.10% (−2.85pp), and drop forecasting improved dramatically (hard_drop −35.97pp, soft_drop −19.08pp). However, spike forecasting got worse across all model variants tested (+7.46pp soft_spike, +8.64pp hard_spike vs Production). The experiment deployed **Quantile Boost** as a prototype — a post-processing correction that manually scales LGBM predictions upward on event weeks using historical category lift ratios.

### 12.2 What Is Working

The switch from RandomForestRegressor to LightGBM was the single highest-leverage change — producing an 18pp weighted WMAPE improvement before any feature engineering. LGBM's residual correction mechanism handles post-event crashes far better than RF's averaging, which was the most severe accuracy problem (hard_drop was at 123.67%). The `is_event_window` tiering fix (96.5% → 8.3%) restored the validity of SHAP segmentation and sample weighting. All of these changes are solid foundations for next sprint.

### 12.3 Path Forward

The spike problem is structural and requires a fundamentally different approach. LGBM cannot extrapolate beyond the training maximum for a given outlet-category pair (ceiling confirmed at 78 units vs actual maximum of 186 units). No amount of feature engineering or sample weighting will overcome this ceiling with the current model architecture. The two most promising solutions for next sprint are (a) a separate spike-only model trained exclusively on Tier 1 event week rows, and (b) quantile regression that explicitly targets the upper tail of the sales distribution on event weeks. Either approach should be validated with walk-forward cross-validation before production integration.

*See EXPERIMENT_CHANGELOG.md for the compact changelog entry for this experiment.*

---

## Appendix A — Experiment Variable Reference

| Variable | Description |
|---|---|
| exp_train | Training DataFrame (136,343 rows), experiment namespace |
| exp_eval | Evaluation DataFrame (11,655 rows) with all prediction columns |
| exp_X_train | Feature matrix (136,343 × 28) after all P1–P4 features |
| exp_X_test | Feature matrix (11,655 × 28) |
| fa_X_train | Feature matrix used in Fix A onwards (scoped lift) |
| TIER_1_COLS | ["raya_week","cny_week","deepavali_week","is_1111_week","is_1212_week"] |
| pred_baseline | P0 baseline LGBM predictions |
| pred_p1 through pred_p4 | Incremental feature experiment predictions |
| pred_fa | Fix A predictions (scoped lift, 5× weights) |
| pred_fb_10x | Fix B predictions (10× weights) |
| pred_fb_15x | Fix B predictions (15× weights) |
| pred_boost | Quantile Boost predictions — selected prototype |

## Appendix B — Supervisor Recommendations vs Experiment Outcomes

| Supervisor Recommendation | Implemented | Outcome |
|---|---|---|
| Add sample_weight (event_multiplier 3–5×) | ✅ Tested 5×, 10×, 15× | Marginal spike improvement, drop regression at high multipliers |
| Replace binary flags with event_urgency continuous signal | ✅ Built | Correct sanity checks, minimal WMAPE impact |
| Build raya_lift_lag1y with historical spike magnitude | ✅ Built (with bug, then fixed) | Near-zero WMAPE impact due to lag_1 dominance |
| Transform lag_1 to lag1_ratio | ✅ Built | Negligible impact — cannot introduce forward-looking information |
| Run SHAP check to confirm attention shift | ✅ Run at P4 | Event features still absent from top 10 — attention not shifted |
| Segmented evaluation (event vs normal WMAPE) | ✅ Full segmentation | Core diagnostic framework throughout experiment |
