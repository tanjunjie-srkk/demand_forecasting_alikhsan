# Production Pipeline V1 — Tiered Forecasting System
## GitHub Copilot Implementation Prompt

> **Project:** Al-Ikhsan Sports Demand Forecasting
> **Author:** Tan Jun Jie
> **Date:** 2026-04-12
> **Objective:** Build a production-ready tiered forecasting pipeline that routes Outlet × Category groups to either Naive (lag-1) or LightGBM + Quantile Boost based on demand volume classification

---

## 1. CONTEXT — What Has Been Built So Far

### 1.1 Repository Structure (Existing)

```
src/
├── agent/                          ← Agent pipeline (post-forecast analysis)
│   ├── models.py                   ← Shared dataclasses (ValidationResult, ExplanationResult, etc.)
│   ├── pipeline.py                 ← Orchestrator: Step 0 → 1 → 2 → 3
│   ├── llm_client.py               ← Azure OpenAI wrapper
│   ├── event_context_generator.py  ← Step 0: Feature flags → human-readable string
│   ├── agent_b_validator.py        ← Step 1: Forecast validation (deterministic + LLM)
│   ├── agent_c_explainer.py        ← Step 2: SHAP → narrative explanation
│   └── agent_d_recommender.py      ← Step 3: Order quantity recommendations
├── data/
│   └── data_loader.py              ← Loads raw sales CSVs
├── features/
│   └── feature_engineering.py      ← Lag, rolling stats, calendar features
├── pipeline/
│   └── order_quantity.py           ← MOH-driven order recommendations
└── tracking/
    └── experiment_logger.py        ← MLflow experiment tracking

configs/
└── config.yaml                     ← ML pipeline config

notebooks/
├── revenue_fva_wmape.ipynb         ← Current experiment notebook (source of this pipeline)
└── agent_pipeline.ipynb            ← Agent pipeline walkthrough
```

### 1.2 Experiment History (Key Decisions That Led Here)

| EXP | Finding | Decision |
|-----|---------|----------|
| EXP-003 | Finer aggregation = more training data = positive FVA | Outlet × Category locked as production granularity |
| EXP-004 | min_weeks=26 threshold; sparse groups don't affect WMAPE | Keep all groups, use min_weeks=26 |
| EXP-006 | LightGBM + Quantile Boost = 39.10% WMAPE (best overall) | Quantile Boost selected as production model |
| Step 1.3 (notebook) | 3 demand volume buckets with clear WMAPE gradient | Low-volume groups → Naive fallback |

### 1.3 Demand Volume Bucket Analysis (From Step 1.3)

```
   Demand Bucket  # Groups  # Rows  Avg Demand/wk  Revenue Share (%)  WMAPE (%)  MAE  Bias
     Low (<5/wk)       333    2912            3.2                6.6       58.1 1.47  0.64
Medium (5–20/wk)       578    7086           10.2               51.5       45.6 3.72  0.59
   High (>20/wk)       130    1657           34.1               41.9       34.0 9.63  0.70
```

**Design decision:** Two-tier system (not three). Low (<5/wk) → Naive. Medium + High combined → LightGBM + Quantile Boost.

### 1.4 Quantile Boost Mechanics (From EXP-006)

Quantile Boost is a **post-processing step** applied on top of LightGBM predictions during event weeks:

```python
# TRAINING TIME: Compute category × event_type lift multipliers from training data only
category_event_lift_mean = train_data[event_week_mask] \
    .groupby(["Category", "event_type"])["sales_ratio"].mean()

# INFERENCE TIME: Apply to predictions
pred_boost = np.where(
    event_urgency > 0.25,                          # event week detected
    lgbm_pred * category_event_lift_mean,           # scale up
    lgbm_pred                                       # unchanged on normal weeks
)
```

**Key variables:**
- `sales_ratio` = actual_qty / rolling_mean_4w (computed per row in training)
- `event_type` = which Tier 1 event is active (raya_week, cny_week, deepavali_week, is_1111_week, is_1212_week)
- `event_urgency` = continuous signal [0, 1] indicating proximity to a Tier 1 event
- Mean applied lift = 1.007 (modest on average, but up to 1.689× for high-lift categories like KIDS during Ramadan)

**Tier 1 event columns:** `["raya_week", "cny_week", "deepavali_week", "is_1111_week", "is_1212_week"]`

---

## 2. WHAT TO BUILD — Tiered Production Pipeline

### 2.1 Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                    TRAINING PHASE (Offline)                          │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Raw Sales CSV                                                       │
│       │                                                              │
│       ▼                                                              │
│  ┌─────────────────────────────┐                                     │
│  │ Stage 1: Data Loading       │                                     │
│  │ (data_loader.py — existing) │                                     │
│  └──────────┬──────────────────┘                                     │
│             ▼                                                        │
│  ┌─────────────────────────────┐                                     │
│  │ Stage 2: Weekly Timeseries  │                                     │
│  │ Aggregate to Outlet×Category│                                     │
│  └──────────┬──────────────────┘                                     │
│             ▼                                                        │
│  ┌─────────────────────────────┐                                     │
│  │ Stage 3: Filter Forecastable│                                     │
│  │ min_weeks=26               │                                      │
│  └──────────┬──────────────────┘                                     │
│             ▼                                                        │
│  ┌─────────────────────────────┐                                     │
│  │ Stage 4: Feature Engineering│                                     │
│  │ 28 features (22 base + 6   │                                      │
│  │ from EXP-006)              │                                      │
│  └──────────┬──────────────────┘                                     │
│             ▼                                                        │
│  ┌──────────────────────────────────────────────┐                    │
│  │ ★ Stage 5: DEMAND VOLUME CLASSIFICATION (NEW)│                    │
│  │                                               │                   │
│  │  For each Outlet × Category group:            │                   │
│  │    avg_weekly_demand = mean(Sales Qty) over    │                   │
│  │                        training period         │                   │
│  │                                               │                   │
│  │  if avg_weekly_demand < 5:                    │                   │
│  │      bucket = "low"     → NAIVE               │                   │
│  │  else:                                        │                   │
│  │      bucket = "performing" → LGBM + QB        │                   │
│  │                                               │                   │
│  │  OUTPUT: group_classification_df              │                   │
│  │    columns: [Outlet, Category,                │                   │
│  │              avg_weekly_demand, bucket]        │                   │
│  │                                               │                   │
│  │  Save as: artifacts/group_classification.csv  │                   │
│  └──────────┬───────────────────────────────────┘                    │
│             │                                                        │
│      ┌──────┴──────┐                                                 │
│      ▼             ▼                                                 │
│  ┌────────┐  ┌──────────────────────────┐                            │
│  │  LOW   │  │     PERFORMING           │                            │
│  │ groups │  │     groups               │                            │
│  │        │  │                          │                            │
│  │ No     │  │ Stage 6: Train/Test Split│                            │
│  │ model  │  │ Walk-forward CV          │                            │
│  │ needed │  │         │                │                            │
│  │        │  │         ▼                │                            │
│  │ Store  │  │ Stage 7: Train LightGBM  │                            │
│  │ lag_1  │  │ (FB_10x: 10× sample wt  │                            │
│  │ lookup │  │  on Tier 1 event weeks)  │                            │
│  │        │  │         │                │                            │
│  │        │  │         ▼                │                            │
│  │        │  │ Stage 8: Compute QB      │                            │
│  │        │  │ Multipliers              │                            │
│  │        │  │ (category × event_type   │                            │
│  │        │  │  lift from training data) │                            │
│  │        │  │         │                │                            │
│  │        │  │         ▼                │                            │
│  │        │  │ Save: model.pkl,         │                            │
│  │        │  │   qb_multipliers.json,   │                            │
│  │        │  │   feature_list.json      │                            │
│  └────┬───┘  └──────────┬───────────────┘                            │
│       │                 │                                            │
│       └────────┬────────┘                                            │
│                ▼                                                     │
│  ┌──────────────────────────────────┐                                │
│  │ Stage 9: Evaluation (Holdout)    │                                │
│  │                                  │                                │
│  │ For LOW groups:                  │                                │
│  │   y_pred = lag_1 (last week qty) │                                │
│  │                                  │                                │
│  │ For PERFORMING groups:           │                                │
│  │   y_pred = LGBM prediction       │                                │
│  │   if event_urgency > 0.25:       │                                │
│  │     y_pred *= qb_multiplier      │                                │
│  │                                  │                                │
│  │ Combine → unified holdout eval   │                                │
│  │ Compute: WMAPE, MAE, FVA, Bias   │                                │
│  │   per-bucket and overall          │                                │
│  └──────────┬───────────────────────┘                                │
│             ▼                                                        │
│  ┌──────────────────────────────────┐                                │
│  │ Training Artifacts (saved)       │                                │
│  │                                  │                                │
│  │ artifacts/                       │                                │
│  │ ├── model_lgbm.pkl               │                                │
│  │ ├── qb_multipliers.json          │                                │
│  │ ├── group_classification.csv     │                                │
│  │ ├── feature_list.json            │                                │
│  │ └── training_metadata.json       │                                │
│  └──────────────────────────────────┘                                │
└──────────────────────────────────────────────────────────────────────┘


┌──────────────────────────────────────────────────────────────────────┐
│                   INFERENCE PHASE (Weekly)                            │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  New week's data arrives                                             │
│       │                                                              │
│       ▼                                                              │
│  ┌──────────────────────────────┐                                    │
│  │ Load artifacts:              │                                    │
│  │  - group_classification.csv  │                                    │
│  │  - model_lgbm.pkl            │                                    │
│  │  - qb_multipliers.json       │                                    │
│  │  - feature_list.json         │                                    │
│  └──────────┬───────────────────┘                                    │
│             ▼                                                        │
│  ┌──────────────────────────────┐                                    │
│  │ Feature engineering          │                                    │
│  │ (same pipeline as training)  │                                    │
│  └──────────┬───────────────────┘                                    │
│             ▼                                                        │
│  ┌──────────────────────────────────────────┐                        │
│  │ Route by group_classification            │                        │
│  │                                          │                        │
│  │  LOW groups:                             │                        │
│  │    forecasted_qty = lag_1                │                        │
│  │    forecast_method = "naive"             │                        │
│  │                                          │                        │
│  │  PERFORMING groups:                      │                        │
│  │    forecasted_qty = model.predict(X)     │                        │
│  │    if event_urgency > 0.25:              │                        │
│  │      forecasted_qty *= qb_multiplier     │                        │
│  │    forecast_method = "lgbm_qb"           │                        │
│  └──────────┬───────────────────────────────┘                        │
│             ▼                                                        │
│  ┌──────────────────────────────────────────┐                        │
│  │ Output: forecast_df                      │                        │
│  │                                          │                        │
│  │  Columns:                                │                        │
│  │   - outlet_id        (str)               │                        │
│  │   - category          (str)               │                        │
│  │   - forecast_week     (str, ISO week)     │                        │
│  │   - forecasted_qty    (float)             │                        │
│  │   - forecast_method   (str: "naive" or    │                        │
│  │                        "lgbm_qb")         │                        │
│  │   - demand_bucket     (str: "low" or      │                        │
│  │                        "performing")      │                        │
│  │   - avg_weekly_demand (float)             │                        │
│  └──────────┬───────────────────────────────┘                        │
│             ▼                                                        │
│  ┌──────────────────────────────────────────┐                        │
│  │ ★ BRIDGE TO AGENT PIPELINE              │                        │
│  │                                          │                        │
│  │ Generates all 5 inputs the agent needs:  │                        │
│  │  1. forecast_df     (from above)         │                        │
│  │  2. actuals_df      (reshape from ts)    │                        │
│  │  3. shap_df         (SHAP on PERFORMING  │                        │
│  │                      groups only)         │                        │
│  │  4. inventory_df    (from ERP/POS)       │                        │
│  │  5. external_features (dict for target   │                        │
│  │                        week)              │                        │
│  └──────────┬───────────────────────────────┘                        │
│             ▼                                                        │
│  ┌──────────────────────────────────────────┐                        │
│  │ Agent Pipeline (existing)                │                        │
│  │  Step 0: Event Context Generator         │                        │
│  │  Step 1: Agent B — Forecast Validator    │                        │
│  │  Step 2: Agent C — SHAP Explainer        │                        │
│  │  Step 3: Agent D — Order Recommender     │                        │
│  └──────────────────────────────────────────┘                        │
└──────────────────────────────────────────────────────────────────────┘
```

### 2.2 New Files to Create

```
src/pipeline/
├── tiered_forecaster.py         ← Core: TieredForecaster class
├── demand_classifier.py         ← Demand volume bucket classification
├── quantile_boost.py            ← Quantile Boost multiplier computation + application
├── forecast_bridge.py           ← Bridge layer: ML output → Agent pipeline input format
└── __init__.py                  ← Update exports

artifacts/                       ← Persisted training artifacts (gitignored)
├── model_lgbm.pkl
├── qb_multipliers.json
├── group_classification.csv
├── feature_list.json
└── training_metadata.json
```

---

## 3. DETAILED SPECIFICATIONS PER FILE

### 3.1 `demand_classifier.py` — Demand Volume Classification

```python
"""
Demand Volume Classifier for Tiered Forecasting.

Classifies each Outlet × Category group into demand buckets
based on average weekly sales during the training period.

Design decision (from Step 1.3 analysis):
  - Low (<5 units/week): 333 groups, 6.6% revenue, 58.1% WMAPE
    → Naive lag-1 forecast (model adds no value here)
  - Performing (≥5 units/week): 708 groups, 93.4% revenue
    → LightGBM + Quantile Boost (39.10% WMAPE from EXP-006)
"""

VOLUME_THRESHOLD = 5  # units/week — boundary between Low and Performing

class DemandClassifier:
    """
    Attributes:
        threshold (float): Demand volume cutoff. Default 5 units/week.
        group_col (list[str]): Grouping columns. Default ["Outlet", "Category"].
        target_col (str): Target variable. Default "Sales Qty".

    Methods:
        fit(train_df) -> self:
            Compute avg_weekly_demand per group from training data.
            Store as self.classification_df with columns:
                [Outlet, Category, avg_weekly_demand, bucket, forecast_method]
            Where:
                bucket = "low" if avg_weekly_demand < threshold else "performing"
                forecast_method = "naive" if low else "lgbm_qb"

        get_group_mask(df, bucket) -> pd.Series[bool]:
            Return boolean mask for rows belonging to the specified bucket.

        get_classification() -> pd.DataFrame:
            Return the classification DataFrame.

        save(path) -> None:
            Save classification to CSV.

        load(path) -> self:
            Load classification from CSV.

        summary() -> dict:
            Return {"low": {"count": N, "revenue_pct": X},
                    "performing": {"count": N, "revenue_pct": X}}
    """
```

### 3.2 `quantile_boost.py` — Quantile Boost Post-Processing

```python
"""
Quantile Boost Post-Processing Module.

Computes and applies category × event_type lift multipliers
to LightGBM predictions on event weeks.

From EXP-006:
  - Base model: LightGBM with FB_10x (10× sample weights on Tier 1 event rows)
  - Boost applied when: event_urgency > 0.25
  - Multiplier = mean(sales_ratio) per Category × event_type from training data
  - sales_ratio = actual_qty / rolling_mean_4w
  - Tier 1 event columns: ["raya_week", "cny_week", "deepavali_week",
                            "is_1111_week", "is_1212_week"]
"""

TIER_1_COLS = ["raya_week", "cny_week", "deepavali_week", "is_1111_week", "is_1212_week"]
EVENT_URGENCY_THRESHOLD = 0.25

class QuantileBooster:
    """
    Attributes:
        tier_1_cols (list[str]): Tier 1 event flag columns.
        urgency_threshold (float): Minimum event_urgency to trigger boost. Default 0.25.

    Methods:
        fit(train_df, target_col="Sales Qty", rolling_mean_col="rolling_mean_4w") -> self:
            1. Identify event weeks: any row where at least one TIER_1_COL == 1
            2. Compute sales_ratio = target_col / rolling_mean_col for event rows
            3. Determine event_type per row (which Tier 1 event is active)
            4. Compute multipliers = groupby(["Category", "event_type"])["sales_ratio"].mean()
            5. Store as self.multipliers (dict or DataFrame)

        apply(predictions, df) -> np.ndarray:
            For each row in df:
              if event_urgency > self.urgency_threshold:
                  lookup multiplier for (Category, active_event_type)
                  boosted_pred = prediction * multiplier
              else:
                  boosted_pred = prediction
            Return array of boosted predictions.

        save(path) -> None:
            Save multipliers as JSON.

        load(path) -> self:
            Load multipliers from JSON.

        get_multipliers() -> pd.DataFrame:
            Return multipliers as DataFrame with columns:
            [Category, event_type, multiplier, n_samples]
    """
```

### 3.3 `tiered_forecaster.py` — Main Orchestrator

```python
"""
Tiered Production Forecaster — V1 Prototype.

Orchestrates the two-tier forecasting system:
  Tier 1 (Low demand <5/wk)    → Naive lag-1 forecast
  Tier 2 (Performing ≥5/wk)    → LightGBM + Quantile Boost

This module handles both training and inference phases.

Dependencies:
  - demand_classifier.py (DemandClassifier)
  - quantile_boost.py (QuantileBooster)
  - src/features/feature_engineering.py (existing)
  - src/data/data_loader.py (existing)
"""

class TieredForecaster:
    """
    Attributes:
        config (dict): Pipeline config loaded from config.yaml
        classifier (DemandClassifier): Demand volume classifier
        booster (QuantileBooster): Quantile Boost post-processor
        model (LGBMRegressor): Trained LightGBM model (only for performing groups)
        features (list[str]): Feature column names
        artifacts_dir (Path): Directory for saving/loading artifacts

    Methods:
        train(ts_features_df, config) -> dict:
            Full training pipeline:

            1. Classify groups:
               classifier = DemandClassifier(threshold=5)
               classifier.fit(train_data)

            2. Split data by bucket:
               performing_mask = classifier.get_group_mask(ts_features_df, "performing")
               ts_performing = ts_features_df[performing_mask]

            3. Train/test split (walk-forward, existing logic):
               Use config["validation"] settings
               Same holdout/CV strategy as current notebook

            4. Train LightGBM on PERFORMING groups only:
               - Features: 28 features (22 base + 6 from EXP-006)
               - Sample weights: 10× on Tier 1 event rows (FB_10x config)
               - LightGBM params from config.yaml or Optuna best
               - n_estimators=1000, early_stopping_rounds=50

            5. Compute Quantile Boost multipliers:
               booster = QuantileBooster()
               booster.fit(train_performing_data)

            6. Generate holdout predictions (combined):
               For performing groups: model.predict(X_test) → apply booster
               For low groups: lag_1 values from test data

            7. Evaluate:
               Compute WMAPE, MAE, Bias per bucket and overall
               Compute FVA vs naive for performing groups
               Log to MLflow if tracker available

            8. Save artifacts:
               model → artifacts/model_lgbm.pkl
               booster → artifacts/qb_multipliers.json
               classifier → artifacts/group_classification.csv
               features → artifacts/feature_list.json
               metadata → artifacts/training_metadata.json

            Return: {
                "holdout_metrics": {...},
                "per_bucket_metrics": {...},
                "fva": float,
                "n_low_groups": int,
                "n_performing_groups": int,
                "artifacts_path": str
            }

        predict(new_data_df) -> pd.DataFrame:
            Inference pipeline:

            1. Load artifacts (if not already loaded)
            2. Engineer features (same pipeline as training)
            3. Classify each group using saved classification
            4. Route:
               LOW → forecasted_qty = lag_1
               PERFORMING → forecasted_qty = model.predict(X)
                            → apply Quantile Boost if event week
            5. Return forecast_df with columns:
               [outlet_id, category, forecast_week, forecasted_qty,
                forecast_method, demand_bucket, avg_weekly_demand]

        save_artifacts(dir_path) -> None
        load_artifacts(dir_path) -> None

        evaluate_holdout(y_true, y_pred, groups_df) -> dict:
            Compute metrics segmented by bucket:
            - overall WMAPE, MAE, Bias
            - per-bucket WMAPE, MAE, Bias
            - FVA vs pure naive baseline
            - revenue-weighted breakdown
    """
```

### 3.4 `forecast_bridge.py` — ML → Agent Pipeline Bridge

```python
"""
Bridge Layer: Tiered Forecaster → Agent Pipeline.

Transforms ML pipeline outputs into the exact format required
by the Agent Pipeline (src/agent/pipeline.py).

Addresses all 5 gaps from agent_doc.md Section 7:
  Gap 1: forecast_df construction (attach metadata to predictions)
  Gap 2: SHAP value computation (only for PERFORMING groups)
  Gap 3: actuals_df reshaping (rename + aggregate)
  Gap 4: external_features dict extraction
  Gap 5: inventory_df sourcing (from ERP/POS CSV)
"""

class ForecastBridge:
    """
    Methods:
        build_forecast_df(predictions, test_data, classifier) -> pd.DataFrame:
            Construct forecast_df matching agent input contract:

            Columns (required by agent):
                outlet_id       → renamed from "Outlet"
                category        → renamed from "Category"
                forecast_week   → derived from "Week Start" as ISO week string
                forecasted_qty  → from predictions array (LGBM+QB or naive)

            Additional columns (for traceability):
                forecast_method → "naive" or "lgbm_qb"
                demand_bucket   → "low" or "performing"

        build_actuals_df(ts_features_df) -> pd.DataFrame:
            Reshape historical actuals to agent format:

            FROM: ts_features_df with [Outlet, Category, Week Start, Sales Qty]
            TO:   actuals_df with [outlet_id, category, week, actual_qty]

            Code:
                actuals_df = (
                    ts_features_df
                    .groupby(["Outlet", "Category", "Week Start"])["Sales Qty"]
                    .sum().reset_index()
                    .rename(columns={
                        "Outlet": "outlet_id",
                        "Category": "category",
                        "Week Start": "week",
                        "Sales Qty": "actual_qty"
                    })
                )

        build_shap_df(model, X_test, forecast_df) -> pd.DataFrame:
            Compute SHAP values for PERFORMING groups only.
            Low-demand groups get forecast_method="naive" so
            SHAP is not applicable (no model involved).

            Code:
                import shap
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
                # Use agent_c_explainer.build_shap_dataframe() for conversion
                shap_df = build_shap_dataframe(
                    shap_values, feature_names, forecast_df,
                    explainer.expected_value
                )

            Columns:
                outlet_id, category, base_value, <feature_1>, <feature_2>, ...

        build_external_features(ts_features_df, target_week) -> dict:
            Extract feature flags for the forecast target week:

            Return:
                {
                    "ramadan_week_num": int,
                    "is_national_sale": int (0/1),
                    "is_school_holiday": int (0/1),
                    "is_epl_season": int (0/1),
                    "is_monsoon": int (0/1),
                    "school_reopen_proximity": int
                }

            Note: Map ML feature names → agent feature names:
                "is_northeast_monsoon" → "is_monsoon"
                "is_school_reopen_pre2w" → "school_reopen_proximity"

        build_inventory_df(inventory_csv_path) -> pd.DataFrame:
            Load inventory snapshot from ERP/POS export.

            Columns:
                outlet_id      (str)
                category       (str)
                on_hand_stock  (float)
                incoming_stock (float)

            Note: This requires an external data source. If not available,
            return a placeholder DataFrame with zeros and log a warning.

        build_all_inputs(
            predictions, test_data, ts_features_df, model,
            X_test, classifier, target_week,
            inventory_csv_path=None
        ) -> PipelineInputs:
            Convenience method that builds all 5 inputs at once
            and returns a PipelineInputs dataclass ready for
            ForecastAnalysisPipeline.run().
    """
```

---

## 4. FEATURE NAME ALIGNMENT TABLE

The ML pipeline and agent pipeline use slightly different feature names. This mapping must be applied in `forecast_bridge.py`:

| ML Pipeline Feature | Agent Pipeline Feature | Action |
|---------------------|----------------------|--------|
| `Outlet` | `outlet_id` | Rename |
| `Category` | `category` | Rename |
| `Week Start` | `forecast_week` (ISO string) | Convert + rename |
| `Sales Qty` | `actual_qty` / `forecasted_qty` | Rename |
| `lag_1` | `lag_1w` | Rename for SHAP labels |
| `lag_2` | `lag_2w` | Rename for SHAP labels |
| `rolling_mean_4w` | `rolling_mean_4w` | ✅ Matches |
| `is_northeast_monsoon` | `is_monsoon` | Rename |
| `is_school_reopen_pre2w` | `school_reopen_proximity` | Rename |
| `is_ramadan` | `is_ramadan` | ✅ Matches |
| `ramadan_week_num` | `ramadan_week_num` | ✅ Matches |
| `is_epl_season` | `is_epl_season` | ✅ Matches |

---

## 5. SAMPLE WEIGHTS CONFIGURATION (FB_10x from EXP-006)

When training LightGBM on the performing groups, apply 10× sample weights on Tier 1 event rows:

```python
# Build sample weights
TIER_1_COLS = ["raya_week", "cny_week", "deepavali_week", "is_1111_week", "is_1212_week"]
EVENT_WEIGHT_MULTIPLIER = 10

is_tier1_event = train_df[TIER_1_COLS].any(axis=1)
sample_weights = np.where(is_tier1_event, EVENT_WEIGHT_MULTIPLIER, 1.0)

# Pass to LightGBM
model.fit(
    X_train, y_train,
    sample_weight=sample_weights,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
)
```

---

## 6. EVALUATION REQUIREMENTS

The holdout evaluation must report metrics at three levels:

### 6.1 Overall (Combined)
```
Combined WMAPE: X.XX%
Combined MAE:   X.XX
Combined Bias:  X.XX
FVA vs Pure Naive: +X.X%
```

### 6.2 Per Bucket
```
| Bucket      | Groups | WMAPE  | MAE  | Bias  | Revenue % | Method     |
|-------------|--------|--------|------|-------|-----------|------------|
| Low (<5/wk) |    333 | XX.X%  | X.XX | X.XX  |    6.6%   | naive      |
| Performing  |    708 | XX.X%  | X.XX | X.XX  |   93.4%   | lgbm_qb    |
| Overall     |  1,041 | XX.X%  | X.XX | X.XX  |  100.0%   | tiered     |
```

### 6.3 Per Week Type (from EXP-006 segmentation)
```
| Week Type   | WMAPE  | Assessment                |
|-------------|--------|---------------------------|
| hard_drop   | XX.X%  | (ratio < 0.6)             |
| soft_drop   | XX.X%  | (0.6 ≤ ratio < 0.85)     |
| normal      | XX.X%  | (0.85 ≤ ratio ≤ 1.15)    |
| soft_spike  | XX.X%  | (1.15 < ratio ≤ 1.5)     |
| hard_spike  | XX.X%  | (ratio > 1.5)            |
```

---

## 7. TRAINING ARTIFACTS — WHAT TO PERSIST

```python
# artifacts/training_metadata.json
{
    "pipeline_version": "v1.0-tiered",
    "training_date": "2026-04-12",
    "data_range": {"start": "2023-03-27", "end": "2025-10-27"},
    "holdout_range": {"start": "2025-11-03", "end": "2026-01-26"},
    "aggregation_level": ["Outlet", "Category"],
    "volume_threshold": 5,
    "n_groups_total": 1041,
    "n_groups_low": 333,
    "n_groups_performing": 708,
    "revenue_split": {"low": 6.6, "performing": 93.4},
    "feature_count": 28,
    "model_type": "LightGBM",
    "quantile_boost_enabled": true,
    "event_weight_multiplier": 10,
    "tier_1_events": ["raya_week", "cny_week", "deepavali_week", "is_1111_week", "is_1212_week"],
    "holdout_metrics": {
        "overall_wmape": null,
        "overall_mae": null,
        "fva_vs_naive": null,
        "per_bucket": {}
    }
}
```

---

## 8. INTEGRATION TEST CHECKLIST

After building the pipeline, verify:

- [ ] `DemandClassifier.fit()` produces exactly 2 buckets with correct group counts (~333 low, ~708 performing)
- [ ] LightGBM trains ONLY on performing groups (training rows should be ~100K, not ~136K)
- [ ] Quantile Boost multipliers computed from training data only (no data leakage from holdout)
- [ ] Low-group predictions equal exactly lag_1 values (no model involved)
- [ ] Combined holdout WMAPE is reported correctly (revenue-weighted across both tiers)
- [ ] FVA is computed against a pure naive baseline (all groups using lag-1)
- [ ] `forecast_bridge.build_all_inputs()` returns a valid `PipelineInputs` object
- [ ] SHAP values are computed only for performing groups (low groups return NaN/None)
- [ ] Feature names are correctly mapped from ML → agent naming convention
- [ ] All artifacts save and load correctly across sessions
- [ ] Agent pipeline `ForecastAnalysisPipeline.run()` accepts the bridge output without errors

---

## 9. KNOWN CONSTRAINTS & EDGE CASES

1. **New Outlet × Category groups** (not in training): Default to "low" bucket → naive. Cannot classify without history.
2. **Groups near the threshold** (avg demand 4.5–5.5/wk): The 5/wk cutoff is a hard boundary. Future improvement: use FVA-based routing per group instead of volume threshold.
3. **Quantile Boost on non-event weeks**: QB multiplier is only applied when `event_urgency > 0.25`. On normal weeks, predictions are pure LightGBM.
4. **Spike forecasting still unsolved** (from EXP-006): LightGBM has an extrapolation ceiling (max predicted 78 vs actual max 186 on hard_spike weeks). The Quantile Boost helps but does not fully solve this. Future work: separate spike model or quantile regression.
5. **Walk-forward CV not yet validated for Quantile Boost**: EXP-006 used holdout only. R5 from the roadmap (CV validation) is still pending.

---

## 10. EXECUTION ORDER

Build the files in this order:

1. `demand_classifier.py` — standalone, no dependencies on new code
2. `quantile_boost.py` — standalone, no dependencies on new code
3. `tiered_forecaster.py` — depends on (1) and (2) + existing pipeline modules
4. `forecast_bridge.py` — depends on (3) + agent pipeline modules
5. Update `src/pipeline/__init__.py` — export new classes
6. Write integration test notebook or script

---

## 11. QUICK-START USAGE (Target API)

```python
from src.pipeline.tiered_forecaster import TieredForecaster
from src.pipeline.forecast_bridge import ForecastBridge
from src.agent.pipeline import ForecastAnalysisPipeline, PipelineInputs

# ── TRAINING ──
forecaster = TieredForecaster(config)
results = forecaster.train(ts_features)
print(f"Overall WMAPE: {results['holdout_metrics']['wmape']:.2f}%")
print(f"FVA vs Naive: {results['fva']:+.1f}%")
forecaster.save_artifacts("artifacts/")

# ── INFERENCE ──
forecaster.load_artifacts("artifacts/")
forecast_df = forecaster.predict(new_week_data)

# ── BRIDGE TO AGENT ──
bridge = ForecastBridge()
pipeline_inputs = bridge.build_all_inputs(
    predictions=forecast_df,
    test_data=new_week_data,
    ts_features_df=ts_features,
    model=forecaster.model,
    X_test=X_new,
    classifier=forecaster.classifier,
    target_week="2026-W16",
    inventory_csv_path="dataset/v2/POC_AI_CS_ANALYSIS.csv"
)

# ── AGENT PIPELINE ──
agent = ForecastAnalysisPipeline(agent_config)
outputs = agent.run(pipeline_inputs)

# outputs.validated_df      ← forecast validation results
# outputs.explained_df      ← SHAP narratives
# outputs.recommended_df    ← order recommendations
```
