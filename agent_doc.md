# Al-Ikhsan Sports — Agent Pipeline Documentation

## Table of Contents

1. [Repository Architecture](#1-repository-architecture)
2. [Module Reference](#2-module-reference)
3. [Pipeline Data Flow](#3-pipeline-data-flow)
4. [Input Contracts](#4-input-contracts)
5. [Output Contracts](#5-output-contracts)
6. [Working Logic](#6-working-logic)
7. [ML → Agent Pipeline Integration Gap](#7-ml--agent-pipeline-integration-gap)

---

## 1. Repository Architecture

```
src/agent/                          ← Agent pipeline package
├── models.py                       ← Shared dataclasses & type definitions
├── pipeline.py                     ← Orchestrator (chains Step 0 → 1 → 2 → 3)
├── llm_client.py                   ← Centralised Azure OpenAI wrapper
├── event_context_generator.py      ← Step 0: Feature flags → human-readable string
├── agent_b_validator.py            ← Step 1: Forecast validation (deterministic + LLM)
├── agent_c_explainer.py            ← Step 2: SHAP → narrative explanation
├── agent_d_recommender.py          ← Step 3: Order quantity recommendations
├── agent_prompt_templates.md       ← Reference doc for LLM prompts
└── validator_agent.py              ← (Legacy / alternative validator)

notebooks/
└── agent_pipeline.ipynb            ← Interactive walkthrough of the agent pipeline

configs/
└── config.yaml                     ← ML pipeline config (features, model params, data paths)
```

### Key Principle
Every agent runs **deterministic logic first** (rules, formulas, thresholds), then optionally sends data to an LLM for contextual enrichment. The entire pipeline can run with **zero API calls** by setting `use_llm_*=False`.

---

## 2. Module Reference

### 2.1 `models.py` — Shared Data Contracts

| Class | Purpose | Key Fields |
|-------|---------|------------|
| `PipelineConfig` | Central config for credentials, toggles, thresholds | `api_key`, `azure_endpoint`, `llm_model`, `use_llm_validator`, `use_llm_explainer`, `use_llm_recommender`, `shap_top_n`, `batch_size` |
| `ValidationResult` | Agent B output per row | `outlet_id`, `category`, `forecast_week`, `forecasted_qty`, `status`, `confidence`, `flags`, `flag_reasons`, `check_tier` |
| `ExplanationResult` | Agent C output per row | `outlet_id`, `category`, `forecasted_qty`, `validation_status`, `top_features`, `narrative`, `flag_commentary` |
| `FeatureExplanation` | Single SHAP feature within ExplanationResult | `feature_name`, `feature_label`, `shap_value`, `direction`, `description` |
| `RecommendationResult` | Agent D output per row | `outlet_id`, `category`, `forecasted_qty`, `on_hand_stock`, `incoming_stock`, `recommended_order_qty`, `urgency`, `timing`, `split_order`, `reasoning` |

**Utility functions:**
- `parse_llm_json(raw)` — Safely parses LLM JSON responses (handles wrapping, markdown fences)
- `results_to_dataframe(results)` — Converts list of dataclass results → `pd.DataFrame`

**Types:**
- `ValidationStatus` = `"approved"` | `"flagged"` | `"rejected"`
- `Urgency` = `"critical"` | `"high"` | `"medium"` | `"low"`
- `Timing` = `"order_now"` | `"order_this_cycle"` | `"defer_1_week"` | `"no_order"`

### 2.2 `pipeline.py` — Orchestrator

| Class/Dataclass | Purpose |
|-----------------|---------|
| `PipelineInputs` | All data needed to run the full pipeline (see [Input Contracts](#4-input-contracts)) |
| `PipelineOutputs` | All results from the pipeline (see [Output Contracts](#5-output-contracts)) |
| `ForecastAnalysisPipeline` | Orchestrator class — chains all 4 steps |

**Key method:** `ForecastAnalysisPipeline.run(inputs: PipelineInputs) → PipelineOutputs`

Internally creates a **shared `LLMClient`** instance used by all agents (single token tracker).

### 2.3 `llm_client.py` — Azure OpenAI Wrapper

| Method | Purpose |
|--------|---------|
| `LLMClient(config)` | Initialises `AzureOpenAI` client |
| `.call(system_prompt, user_message)` | Single LLM call with retry (3 attempts, exponential backoff) |
| `.call_batched(system_prompt, template, records, batch_size)` | Splits records into batches, one LLM call per batch, merges results |
| `.get_usage_summary()` | Returns cumulative token counts + estimated USD cost |

**Retry logic:** Retries on `RateLimitError`, `APIConnectionError`, and `JSONDecodeError`. Raises on `APIError`.

> ⚠️ **Known bug:** `RateLimitError` and `APIConnectionError` are not imported. Add `from openai import RateLimitError, APIConnectionError, AuthenticationError` to fix.

### 2.4 `event_context_generator.py` — Step 0

| Function | Purpose |
|----------|---------|
| `generate_event_context(feature_row, forecast_week)` | Converts external feature dict → human-readable string |

**Logic:** Iterates priority-ordered `EVENT_MAPPINGS` (Ramadan > National Sale > School > EPL > Monsoon). If feature value is truthy → adds active-event sentence. Optionally adds negative context ("No national sale").

**Example output:** `"Forecast week: 2026-W16. Ramadan week 3, EPL season active. No national sale."`

### 2.5 `agent_b_validator.py` — Step 1: Forecast Validator

| Function / Method | Purpose |
|-------------------|---------|
| `compute_historical_stats(actuals_df)` | Aggregates actuals → per outlet×category stats (mean, std, min, max, CV, IQR, last_4w_avg) |
| `_check_hard_rules(row)` | Tier 1: Instant reject (negative, null, >5× mean) |
| `_check_statistical_rules(row)` | Tier 2: Flag for review (>3× mean, z-score spike, zero demand, flat, below min) |
| `AgentBValidator.run(forecast_df, actuals_df, event_context)` | Full validation pipeline |

**Configurable thresholds (in `THRESHOLDS` dict):**
| Threshold | Default | Rule |
|-----------|---------|------|
| `extreme_multiplier` | 5.0 | >5× hist mean → hard reject |
| `max_multiplier` | 3.0 | >3× hist mean → flag |
| `spike_std_dev` | 2.5 | >2.5σ above mean → flag |
| `zero_min_mean` | 5.0 | Zero forecast but mean > 5 → flag |
| `flatness_cv_min` | 0.3 | CV > 0.3 but forecast = trailing avg → flag |
| `min_weeks_for_stats` | 12 | <12 weeks history → flag (low confidence) |

**Cached property:** `validator.hist_stats` — access historical stats after `.run()`.

### 2.6 `agent_c_explainer.py` — Step 2: Forecast Explainer

| Function / Method | Purpose |
|-------------------|---------|
| `preprocess_shap_values(shap_df, top_n)` | Sort SHAP by \|value\|, keep top N per row, add business labels |
| `build_shap_dataframe(shap_values_array, feature_names, forecast_df, base_value)` | Convert raw SHAP arrays → DataFrame format |
| `AgentCExplainer.run(validated_df, shap_df, event_context)` | Full explanation pipeline |
| `AgentCExplainer._build_fallback_narrative(item, top_features)` | Deterministic template narrative (no LLM) |

**Feature label mapping** (`FEATURE_LABELS` dict): Maps raw feature names → business-friendly labels (e.g. `ramadan_week_num` → "Ramadan week effect", `lag_1w` → "Last week's demand").

### 2.7 `agent_d_recommender.py` — Step 3: Order Recommender

| Function / Method | Purpose |
|-------------------|---------|
| `compute_order_quantities(explained_df, inventory_df, hist_stats_df)` | Deterministic order calc: qty, urgency, timing, split logic |
| `AgentDRecommender.run(explained_df, inventory_df, hist_stats_df, event_context)` | Full recommendation pipeline |
| `AgentDRecommender._build_fallback_reasoning(row)` | Deterministic reasoning text (no LLM) |

**Order formula:**
```
Order Qty = max(0, Forecasted Demand − On-Hand Stock − Incoming Stock)
Stock Cover = (On-Hand + Incoming) ÷ Forecasted Demand
```

**Urgency rules:**
| Condition | Urgency |
|-----------|---------|
| Stock cover < 1 week AND no incoming | `critical` |
| Stock cover < 2 weeks AND order > 50% of forecast | `high` |
| Stock cover ≤ 4 weeks | `medium` |
| Stock cover > 4 weeks | `low` |

**Safety overrides:**
- Rejected forecasts → `recommended_order_qty = 0`, `timing = "no_order"`
- Order qty > 2× historical mean → suggest split delivery

---

## 3. Pipeline Data Flow

```
                                ┌──────────────────────────────────┐
                                │    PipelineInputs                │
                                │  ┌──────────────────────────┐   │
                                │  │ forecast_df              │   │
                                │  │ actuals_df               │   │
                                │  │ shap_df                  │   │
                                │  │ inventory_df             │   │
                                │  │ external_features (dict) │   │
                                │  │ forecast_week (str)      │   │
                                │  └──────────────────────────┘   │
                                └────────────┬─────────────────────┘
                                             │
                    ┌────────────────────────┼───────────────────────┐
                    ▼                        ▼                       │
         ┌─────────────────────┐  ┌──────────────────────┐          │
         │ Step 0              │  │ Step 1: Agent B      │          │
         │ Event Context Gen.  │  │ Validator             │          │
         │                     │  │                      │          │
         │ IN:  external_feat  │  │ IN:  forecast_df     │          │
         │ OUT: event_context  │  │      actuals_df      │          │
         │      (string)       │  │      event_context   │          │
         └────────┬────────────┘  │ OUT: validated_df    │          │
                  │               │      hist_stats_df   │          │
                  │               └──────────┬───────────┘          │
                  │                          │                       │
                  │    ┌─────────────────────┤                       │
                  │    ▼                     │                       │
                  │  ┌──────────────────────┐│                       │
                  ├─▶│ Step 2: Agent C      ││                       │
                  │  │ Explainer            ││                       │
                  │  │                      ││                       │
                  │  │ IN:  validated_df    ││                       │
                  │  │      shap_df ◄──────┼┼───────────────────────┘
                  │  │      event_context   ││
                  │  │ OUT: explained_df    ││
                  │  └──────────┬───────────┘│
                  │             │             │
                  │             ▼             │
                  │  ┌──────────────────────┐│
                  └─▶│ Step 3: Agent D      ││
                     │ Recommender          ││
                     │                      ││
                     │ IN:  explained_df    ││
                     │      inventory_df    ││
                     │      hist_stats_df ◄─┘│
                     │      event_context   │
                     │ OUT: recommended_df  │
                     └──────────────────────┘

                                │
                                ▼
                    ┌───────────────────────┐
                    │   PipelineOutputs     │
                    │                       │
                    │ event_context  (str)  │
                    │ validated_df   (DF)   │
                    │ explained_df   (DF)   │
                    │ recommended_df (DF)   │
                    │ hist_stats_df  (DF)   │
                    │ llm_usage      (dict) │
                    └───────────────────────┘
```

---

## 4. Input Contracts

### `forecast_df` — LightGBM model output

| Column | Type | Description |
|--------|------|-------------|
| `outlet_id` | str | Outlet identifier (e.g. `"OUT_012"`) |
| `category` | str | Product category (e.g. `"Footwear"`) |
| `forecast_week` | str | Target week in ISO format (e.g. `"2026-W16"`) |
| `forecasted_qty` | float | Predicted demand quantity |

### `actuals_df` — Historical weekly actuals

| Column | Type | Description |
|--------|------|-------------|
| `outlet_id` | str | Outlet identifier |
| `category` | str | Product category |
| `week` | str | Week label (e.g. `"2025-W01"`) |
| `actual_qty` | float | Actual sales quantity for that week |

**Minimum:** 12 weeks of history per outlet×category for reliable statistical checks (configurable via `min_weeks_for_stats`).

### `shap_df` — SHAP values per forecast row

| Column | Type | Description |
|--------|------|-------------|
| `outlet_id` | str | Outlet identifier |
| `category` | str | Product category |
| `base_value` | float | SHAP expected value (model intercept) |
| `<feature_name>` | float | SHAP value for each feature (one column per feature) |

Feature columns should match the features used during training (e.g. `ramadan_week_num`, `lag_1w`, `rolling_mean_4w`, `is_epl_season`, `outlet_avg_demand`, etc.).

### `inventory_df` — Current stock snapshot

| Column | Type | Description |
|--------|------|-------------|
| `outlet_id` | str | Outlet identifier |
| `category` | str | Product category |
| `on_hand_stock` | float | Units currently in the outlet |
| `incoming_stock` | float | Units already ordered/in-transit |

### `external_features` — Feature flags for the forecast week

```python
{
    "ramadan_week_num": 3,          # 0 = not Ramadan, 1-4 = week number
    "is_national_sale": 0,          # 0/1 binary
    "school_reopen_proximity": 5,   # Weeks until school reopens
    "is_school_holiday": 0,         # 0/1 binary
    "is_epl_season": 1,             # 0/1 binary
    "is_monsoon": 0,                # 0/1 binary
}
```

---

## 5. Output Contracts

### `validated_df` — From Agent B

| Column | Type | Values |
|--------|------|--------|
| `outlet_id` | str | |
| `category` | str | |
| `forecast_week` | str | |
| `forecasted_qty` | float | |
| `status` | str | `"approved"` / `"flagged"` / `"rejected"` |
| `confidence` | str | `"high"` / `"medium"` / `"low"` |
| `flags` | list[str] | e.g. `["negative_forecast"]`, `["high_bound_breach", "spike_detected"]` |
| `flag_reasons` | list[str] | Human-readable explanations for each flag |
| `check_tier` | str | `"hard_rule"` / `"statistical"` / `"contextual_llm"` |

### `explained_df` — From Agent C

| Column | Type | Description |
|--------|------|-------------|
| `outlet_id` | str | |
| `category` | str | |
| `forecast_week` | str | |
| `forecasted_qty` | float | |
| `validation_status` | str | Carried from Agent B |
| `top_features` | list[dict] | Top N SHAP features with labels, values, direction |
| `narrative` | str | Human-readable explanation (LLM or fallback template) |
| `flag_commentary` | str/None | Extra note for flagged rows |

### `recommended_df` — From Agent D

| Column | Type | Description |
|--------|------|-------------|
| `outlet_id` | str | |
| `category` | str | |
| `forecast_week` | str | |
| `forecasted_qty` | float | |
| `on_hand_stock` | float | |
| `incoming_stock` | float | |
| `recommended_order_qty` | int | Units to order (0 if no order needed) |
| `urgency` | str | `"critical"` / `"high"` / `"medium"` / `"low"` |
| `timing` | str | `"order_now"` / `"order_this_cycle"` / `"defer_1_week"` / `"no_order"` |
| `split_order` | bool | Whether to split into 2 deliveries |
| `split_details` | str/None | Split description if applicable |
| `reasoning` | str | Actionable explanation (LLM or fallback) |
| `validation_status` | str | Carried from Agent B |
| `narrative` | str | Carried from Agent C |

---

## 6. Working Logic

### 6.1 Step 0 — Event Context Generator (No LLM)
1. Read external feature dict (same features used for model training)
2. Iterate priority-ordered event mappings (Ramadan > National Sale > School > EPL > Monsoon)
3. If feature value is truthy → add active-event sentence
4. If feature is off → add to negative context ("No national sale")
5. Return a single context string shared by all downstream agents

### 6.2 Step 1 — Agent B: Forecast Validator

**3-tier hybrid approach:**

| Tier | Type | When | Examples |
|------|------|------|----------|
| 1 | Hard rules | Always runs | Negative forecast → REJECT. Null → REJECT. >5× historical mean → REJECT |
| 2 | Statistical rules | Always runs | >3× mean → FLAG. Z-score >2.5σ → FLAG. Zero demand on active outlet → FLAG |
| 3 | LLM contextual | Only for flagged rows | Can UPGRADE flagged → approved if business context explains the anomaly |

**Cost optimisation:** Approved rows skip LLM. Rejected rows skip LLM. Only flagged rows go to LLM.

### 6.3 Step 2 — Agent C: Forecast Explainer

1. **Pre-process SHAP** (deterministic): Sort features by |SHAP value|, keep top N
2. **Map feature names** → business labels (e.g. `ramadan_week_num` → "Ramadan week effect")
3. **LLM narration** (optional): Send top features + status to LLM for 2-3 sentence narrative
4. **Fallback** (no LLM): Template narrative — "Key drivers: X (up ~Y), Z (down ~W)"

### 6.4 Step 3 — Agent D: Order Recommender

1. **Order Qty** = max(0, Forecast − On-Hand − Incoming)
2. **Stock Cover** = (On-Hand + Incoming) ÷ Forecast → weeks of cover
3. **Urgency** classified by stock cover thresholds
4. **Timing** assigned: `order_now` / `order_this_cycle` / `defer_1_week` / `no_order`
5. **Split order** if qty > 2× historical mean → split into 2 deliveries
6. **Override** rejected forecasts → `no_order` (safety)
7. **LLM layer** (optional): Adds business reasoning, can override timing for imminent events

---

## 7. ML → Agent Pipeline Integration Gap

The ML training pipeline (`train.py` → `pipelines/training_pipeline.py`) and the agent pipeline (`src/agent/`) are **currently not connected**. Below is a gap analysis of what each needs.

### 7.1 What the Agent Pipeline Requires vs. What the ML Pipeline Produces

| Agent Input | Required Format | ML Pipeline Status | Gap |
|-------------|----------------|-------------------|-----|
| **`forecast_df`** | DataFrame: `outlet_id`, `category`, `forecast_week`, `forecasted_qty` | ❌ **Not produced.** The ML pipeline returns predictions as `np.ndarray` in a dict (`results["predictions"]`). No outlet/category/week columns attached. | Need a **forecast export step** that attaches outlet_id, category, forecast_week to the prediction array and saves as DataFrame. |
| **`actuals_df`** | DataFrame: `outlet_id`, `category`, `week`, `actual_qty` | ⚠️ **Partially available.** `weekly_sku_outlet_ts` has `Outlet`, `Category`, `Week Start`, `Sales Qty` but column names differ and granularity is SKU-outlet level (not category-outlet). | Need a **column rename/aggregation step**: `Outlet` → `outlet_id`, `Category` → `category`, `Week Start` → `week`, `Sales Qty` → `actual_qty`. Aggregate to category-outlet level. |
| **`shap_df`** | DataFrame: `outlet_id`, `category`, `base_value`, + one column per feature | ❌ **Not produced.** The ML pipeline logs `feature_importances.txt` (model-level) but does NOT compute per-row SHAP values. | Need a **SHAP computation step** post-training: `shap.TreeExplainer(model).shap_values(X_test)` → convert using `build_shap_dataframe()` from `agent_c_explainer.py`. |
| **`inventory_df`** | DataFrame: `outlet_id`, `category`, `on_hand_stock`, `incoming_stock` | ❌ **Not produced.** Optional `stock_lock` data is loaded but not in the required format. | Need an **inventory data source** — either from ERP/POS system export or a manual snapshot. This is external to the ML pipeline. |
| **`external_features`** | Dict: `{ramadan_week_num: N, is_national_sale: 0/1, ...}` | ⚠️ **Available in data.** `build_external_calendar.py` generates these features for all weeks, but the pipeline doesn't extract a single-week dict for the forecast target. | Need a **feature extraction step** that reads the engineered features for the target forecast week and returns a dict. |

### 7.2 Specific Bridging Steps Needed

#### Gap 1: Forecast DataFrame Construction
```
ML output:  results["predictions"] → np.ndarray shape (n_test,)
            split_data["test"]     → Full test DataFrame with metadata

Agent needs: forecast_df with columns [outlet_id, category, forecast_week, forecasted_qty]
```
**Bridge:** After `train_and_evaluate_model()`, take `split_data["test"]` DataFrame, attach predictions, group by outlet×category×week, and rename columns.

#### Gap 2: SHAP Value Computation
```
ML output:  Trained model object (LightGBM)
            X_test feature matrix

Agent needs: shap_df with [outlet_id, category, base_value, feature_1, feature_2, ...]
```
**Bridge:** Add a SHAP step after training:
```python
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap_df = build_shap_dataframe(shap_values, feature_names, forecast_df, explainer.expected_value)
```
`agent_c_explainer.py` already provides `build_shap_dataframe()` for this conversion.

#### Gap 3: Actuals DataFrame Reshaping
```
ML output:  weekly_sku_outlet_ts with columns [Outlet, Category, Week Start, Sales Qty, ...]

Agent needs: actuals_df with columns [outlet_id, category, week, actual_qty]
```
**Bridge:** Aggregate and rename:
```python
actuals_df = (
    weekly_sku_outlet_ts
    .groupby(["Outlet", "Category", "Week Start"])["Sales Qty"]
    .sum()
    .reset_index()
    .rename(columns={
        "Outlet": "outlet_id",
        "Category": "category",
        "Week Start": "week",
        "Sales Qty": "actual_qty",
    })
)
```

#### Gap 4: External Features Dict
```
ML output:  External calendar features exist as columns in the engineered timeseries

Agent needs: dict for the single forecast target week
```
**Bridge:** Extract from the engineered timeseries:
```python
target_row = weekly_sku_ts[weekly_sku_ts["Week Start"] == target_week].iloc[0]
external_features = {
    "ramadan_week_num": target_row.get("ramadan_week_num", 0),
    "is_national_sale": target_row.get("is_national_sale", 0),
    "is_school_holiday": target_row.get("is_school_holiday", 0),
    "is_epl_season": target_row.get("is_epl_season", 0),
    "is_monsoon": target_row.get("is_northeast_monsoon", 0),
    "school_reopen_proximity": target_row.get("is_school_reopen_pre2w", 0),
}
```

#### Gap 5: Inventory Data
```
ML output:  stock_lock features (optional, capacity-level)

Agent needs: inventory_df with [outlet_id, category, on_hand_stock, incoming_stock]
```
**Bridge:** This requires a **separate data source** — real-time or weekly on-hand stock from the ERP/POS system. The ML pipeline's `stock_lock` data represents capacity allocations, not actual on-hand inventory. This must be sourced externally.

### 7.3 Feature Name Alignment

The ML pipeline and agent pipeline use **slightly different feature names**:

| ML Pipeline Feature | Agent Pipeline Feature | Notes |
|---------------------|----------------------|-------|
| `lag_1` | `lag_1w` | Different naming convention |
| `lag_2` | `lag_2w` | |
| `rolling_mean_4w` | `rolling_mean_4w` | ✅ Matches |
| `rolling_std_4w` | (not mapped) | No SHAP label in agent |
| `is_ramadan` | `is_ramadan` | ✅ Matches |
| `ramadan_week_num` | `ramadan_week_num` | ✅ Matches (when external calendar enabled) |
| `is_northeast_monsoon` | `is_monsoon` | Different name |
| `is_school_reopen_pre2w` | `school_reopen_proximity` | Different name + type (binary vs. numeric) |

**Action needed:** Either align names in the ML pipeline config, or add a mapping step in the bridge layer.

### 7.4 Summary: Integration Checklist

| # | Task | Effort | Status |
|---|------|--------|--------|
| 1 | Add forecast export step (predictions → DataFrame with metadata) | Medium | ❌ Not started |
| 2 | Add SHAP computation step post-training | Medium | ❌ Not started |
| 3 | Add actuals aggregation + column rename step | Low | ❌ Not started |
| 4 | Add external features extraction for target week | Low | ❌ Not started |
| 5 | Source real-time inventory data (ERP/POS integration) | High | ❌ External dependency |
| 6 | Align feature names between ML and agent pipelines | Low | ❌ Not started |
| 7 | Create end-to-end script: `train.py` → agent pipeline | Medium | ❌ Not started |
| 8 | Fix `llm_client.py` missing imports (`RateLimitError`, `APIConnectionError`) | Trivial | ❌ Not started |

---

## 8. Order Quantity Pipeline

### 8.1 Overview

**File:** `src/pipeline/order_quantity.py`
**Package init:** `src/pipeline/__init__.py`

The order quantity pipeline computes **monthly order recommendations** using MOH (Month on Hand) as the primary ordering trigger. It reads raw data sources (forecast CSV, closing stock, receiving POs, GTI, SKU master), aggregates them to a configurable level (e.g. Category × Outlet), and produces a fully enriched order plan with urgency, timing, and reasoning.

### 8.2 Functions & Where to Find Them

| Function | Location | Purpose |
|----------|----------|---------|
| `load_and_validate_data(config)` | `order_quantity.py` | Loads 5 data sources (forecast, CS, receiving, GTI, SKU master) and validates required columns |
| `aggregate_on_hand_stock(df_cs, df_sku_master, forecast_weeks, config)` | `order_quantity.py` | CS monthly snapshot → latest on-hand per aggregation key per week |
| `aggregate_incoming_stock(df_receiving, df_sku_master, forecast_weeks, config)` | `order_quantity.py` | In-transit POs → incoming qty per forecast week |
| `aggregate_gti_stock(df_gti, df_sku_master, config)` | `order_quantity.py` | Good-to-issue qty per aggregation key × month |
| `compute_order_quantity(df_forecast, df_on_hand, df_incoming, config, df_gti, hist_stats_df)` | `order_quantity.py` | **Core function** — MOH-driven order qty + urgency + timing + flag + reasoning |
| `generate_order_report(df_orders, config, output_path)` | `order_quantity.py` | Formats and optionally saves CSV report |
| `compute_moh_summary(df_orders)` | `order_quantity.py` | Returns summary dict (counts by flag, urgency, timing) |
| `run_order_quantity_pipeline(config)` | `order_quantity.py` | End-to-end runner combining all steps |
| `_build_reasoning(row, moh_target, overstocked_threshold)` | `order_quantity.py` | Internal helper — generates human-readable reasoning per row |

### 8.3 Configuration

```python
PIPELINE_CONFIG = {
    "aggregation_keys": ["Category", "Outlet"],  # Flexible: any combo of dimensions
    "time_grain": "W-SUN",
    "time_key": "week_start",
    "forecast_horizon_weeks": None,               # None = all weeks
    "safety_stock_pct": 0.0,                      # 0.1 = 10% buffer on demand
    "reference_date": None,                        # Auto-detected from data
    "moh_target": 6,                               # Target months of stock cover
    "overstocked_threshold": 9,                    # Flag overstock above this
    "paths": {
        "forecast":   "output/predicted_demand_holdout.csv",
        "cs":         "dataset/v2/POC_AI_CS_ANALYSIS.csv",
        "receiving":  "dataset/v2/POC_AI_RECEIVING_ANALYSIS.csv",
        "gti":        "dataset/v2/POC_AI_GTI_ANALYSIS.csv",
        "sku_master": "dataset/v2/POC_AI_SKUERP_MASTER.csv",
    },
}
```

### 8.4 MOH-Driven Ordering Logic

**MOH (Month on Hand)** = on-hand stock ÷ monthly demand (with optional safety buffer).

| MOH Range | Status | Action |
|-----------|--------|--------|
| < `moh_target` (6) | 🔴 ORDER | Order to top up to target: `max(0, demand × 6 − on_hand − incoming − gti)` |
| 6 – 9 | ✅ OK | Healthy — no order needed |
| > `overstocked_threshold` (9) | ⚠️ OVER | Overstock — flag for review, hold orders |

### 8.5 Urgency & Timing Classification

| MOH | Urgency | Timing |
|-----|---------|--------|
| < 1 month, no incoming/GTI | `critical` | `order_now` |
| < 2 months | `high` | `order_now` |
| < 4 months | `medium` | `order_this_cycle` |
| < 6 months (target) | `low` | `order_this_cycle` |
| 6 – 9 months | `healthy` | `no_order` |
| > 9 months | `overstock` | `no_order` |

### 8.6 Split Order Logic

When `hist_stats_df` is provided (from Agent B or actuals analysis):

- If `order_qty > 2 × historical mean demand` → suggest splitting into 2 deliveries, 1 month apart
- Prevents warehouse/outlet capacity strain from large single orders

### 8.7 Pipeline Data Flow

```
Raw CSVs (forecast, CS, receiving, GTI, SKU master)
    │
    ├─ load_and_validate_data()
    │       ↓
    ├─ aggregate_on_hand_stock()     → on-hand per agg_key × week
    ├─ aggregate_incoming_stock()    → incoming per agg_key × week
    ├─ aggregate_gti_stock()         → GTI per agg_key × month
    │       ↓
    └─ compute_order_quantity()
            │
            ├─ Aggregate weekly → monthly
            ├─ Merge: forecast ← on_hand ← incoming ← GTI
            ├─ Compute MOH = on_hand / net_demand
            ├─ Compute order_qty (MOH < 6 → top up to 6-month cover)
            ├─ Classify urgency & timing
            ├─ Flag: 🔴 ORDER / ✅ OK / ⚠️ OVER
            ├─ Split order check (if hist_stats available)
            └─ Generate reasoning text
                    ↓
            generate_order_report()  → sorted CSV
            compute_moh_summary()    → summary dict
```

### 8.8 Usage

```python
from src.pipeline.order_quantity import run_order_quantity_pipeline

results = run_order_quantity_pipeline(PIPELINE_CONFIG)

df_orders   = results["orders"]      # Full DataFrame with MOH, urgency, timing, reasoning
report      = results["report"]      # Sorted report (optionally saved as CSV)
moh_summary = results["moh_summary"] # {"needs_order": N, "healthy": N, "overstock": N, ...}
```

### 8.9 Output Columns

| Column | Type | Description |
|--------|------|-------------|
| `*aggregation_keys` | str | e.g. Category, Outlet |
| `order_month` | Period | Monthly aggregation period |
| `predicted_qty` | float | Sum of weekly forecasts for the month |
| `on_hand_qty` | float | Latest CS snapshot for the month |
| `incoming_qty` | float | Sum of in-transit PO qty |
| `gti_qty` | float | Sum of goods-to-issue qty |
| `net_demand` | float | `predicted_qty × (1 + safety_stock_pct)` |
| `MOH` | float | Months of on-hand cover |
| `target_stock` | int | `net_demand × moh_target` |
| `order_qty` | int | Units to order (0 if healthy/overstock) |
| `urgency` | str | `critical` / `high` / `medium` / `low` / `healthy` / `overstock` |
| `timing` | str | `order_now` / `order_this_cycle` / `no_order` |
| `order_flag` | str | 🔴 ORDER / ✅ OK / ⚠️ OVER |
| `split_order` | bool | Whether to split delivery |
| `split_details` | str/None | Split description |
| `reasoning` | str | Human-readable explanation |
