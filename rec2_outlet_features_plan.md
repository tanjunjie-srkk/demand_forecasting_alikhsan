# Rec 2 Implementation Plan — Outlet Features & Regional Partition
**Project:** Al-Ikhsan Sports Demand Forecasting  
**Author:** Tan Jun Jie  
**Target Notebook:** `stage2b_external_features_study.ipynb` (extended to Outlet × Category granularity)  
**Experiment Reference:** EXP-004 (proposed)

---

## Context from Existing Notebook

Your `stage2b_external_features_study.ipynb` operates at **Category aggregation** level. The existing pipeline structure is:

- **Data loading:** `load_datasets` → `build_weekly_timeseries` → aggregate to Category × Week
- **Feature families:** 6 existing groups (Lag, Rolling Stats, Cumulative, Derived, Calendar, Category ID) + 6 external groups
- **Evaluation framework:** 4-method importance (Pearson, MI, Tree, Permutation) + ablation study
- **Key finding from Stage 2b:** Binary flags beat proximity windows at current data volume — same logic applies to outlet features (start simple)

The new notebook (`stage2c_outlet_features_study.ipynb`) mirrors Stage 2b's structure but operates at **Outlet × Category** granularity and adds outlet-level features as a new feature family.

---

## Implementation Plan

### Phase 0 — Prerequisites (before writing code)

1. Confirm `outlet_master` has usable columns. From the existing `load_datasets` call, `datasets["outlet_master"]` is already loaded. You need to verify it contains: `outlet_code`, `state`, `region`, `outlet_type` (or equivalent). Run a quick `.info()` and `.head()` on it.

2. Define your **region mapping**. Malaysia has 13 states + 3 federal territories. Group them into 4–5 regions:
   - `North`: Perlis, Kedah, Penang, Perak
   - `Central`: Selangor, KL, Putrajaya
   - `South`: Negeri Sembilan, Melaka, Johor
   - `East Coast`: Kelantan, Terengganu, Pahang
   - `East Malaysia`: Sabah, Sarawak, Labuan

3. Confirm `min_weeks = 26` filter is applied at Outlet × Category level (EXP-003 canonical setting).

---

### Phase 1 — Data Layer (`stage2c` Section 1)

**Goal:** Produce an `outlet_features` dataframe with one row per outlet.

```python
# Outlet feature engineering
outlet_features = outlet_master[["outlet_code", "state", "outlet_type"]].copy()

# Derive region from state
STATE_TO_REGION = {
    "Selangor": "Central", "Kuala Lumpur": "Central", "Putrajaya": "Central",
    "Penang": "North", "Kedah": "North", "Perlis": "North", "Perak": "North",
    "Johor": "South", "Melaka": "South", "Negeri Sembilan": "South",
    "Kelantan": "East Coast", "Terengganu": "East Coast", "Pahang": "East Coast",
    "Sabah": "East Malaysia", "Sarawak": "East Malaysia", "Labuan": "East Malaysia",
}
outlet_features["region"] = outlet_features["state"].map(STATE_TO_REGION)

# Label encode for tree models
from sklearn.preprocessing import LabelEncoder
for col in ["state", "region", "outlet_type"]:
    le = LabelEncoder()
    outlet_features[f"{col}_encoded"] = le.fit_transform(outlet_features[col].fillna("Unknown"))
```

Then merge into the Outlet × Category time series:
```python
ts_outlet = weekly_sku_ts.groupby(["Week Start", "outlet_code", "Category"])...
ts_outlet = ts_outlet.merge(outlet_features, on="outlet_code", how="left")
```

**Validate:** Check merge coverage (no outlet should be missing region).

---

### Phase 2 — Feature Family Definition (`stage2c` Section 4)

Add a new feature family block to `FEATURE_FAMILIES`:

```python
OUTLET_FEATURES = {
    "Outlet Static": [
        "state_encoded",
        "region_encoded",
        "outlet_type_encoded",
    ],
    # Phase 2 additions (after importance check proves Phase 1):
    # "Outlet × Event": ["region_is_northeast_monsoon", "region_is_east_coast_flood_season"],
}
```

Keep this **minimal for the first run** — 3 features only. The importance study will tell you if it's worth adding more.

---

### Phase 3 — Four-Method Importance Study (`stage2c` Section 4)

Mirror Stage 2b's 4-method framework exactly, but now the feature matrix includes outlet static features alongside the existing 17 + 6 external features.

Key difference from Stage 2b: **group the permutation importance by outlet**, not just category. You want to know: does `state_encoded` add value above and beyond what `Category ID` already captures?

```python
# Check: does outlet feature importance survive after controlling for category?
# Run permutation importance with Category_encoded present — if state_encoded
# still ranks high, it's capturing outlet variance, not just category variance.
```

**Expected finding:** `region_encoded` and `outlet_type_encoded` should rank above `state_encoded` because they're coarser and more generalisable with limited training samples per state.

---

### Phase 4 — Ablation Study (`stage2c` Section 5)

Run the same family-by-family ablation as Stage 2b:

| Config | Features |
|--------|----------|
| Baseline | Existing 17 features |
| + External | Baseline + 6 external features (from Stage 2b) |
| + Outlet Static | Baseline + External + state/region/outlet_type |
| + Region × Event | Baseline + External + Outlet + region×event interactions |
| Full | All of the above |

**What to watch:** If `+ Outlet Static` reduces WMAPE by >1pp vs `+ External`, it justifies the feature family. If it's <0.5pp improvement, defer until data volume grows.

---

### Phase 5 — Regional × Event Interactions (`stage2c` Section 6)

Only proceed here if Phase 4 shows outlet features are useful. This is the "Rec 2 advanced" step.

```python
# Example: Northeast monsoon flag is only relevant for East Coast outlets
ts_outlet["region_northeast_monsoon"] = (
    (ts_outlet["region"] == "East Coast") & 
    (ts_outlet["is_northeast_monsoon"] == 1)
).astype(int)

# School holiday effect may differ by region (some states have different holiday calendars)
ts_outlet["region_school_holiday"] = (
    ts_outlet["region_encoded"].astype(str) + "_" + 
    ts_outlet["is_school_holiday"].astype(str)
)
```

**Leakage check:** All outlet features are static (known at planning time) or calendar-based — no leakage risk.

---

### Phase 6 — Tier Classification & Output (`stage2c` Section 8)

Same tier logic as Stage 2b:
- **Tier 1:** MAE delta < 0 in ablation + statistically significant effect + no collinearity with existing features
- **Tier 2:** Mixed signals
- **Tier 3:** Theoretically sound, insufficient data
- **Reject:** No signal or degrades

Output files:
```
output/
  outlet_feature_ranking.csv
  recommended_outlet_features.yaml
```

---

## Integration Back into Main Pipeline

Once tier classification is done, integrate into `feature_engineering.py`:

```python
# In build_features():
if include_outlet_features:
    df = df.merge(outlet_features[["outlet_code", "state_encoded", "region_encoded", "outlet_type_encoded"]], 
                  on="outlet_code", how="left")
```

Add `include_outlet_features` flag to `config_notebook.yaml` — same pattern as `include_external_calendar`.

---

## Experiment ID & Documentation

| Item | Value |
|------|-------|
| Experiment | EXP-004 |
| Phase | `feature_engineering` |
| New features | `state_encoded`, `region_encoded`, `outlet_type_encoded` (Phase 1) |
| Baseline | EXP-003 (Outlet × Category, min_weeks=26, +6 external features) |
| Expected WMAPE impact | −1 to −3pp if outlet type/region carry signal |
| Risk | Low — static features, no leakage, fallback is simply not including them |

---

## Suggested File Structure

```
notebooks/
  stage2b_external_features_study.ipynb   ← existing (Category level)
  stage2c_outlet_features_study.ipynb     ← new (Outlet × Category level)

src/features/
  feature_engineering.py                  ← add outlet feature builder
  build_outlet_features.py                ← new script, mirrors build_external_calendar.py

dataset/
  external/
    external_calendar_features.csv        ← existing
    outlet_features.csv                   ← new (static, one row per outlet)
```

---

## Agent Prompt (for use with a coding agent)

Use this prompt to ask a coding agent to implement this plan:

---

> **Context:** I am working on a demand forecasting project for Al-Ikhsan Sports, a Malaysian sports retail chain. The production model granularity is Outlet × Category (weekly). The existing pipeline uses LightGBM, with walk-forward CV (3 folds, 1-week embargo, 13-week holdout). The current feature set has 17 base features + 6 external calendar features (from `stage2b_external_features_study.ipynb`).
>
> **Task:** Create a new Jupyter notebook `stage2c_outlet_features_study.ipynb` that mirrors the structure of the existing `stage2b_external_features_study.ipynb` but:
>
> 1. Operates at **Outlet × Category** granularity (not Category only)
> 2. Adds a new feature family called `"Outlet Static"` containing: `state_encoded`, `region_encoded`, `outlet_type_encoded` — derived from the `outlet_master` dataset already loaded by `load_datasets()`
> 3. Builds a `STATE_TO_REGION` mapping for Malaysian states into 5 regions: North, Central, South, East Coast, East Malaysia
> 4. Runs the same **4-method importance evaluation** (Pearson, MI, Tree-based, Permutation) as Stage 2b, with all existing + external + outlet features combined
> 5. Runs the same **ablation study** (family-by-family MAE comparison), adding: `+ Outlet Static` and `+ Region × Event` interaction configs
> 6. Adds a **Region × Event interaction section** that creates interaction features between `region` and: `is_northeast_monsoon`, `is_school_holiday` — only after outlet static features are proven useful in ablation
> 7. Outputs `outlet_feature_ranking.csv` and `recommended_outlet_features.yaml` to the `output/` directory
> 8. Adds a new `build_outlet_features.py` script under `src/features/` that builds the outlet static feature CSV
> 9. Adds `include_outlet_features: true` flag to `config_notebook.yaml`, controlled the same way as `include_external_calendar`
>
> **Key constraints:**
> - Use the same `config_notebook.yaml` and `load_datasets()` as the existing notebooks
> - Keep `min_weeks = 26` as the forecastable SKU filter
> - All outlet features must be static (known at forecast time) — no leakage
> - Start with only 3 outlet features in Phase 1; do not add region × event interactions until ablation confirms outlet static features are useful (MAE delta < 0)
> - Mirror the markdown section structure of `stage2b_external_features_study.ipynb` exactly (Setup, Coverage Analysis, Correlation, 4-Method Importance, Ablation, Interaction Study, Leakage Audit, Tier Classification)
>
> **Reference file:** `stage2b_external_features_study.ipynb` (attached) — use this as the structural template.
