# Reference: result_exp_XXX.md Template

> This is the canonical structure for experiment result reports.
> Based on the actual EXP-001 report from the Al-Ikhsan project.

---

## Header Block

```markdown
# {Short Title} — Experiment Results — v{version}

> **Experiment:** EXP-{number} — {Full Descriptive Title}
> **Date:** {DD Month YYYY}
> **Author:** Tan Jun Jie
> **Pipeline Version:** {version} ({milestone description})
> **Status:** Completed — {Baseline Established | Improvement | Regression | Inconclusive}
```

---

## Section 1: Experiment Setup

Always use a parameter table. Include:

| Parameter | Value |
|-----------|-------|
| Aggregation Level | Weekly × Category |
| Target Variable | `Sales Qty` (weekly unit sales) |
| Model | {model name + key hyperparameters} |
| Baselines | {what baselines were compared} |
| Validation | {CV strategy} |
| Holdout | {holdout period} |
| Feature Count | {N} |
| Forecastable Categories | {N} (list them) |
| Training Rows | {N} |
| Holdout Rows | {N} |
| Primary Metric | WMAPE (volume-weighted) |
| Sample Weighting | {weighting strategy} |

### Feature Set Table

| Group | Features | Count |
|-------|----------|-------|
| Lag Features | `lag_1`, `lag_2`, ... | N |
| Rolling Statistics | `rolling_mean_4w`, ... | N |
| Derived / Trend | `pct_change_1w`, ... | N |
| Calendar / Seasonality | `month`, `sin_week` | N |
| Holiday | `is_ramadan`, `is_cny` | N |
| **Total** | | **N** |

Include a short rationale paragraph if the feature set deviates from the previous experiment.

---

## Section 2: Results Summary

### 2.1 Model Comparison Table

Always include the Naive baseline row. Bold the best value per column.

| Model | MAE | WMAPE | RMSE | Bias |
|-------|-----|-------|------|------|
| **Naive (lag-1)** | **180.66** | **19.60%** | 483.38 | -24.36 |
| Seasonal Naive (lag-52) | ... | ... | ... | ... |
| {This experiment's model} | ... | ... | ... | ... |
| {Model} CV mean ± std | ... ± ... | ...% ± ...% | ... | ... |

### 2.2 Forecast Value Added (FVA)

```
FVA = (Naive WMAPE − Model WMAPE) / Naive WMAPE × 100%
```

| Metric | FVA vs. Naive |
|--------|---------------|
| WMAPE | **{X}%** ({model is better/worse}) |
| MAE | **{X}%** ({model is better/worse}) |

Interpretation: Positive FVA = model adds value. Negative FVA = model destroys value vs naive.

### 2.3 CV Fold Breakdown

| Fold | MAE | WMAPE | Bias |
|------|-----|-------|------|
| Fold 1 (earliest window) | ... | ...% | ... |
| Fold 2 | ... | ...% | ... |
| Fold 3 (most recent window) | ... | ...% | ... |

Note the fold trend — improving fold-over-fold means the model benefits from more data.

### 2.4 Per-Category Holdout Performance

| Category | Weeks | Total Qty | Avg/Week | MAE | WMAPE | Bias | Assessment |
|----------|-------|-----------|----------|-----|-------|------|------------|
| FOOTBALL | 13 | ... | ... | ... | ...% | ... | Good |
| LIFESTYLE | 13 | ... | ... | ... | ...% | ... | Moderate |
| ... | | | | | | | |
| RUGBY | 13 | 33 | 2.5 | ... | ...% | ... | Unforecastable |

Assessment thresholds: Good (<20%), Acceptable (20–25%), Moderate (25–35%), Poor (35–100%), Unforecastable (>100%)

Flag any category < 50 units/week avg as low-volume.

### 2.5 Feature Importance

| Rank | Feature | Splits | Interpretation |
|------|---------|--------|----------------|
| 1 | `lag_1` | 346 | Dominant — last week strongest signal |
| ... | | | |

Zero-importance features should be explicitly called out for potential removal.

---

## Section 3: Interpretation & Justification

### 3.1 Headline Finding

State clearly: did the model beat the naive baseline? What is the FVA?

Example structure:
> "This is the headline finding: **LightGBM's holdout WMAPE (25.77%) is worse than the naive baseline (19.60%)**, yielding a negative FVA of -31.45%."

Then provide hypotheses for the result (numbered list), e.g.:
1. The naive bar is deceptively high because...
2. Insufficient training history because...
3. Too few time series for cross-learning because...

### 3.2 Category-Level Observations

Group categories by performance tier. Identify which categories are dragging aggregate metrics.

### 3.3 Feature Behaviour Observations

Comment on: which features dominated, which had zero importance, any surprises vs. expected.

### 3.4 Bias Analysis

Is the bias systematic? Direction (under-predict = negative, over-predict = positive)? Possible cause?

### 3.5 CV Pattern Analysis

Fold 1 vs Fold 3 trend — is the model data-hungry? Is there distribution shift across folds?

---

## Section 4: Known Limitations

Bullet list. Examples:
- Only ~1 year of training data — no complete seasonal cycles
- 11 categories is too few for robust cross-series learning
- Low-volume categories (<50 units/week) inflate aggregate error metrics
- Sample weighting (exponential decay) may introduce recency bias
- Holiday features have insufficient training instances

---

## Section 5: Improvement Roadmap

Group by priority. Each item uses the R{n} notation.

### Priority 1 — Quick Wins (< 1 day each)

#### R{n}: {Title}
**Addresses:** {observation numbers or issue description}
**What:** {concrete action to take}
**Expected Impact:** {quantitative estimate if possible, e.g., "WMAPE −3–5pp"}

### Priority 2 — Data-Driven Improvements (3–5 days each)
### Priority 3 — Architectural Exploration (1–2 weeks each)
### Priority 4 — Advanced Methods (Research / Long-Term)

---

## Section 6: Next Steps (Action Table)

| # | Action | Owner | Priority | Est. Impact |
|---|--------|-------|----------|-------------|
| 1 | ... | DS | P1 | ... |
| 2 | ... | PM/DS | P2 | ... |

Owner codes: DS (Data Scientist), PM (Project Manager / client liaison)
Priority codes: P1 (immediate), P2 (next sprint), P3 (backlog)

---

## Section 7: Conclusion

Three paragraphs:
1. Headline verdict — is this a success, failure, or neutral? What was the FVA?
2. What's working — pipeline, high-volume categories, feature importance sensibility
3. Path forward — what's the highest-leverage next action?

End with: *"This document will be updated after each subsequent experiment iteration. See `EXPERIMENT_CHANGELOG.md` for the running log of all changes."*