---
name: experiment-documenter
description: >
  Generates structured ML experiment documentation for the Al-Ikhsan demand forecasting project.
  Use this skill any time the user wants to document, log, or report on a forecasting experiment —
  including phrases like "document my experiment", "log this run", "write up the results",
  "add to the changelog", "create experiment report", "write result_exp_XXX", or "update the changelog".
  Also triggers when the user shares metrics (WMAPE, MAE, RMSE, Bias, FVA) and wants them recorded,
  or describes a change they made and asks what to do with it. Produces two outputs: a detailed
  result_exp_XXX.md report and a formatted EXPERIMENT_CHANGELOG.md entry. Always use this skill
  when experiment results or model changes need to be documented, even if the user just says
  "I ran an experiment" or "write this up".
---

# Experiment Documenter

Produces two canonical documentation artifacts for every Al-Ikhsan forecasting experiment:

1. **`result_exp_XXX.md`** — Full experiment report (setup, results, interpretation, roadmap)
2. **`EXPERIMENT_CHANGELOG.md` entry** — Compact, changelog-formatted summary to append

---

## Skill Workflow

### Step 1 — Gather Inputs

Collect the following from the user's message (or ask for missing items):

**Required:**
- Experiment number (e.g., `002`)
- Phase: `data_cleaning | feature_engineering | feature_selection | model_training | hyperparameter_tuning | evaluation | bugfix | infrastructure`
- Change description (what was modified vs. the previous experiment)
- Rationale (why the change was made)
- Metrics: WMAPE, MAE, RMSE, Bias (holdout + CV if available)
- Per-category breakdown (if available)
- Verdict: `KEEP | REVERT | NEUTRAL | INVESTIGATE`
- MLflow run name / ID
- Pipeline configuration: the printed CONFIGURATION SUMMARY block from the notebook **and** the full contents of `configs/config_notebook.yaml`. If the user does not provide these, read `configs/config_notebook.yaml` from the workspace and ask the user to paste the printed config summary.

**Optional but valuable:**
- Feature importance rankings
- FVA vs. naive baseline
- CV fold breakdown
- Next action items (R-codes like R1, R2…)
- Feature set changes (added/removed features)

If core metrics are missing, ask before proceeding. If optional data is missing, note it as "Not recorded" in the report.

---

### Step 2 — Produce `result_exp_XXX.md`

Follow the exact section structure below. See `references/result_template.md` for a worked example.

**Section structure:**

```
# {Title} — Experiment Results

> Experiment: EXP-{number}
> Date: {date}
> Author: Tan Jun Jie
> Pipeline Version: {version if known}
> Status: Completed | In Progress

## 1. Experiment Setup
- Parameter table (aggregation level, target, model config, validation, feature count, etc.)

### Configuration
Always include two subsections immediately after the parameter table:
1. **Runtime configuration summary** — the printed `CONFIGURATION SUMMARY` block from the pipeline notebook, wrapped in a fenced code block.
2. **Full config file** (`configs/config_notebook.yaml`) — the entire YAML contents, wrapped in a fenced `yaml` code block.

If the user did not supply the printed summary, ask for it. Always read `configs/config_notebook.yaml` from the workspace to get the latest YAML.

- Feature set table with group/feature/count breakdown
- Rationale for any deviations from baseline setup

## 2. Results Summary
### 2.1 Model Comparison Table (Holdout)
  Columns: Model | MAE | WMAPE | RMSE | Bias
  Always include Naive baseline row for comparison.

### 2.2 Forecast Value Added (FVA)
  FVA = (Naive WMAPE − Model WMAPE) / Naive WMAPE × 100%
  Positive = model beats naive. Negative = model destroys value.

### 2.3 Cross-Validation Fold Breakdown (if available)
  Columns: Fold | MAE | WMAPE | Bias

### 2.4 Per-Category Holdout Performance (if available)
  Columns: Category | Weeks | Total Qty | Avg/Week | MAE | WMAPE | Bias | Assessment
  Assessment: Good (<20%), Acceptable (20–25%), Moderate (25–35%), Poor (>35%), Unforecastable (>100%)

### 2.5 Feature Importance (if available)
  Columns: Rank | Feature | Splits | Interpretation

## 3. Interpretation & Justification
  3.1 Headline finding (did model beat naive? why/why not?)
  3.2 Category-level observations
  3.3 Feature behaviour observations
  3.4 Bias analysis
  3.5 CV pattern analysis (fold-over-fold trend)

## 4. Known Limitations
  Bullet list: data volume, category sparsity, distribution shift, etc.

## 5. Improvement Roadmap
  Priority 1 (immediate, <1 day)
  Priority 2 (data-driven, 3–5 days)
  Priority 3 (architectural, 1–2 weeks)
  Priority 4 (advanced/research)
  Each item: R{n}: Title → Addresses → What → Hypothesis → Expected Impact

## 6. Next Steps (Action Table)
  Columns: # | Action | Owner | Priority | Est. Impact

## 7. Conclusion
  2–3 paragraphs summarising: (a) headline verdict, (b) what's working, (c) path forward.
  Always end with a reference to EXPERIMENT_CHANGELOG.md.
```

**Tone and style rules:**
- Be analytical and precise — this is a data science audit trail, not a summary
- Use bold for headline numbers (e.g., **25.77%**)
- Always state FVA explicitly — never bury the lead on whether the model beats naive
- Use hypothesis framing: "My hypothesis for why this happens…"
- Distinguish observations (what happened) from interpretations (why it happened)
- Roadmap items should include Expected Impact estimates (e.g., "WMAPE −2–4pp")

---

### Step 3 — Produce EXPERIMENT_CHANGELOG.md Entry

Use this exact format. Keep it compact — one entry per experiment.

```markdown
### EXP-{number}: {Short Descriptive Title}
- **Date:** YYYY-MM-DD
- **Phase:** {phase}
- **Change:** {1-2 sentences describing what changed}
- **Rationale:** {1-2 sentences on why}
- **Result:**
  - **Naive WMAPE: {X}%** | MAE: {X} | RMSE: {X} | Bias: {X}
  - **{Model} Holdout WMAPE: {X}%** | MAE: {X} | RMSE: {X} | Bias: {X}
  - **{Model} CV: WMAPE {X}% ± {X}%** | MAE {X} ± {X}
  - **FVA vs. Naive: {X}%** ({positive/negative direction note})
  - Per-category highlights (best and worst performers, unforecastable categories)
  - Feature importance highlights (dominant features)
  - Key anomaly or finding (1 sentence)
- **Verdict:** {KEEP | REVERT | NEUTRAL | INVESTIGATE} — {1-sentence justification}
- **Next actions:** {comma-separated R-codes}
- **MLflow Run:** {run_name or run_id}
```

Also update the **Quick Reference table** at the top of the changelog:

```markdown
| EXP-{number} | YYYY-MM-DD | {Change Summary} | {MAE} | {RMSE} | {WMAPE}% | {VERDICT} |
```

---

### Step 4 — Output Delivery

- Present `result_exp_XXX.md` as the primary file
- Present the changelog entry as a clearly labelled code block for the user to append
- Remind the user to update the **Best WMAPE so far** header in the changelog if the new experiment sets a new record
- If verdict is KEEP, remind user to update the next experiment's baseline reference

---

## Metric Reference

| Metric | Formula | Good threshold |
|--------|---------|---------------|
| WMAPE | Σ\|actual−forecast\| / Σactual | < 20% (retail category level) |
| MAE | Mean absolute error (units) | Lower is better |
| RMSE | Root mean squared error | Sensitive to large errors |
| Bias | Mean(forecast − actual) | Near 0; negative = under-predict |
| FVA | (Naive WMAPE − Model WMAPE) / Naive WMAPE | Positive = model adds value |

**Assessment thresholds for per-category WMAPE:**
- Good: < 20%
- Acceptable: 20–25%
- Moderate: 25–35%
- Poor: 35–100%
- Unforecastable: > 100% (exclude from aggregate reporting)

**Forecastability rule:** Categories averaging < 50 units/week should be flagged as unforecastable and excluded from aggregate WMAPE calculations.

---

## Project Constants (Al-Ikhsan)

- **Naive baseline (lag-1):** WMAPE 19.60%, MAE 180.66, RMSE 483.38, Bias −24.36
- **Aggregation:** Weekly × Category
- **Target variable:** `Sales Qty`
- **Validation strategy:** Walk-forward CV, 3 expanding folds, 1-week embargo, 13-week holdout
- **Primary stack:** LightGBM, Optuna, MLflow, DVC, pandas, scikit-learn
- **Author:** Tan Jun Jie
- **Forecastable categories (baseline):** FOOTBALL, TRAINING, SANDAL, RUNNING, KIDS, LIFESTYLE (6 core; BASKETBALL, OUTDOOR, FREE GIFT, RUGBY flagged as low-volume)

Update these constants in the references file if the project configuration changes.

---

## Reference Files

- `references/result_template.md` — Full worked example of a result_exp_XXX.md (EXP-001)
- `references/changelog_template.md` — Annotated changelog format with field guidance