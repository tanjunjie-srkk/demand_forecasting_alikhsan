# Reference: EXPERIMENT_CHANGELOG.md Format Guide

---

## Changelog Entry Format

Each entry must follow this exact format. One change = one entry. Never combine multiple changes.

```markdown
### EXP-{number}: {Short Descriptive Title}
- **Date:** YYYY-MM-DD
- **Phase:** {phase}
- **Change:** {1-2 sentences}
- **Rationale:** {1-2 sentences}
- **Result:**
  - **Naive WMAPE: {X}%** | MAE: {X} | RMSE: {X} | Bias: {X}
  - **{Model name} Holdout WMAPE: {X}%** | MAE: {X} | RMSE: {X} | Bias: {X}
  - **{Model name} CV: WMAPE {X}% ± {X}%** | MAE {X} ± {X}
  - **FVA vs. Naive: {X}%** ({model is better/worse than naive})
  - Per-category: {BEST_CAT} {X}%, {CAT2} {X}%, ..., {WORST_CAT} {X}%
  - {N} categories unforecastable: {CAT} ({X}%), ...
  - {Key finding, e.g., "Holiday features had zero importance"}
  - Feature importance: `{top_feature}` dominant ({N} splits), followed by ...
  - {Bias note, e.g., "Systematic negative bias (−59.80) — model under-predicts, stock-out risk"}
  - CV Fold 1 ({X}%) >> Fold 2 ({X}%) ≈ Fold 3 ({X}%) — {interpretation}
- **Verdict:** {KEEP | REVERT | NEUTRAL | INVESTIGATE} — {1-sentence justification}
- **Next actions:** {R1 (description), R2 (description), ...}
- **MLflow Run:** {run_name_or_id}
```

---

## Verdict Definitions

| Verdict | When to use |
|---------|------------|
| KEEP | Model/change improves on baseline; ship or carry forward |
| REVERT | Change made things worse; roll back |
| NEUTRAL | No meaningful change in metrics; neither helpful nor harmful |
| INVESTIGATE | Results are ambiguous, mixed, or require root-cause analysis before deciding |

---

## Phase Definitions

| Phase | When to use |
|-------|------------|
| `data_cleaning` | Raw data fixes, outlier removal, schema corrections |
| `feature_engineering` | New features added, existing features transformed |
| `feature_selection` | Features removed from model input |
| `model_training` | Model architecture or algorithm changes |
| `hyperparameter_tuning` | Optuna runs, manual param changes |
| `evaluation` | Metric or CV strategy changes only |
| `bugfix` | Fixing a data leakage bug, pipeline error, etc. |
| `infrastructure` | MLflow setup, DVC tracking, pipeline refactoring |

---

## Quick Reference Table (Header Section)

Maintain this table at the top of EXPERIMENT_CHANGELOG.md. Add a row for each new experiment.

```markdown
| # | Date | Change Summary | MAE | RMSE | WMAPE | Verdict |
|---|------|----------------|-----|------|-------|---------|
| EXP-001 | 2026-03-29 | Baseline LightGBM v1 (17 features, walk-forward CV) | 237.48 | 472.96 | 25.77% | INVESTIGATE |
| — | 2026-03-29 | Naive baseline (lag-1) — benchmark | 180.66 | 483.38 | 19.60% | BASELINE |
```

---

## Header Section to Maintain

At the top of EXPERIMENT_CHANGELOG.md, keep this metadata block updated:

```markdown
# Experiment Changelog

> **Project:** Al-Ikhsan Demand Forecasting  
> **Timeline:** {start} – {end}  
> **Owner:** Tan Jun Jie  
> **Best WMAPE so far:** {X}% ({model name}) | LightGBM v1: 25.77%
```

Update "Best WMAPE so far" whenever a new experiment sets a record.

---

## Append Location

New entries always go **below** the `<!-- ── Entries below this line are auto-appended ── -->` comment, in reverse-chronological order (newest at bottom, or newest at top — maintain consistency with existing order).