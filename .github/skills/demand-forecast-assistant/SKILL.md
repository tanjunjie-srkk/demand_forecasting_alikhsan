---
name: demand-forecast-assistant
description: Helps with demand forecasting tasks in this repository, including feature checks, leakage checks, and model evaluation summaries.
---

# When to use this skill
Use this skill when working on:
- weekly demand forecasting pipelines
- feature engineering sanity checks
- leakage audits for time series
- model metric interpretation and next-step recommendations

# Repository context
- Main notebook: notebooks/training_pipeline_interactive.ipynb
- Training entry point: train.py
- Pipeline modules: src/
- Configs: configs/config.yaml and configs/config_notebook.yaml
- Outputs: output/

# Instructions
1. Preserve the existing stage-based workflow used in the training notebook.
2. Avoid data leakage: all target-derived features must use lagging/shift logic.
3. Keep train/validation/test splits strictly time-aware.
4. Report model quality with MAE, RMSE, MAPE, WMAPE, and Bias when available.
5. Prefer minimal code changes and explain why each change is needed.

# Suggested response format
1. What was checked
2. What is correct
3. Risks found
4. Proposed fix
5. Validation steps

# Example prompts
- Review Stage 4 feature engineering for leakage risks and suggest fixes.
- Explain why WMAPE is high for specific categories and suggest improvements.
- Add a compact diagnostics cell to the notebook for category coverage and date range checks.
