"""Evaluation metrics for demand forecasting.

Metric suite (Stage 7 of pipeline plan):
  - MAE, RMSE — data science accuracy metrics
  - MAPE, WMAPE — business-interpretable percentage error
  - Bias — systematic over/under-forecasting direction
  - Coverage — prediction interval reliability
  - Per-category segmented evaluation
  - Forecast Value Added (FVA) — improvement over baseline
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------------------------------------------------------------------------
# Core scalar metrics
# ---------------------------------------------------------------------------


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (excludes zero actuals)."""
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error (volume-weighted).

    WMAPE = sum(|actual - forecast|) / sum(actual) × 100
    Primary production metric — robust to zero-sales rows.
    """
    total = np.sum(np.abs(y_true))
    if total == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / total * 100)


def bias_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Forecast bias.  Positive → under-forecast, negative → over-forecast."""
    return float(np.mean(y_true - y_pred))


def coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> float:
    """Prediction interval coverage (% of actuals within bounds)."""
    within = (y_true >= y_lower) & (y_true <= y_upper)
    return float(np.mean(within) * 100)


# ---------------------------------------------------------------------------
# Composite metric dict
# ---------------------------------------------------------------------------


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute the full metric suite for model comparison."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape(y_true, y_pred),
        "WMAPE": wmape(y_true, y_pred),
        "Bias": bias_metric(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Segmented evaluation
# ---------------------------------------------------------------------------


def compute_category_metrics(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred_col: str,
    group_col: str = "Category",
) -> pd.DataFrame:
    """Compute per-category metrics for segmented evaluation."""
    group_cols = group_col if isinstance(group_col, list) else [group_col]
    rows: list[dict[str, Any]] = []
    for name, group in df.groupby(group_cols):
        y_true = group[y_true_col].values
        y_pred = group[y_pred_col].values
        metrics = compute_regression_metrics(y_true, y_pred)
        # name is a tuple when grouping by multiple columns, scalar otherwise
        name_tuple = name if isinstance(name, tuple) else (name,)
        for col, val in zip(group_cols, name_tuple):
            metrics[col] = val
        metrics["n_weeks"] = len(group)
        metrics["actual_total"] = float(y_true.sum())
        rows.append(metrics)

    result = pd.DataFrame(rows)
    col_order = (
        group_cols
        + ["n_weeks", "actual_total", "MAE", "RMSE", "MAPE", "WMAPE", "Bias"]
    )
    return result[[c for c in col_order if c in result.columns]]


# ---------------------------------------------------------------------------
# Forecast Value Added
# ---------------------------------------------------------------------------


def forecast_value_added(
    baseline_metrics: dict[str, float],
    model_metrics: dict[str, float],
    metric: str = "WMAPE",
) -> float:
    """FVA: percentage improvement of model over baseline.

    FVA = (baseline_metric - model_metric) / baseline_metric × 100
    Positive FVA = model is better.
    """
    baseline_val = baseline_metrics.get(metric, 0)
    model_val = model_metrics.get(metric, 0)
    if baseline_val == 0:
        return 0.0
    return float((baseline_val - model_val) / baseline_val * 100)


# Needed for type hints in compute_category_metrics
from typing import Any
