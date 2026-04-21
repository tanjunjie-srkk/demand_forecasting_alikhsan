"""Model training and evaluation for demand forecasting.

Supports:
  - Naive lag-1 and seasonal naive baselines
  - LightGBM / XGBoost with early stopping
  - Exponential-decay sample weighting
  - Walk-forward cross-validation evaluation
  - MLflow tracking (optional)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.evaluator import compute_regression_metrics
from src.models.model_factory import create_model
from src.tracking.mlflow_tracker import MLflowTracker


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def run_naive_baseline(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    tracker: MLflowTracker | None = None,
    run_name: str = "baseline_naive",
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Naive lag-1 baseline: ŷ(t) = y(t-1)."""
    y_pred = test_df["lag_1"].values
    metrics = compute_regression_metrics(y_test.values, y_pred)

    if tracker is not None:
        with tracker.run(run_name=run_name):
            tracker.set_tag("model_type", "naive_lag1")
            tracker.log_params(extra_params or {})
            tracker.log_metrics(metrics)

    return {
        "name": run_name,
        "metrics": metrics,
        "predictions": y_pred,
        "model": None,
    }


def run_seasonal_naive(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    seasonal_lag: int = 52,
    tracker: MLflowTracker | None = None,
    run_name: str = "baseline_seasonal_naive",
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Seasonal naive baseline: ŷ(t) = y(t-52)."""
    lag_col = f"lag_{seasonal_lag}"
    if lag_col in test_df.columns:
        y_pred = test_df[lag_col].fillna(test_df["lag_1"]).values
    else:
        # Fallback to lag_1 when seasonal lag is not available
        y_pred = test_df["lag_1"].values

    metrics = compute_regression_metrics(y_test.values, y_pred)

    if tracker is not None:
        with tracker.run(run_name=run_name):
            tracker.set_tag("model_type", "seasonal_naive")
            tracker.log_params(extra_params or {})
            tracker.log_metrics(metrics)

    return {
        "name": run_name,
        "metrics": metrics,
        "predictions": y_pred,
        "model": None,
    }


# ---------------------------------------------------------------------------
# Sample weighting
# ---------------------------------------------------------------------------


def compute_sample_weights(
    train_df: pd.DataFrame,
    decay: float = 0.995,
) -> np.ndarray:
    """Exponential-decay sample weights — more recent weeks get higher weight."""
    weeks = pd.to_datetime(train_df["Week Start"])
    max_week = weeks.max()
    weeks_from_end = (max_week - weeks).dt.days / 7
    return np.power(decay, weeks_from_end.values)


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------


def train_and_evaluate_model(
    model_type: str,
    model_params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    tracker: MLflowTracker | None = None,
    run_name: str = "",
    features: list[str] | None = None,
    extra_params: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    sample_weight_decay: float | None = None,
    early_stopping_rounds: int | None = None,
) -> dict[str, Any]:
    """Train a model and evaluate on the test set.

    Supports LightGBM/XGBoost early stopping and exponential-decay
    sample weighting.  MLflow logging is optional.
    """
    # Remove early_stopping_rounds from model params (handled via fit kwargs)
    clean_params = {
        k: v
        for k, v in model_params.items()
        if k != "early_stopping_rounds"
    }
    model = create_model(model_type=model_type, model_params=clean_params)

    fit_kwargs: dict[str, Any] = {}

    # Sample weights
    if sample_weight_decay is not None and train_df is not None:
        fit_kwargs["sample_weight"] = compute_sample_weights(train_df, sample_weight_decay)

    # Early stopping for LightGBM / XGBoost
    is_lgbm = model_type.strip().lower() in {"lightgbm", "lgbm"}
    is_xgb = model_type.strip().lower() in {"xgboost", "xgb"}

    if early_stopping_rounds and (is_lgbm or is_xgb):
        fit_kwargs["eval_set"] = [(X_test, y_test)]
        if is_lgbm:
            import lightgbm as lgb

            fit_kwargs["callbacks"] = [
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ]
        elif is_xgb:
            fit_kwargs["early_stopping_rounds"] = early_stopping_rounds
            fit_kwargs["verbose"] = False

    model.fit(X_train, y_train, **fit_kwargs)
    y_pred = np.clip(model.predict(X_test), 0, None)  # Floor: no negatives

    metrics = compute_regression_metrics(y_test.values, y_pred)

    # MLflow logging
    if tracker is not None:
        run_label = run_name or model_type
        with tracker.run(run_name=run_label):
            tracker.set_tag("model_type", model_type)
            all_params = {**clean_params, **(extra_params or {})}
            if features:
                all_params["features"] = features
            tracker.log_params(all_params)
            tracker.log_metrics(metrics)

            if hasattr(model, "feature_importances_") and features:
                importance = pd.Series(
                    model.feature_importances_, index=features
                ).sort_values(ascending=False)
                tracker.log_text(importance.to_string(), "feature_importances.txt")

            if is_lgbm and hasattr(model, "best_iteration_"):
                tracker.log_metrics({"best_iteration": float(model.best_iteration_)})

            tracker.log_model(model, artifact_path="model")

    return {
        "name": run_name or model_type,
        "metrics": metrics,
        "predictions": np.asarray(y_pred),
        "model": model,
    }


# ---------------------------------------------------------------------------
# Walk-forward CV training
# ---------------------------------------------------------------------------


def train_walk_forward(
    ts: pd.DataFrame,
    folds: list[dict[str, Any]],
    features: list[str],
    target: str,
    model_type: str,
    model_params: dict[str, Any],
    early_stopping_rounds: int | None = 50,
    sample_weight_decay: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and evaluate a model across walk-forward CV folds.

    Returns per-fold results and aggregated CV metrics (mean ± std).
    """
    from src.data.splitter import get_fold_data

    fold_results: list[dict[str, Any]] = []
    all_metrics: list[dict[str, float]] = []

    for fold in folds:
        fold_data = get_fold_data(ts, fold, features, target)

        result = train_and_evaluate_model(
            model_type=model_type,
            model_params=model_params,
            X_train=fold_data["X_train"],
            y_train=fold_data["y_train"],
            X_test=fold_data["X_test"],
            y_test=fold_data["y_test"],
            run_name=f"fold_{fold['fold_idx']}_{model_type}",
            features=features,
            train_df=fold_data["train"],
            sample_weight_decay=sample_weight_decay,
            early_stopping_rounds=early_stopping_rounds,
        )

        result["fold_idx"] = fold["fold_idx"]
        fold_results.append(result)
        all_metrics.append(result["metrics"])

        if verbose:
            m = result["metrics"]
            print(
                f"  Fold {fold['fold_idx']}: "
                f"MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  "
                f"WMAPE={m['WMAPE']:.2f}%"
            )

    # Aggregate CV metrics
    metric_keys = list(all_metrics[0].keys())
    cv_metrics: dict[str, float] = {}
    for key in metric_keys:
        values = [m[key] for m in all_metrics if not np.isnan(m[key])]
        cv_metrics[f"cv_{key}_mean"] = float(np.mean(values))
        cv_metrics[f"cv_{key}_std"] = float(np.std(values))

    return {
        "fold_results": fold_results,
        "cv_metrics": cv_metrics,
        "n_folds": len(folds),
    }
