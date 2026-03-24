from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.evaluator import compute_regression_metrics
from src.models.model_factory import create_model
from src.tracking.mlflow_tracker import MLflowTracker


def run_naive_baseline(
    test_df: pd.DataFrame,
    y_test: pd.Series,
    tracker: MLflowTracker,
    run_name: str,
    extra_params: dict[str, Any],
) -> dict[str, Any]:
    with tracker.run(run_name=run_name):
        tracker.set_tag("model_type", "naive")
        tracker.log_params(extra_params)

        y_pred = test_df["lag_1"].values
        metrics = compute_regression_metrics(y_test.values, y_pred)
        tracker.log_metrics(metrics)

    return {
        "name": run_name,
        "metrics": metrics,
        "predictions": y_pred,
        "model": None,
    }


def train_and_evaluate_model(
    model_type: str,
    model_params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    tracker: MLflowTracker,
    run_name: str,
    features: list[str],
    extra_params: dict[str, Any],
) -> dict[str, Any]:
    with tracker.run(run_name=run_name):
        tracker.set_tag("model_type", model_type)
        tracker.log_params({**model_params, **extra_params, "features": features})

        model = create_model(model_type=model_type, model_params=model_params)

        # Log staged training metrics (learning curve) for tree-based models
        if hasattr(model, "n_estimators") and hasattr(model, "staged_predict"):
            model.fit(X_train, y_train)
            for i, y_staged in enumerate(model.staged_predict(X_test), start=1):
                staged_metrics = compute_regression_metrics(y_test.values, y_staged)
                for metric_name, metric_value in staged_metrics.items():
                    tracker.log_metric_step(f"staged_{metric_name}", metric_value, step=i)
            y_pred = model.predict(X_test)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        metrics = compute_regression_metrics(y_test.values, y_pred)
        tracker.log_metrics(metrics)

        if hasattr(model, "feature_importances_"):
            feature_importance = pd.Series(model.feature_importances_, index=features).sort_values(
                ascending=False
            )
            tracker.log_text(feature_importance.to_string(), "feature_importances.txt")

        tracker.log_model(model, artifact_path="model")

    return {
        "name": run_name,
        "metrics": metrics,
        "predictions": np.asarray(y_pred),
        "model": model,
    }
