"""Bayesian hyperparameter tuning with Optuna + walk-forward CV.

This module is **optional** — import it only when tuning is enabled.

Requires: ``pip install optuna``

Usage::

    from src.training.tuner import run_optuna_study

    study = run_optuna_study(
        ts=ts_features,
        folds=folds,
        features=features,
        target="Sales Qty",
        n_trials=100,
    )
    print(study.best_params)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def run_optuna_study(
    ts: pd.DataFrame,
    folds: list[dict[str, Any]],
    features: list[str],
    target: str,
    n_trials: int = 100,
    model_type: str = "lightgbm",
    random_state: int = 42,
    verbose: bool = True,
) -> Any:
    """Run Bayesian optimisation with Optuna over walk-forward CV folds.

    Parameters
    ----------
    ts : DataFrame
        Engineered time-series with all features and target.
    folds : list[dict]
        Walk-forward CV fold definitions from ``splitter.walk_forward_split``.
    features : list[str]
        Feature columns to use for training.
    target : str
        Target column name.
    n_trials : int
        Number of Optuna trials (default 100).
    model_type : str
        Base model type (default ``"lightgbm"``).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    optuna.Study
        The completed Optuna study with ``.best_params``, ``.best_value``, etc.
    """
    import optuna
    from src.data.splitter import get_fold_data
    from src.evaluation.evaluator import compute_regression_metrics

    optuna.logging.set_verbosity(
        optuna.logging.INFO if verbose else optuna.logging.WARNING
    )

    # Feature groups that can be toggled during optimisation
    derived_features = {"pct_change_1w", "demand_slope_8w"}
    holiday_features = {"is_ramadan", "is_cny"}

    model_type_normalized = model_type.lower().replace("-", "_")

    def _build_lightgbm_params(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_estimators": 1000,
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", -1, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "random_state": random_state,
            "verbose": -1,
        }

    def _build_random_forest_params(trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "n_jobs": -1,
            "random_state": random_state,
        }

    def _make_model(params: dict[str, Any]) -> Any:
        if model_type_normalized in {"lightgbm", "lgbm"}:
            import lightgbm as lgb
            return lgb.LGBMRegressor(**params)
        elif model_type_normalized in {"random_forest", "randomforest", "rf"}:
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(**params)
        else:
            raise ValueError(
                f"Tuner does not support model_type='{model_type}'. "
                f"Supported: lightgbm, random_forest"
            )

    def _fit_model(model: Any, fold_data: dict[str, Any]) -> Any:
        """Fit with early stopping for LightGBM; plain fit for others."""
        if model_type_normalized in {"lightgbm", "lgbm"}:
            import lightgbm as lgb
            model.fit(
                fold_data["X_train"],
                fold_data["y_train"],
                eval_set=[(fold_data["X_test"], fold_data["y_test"])],
                callbacks=[
                    lgb.early_stopping(50, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
        else:
            model.fit(fold_data["X_train"], fold_data["y_train"])
        return model

    def objective(trial: optuna.Trial) -> float:
        # Build model-specific hyperparameters
        if model_type_normalized in {"lightgbm", "lgbm"}:
            params = _build_lightgbm_params(trial)
        elif model_type_normalized in {"random_forest", "randomforest", "rf"}:
            params = _build_random_forest_params(trial)
        else:
            raise ValueError(f"Tuner does not support model_type='{model_type}'")

        # Feature set co-optimisation
        use_derived = trial.suggest_categorical("use_derived", [True, False])
        use_holidays = trial.suggest_categorical("use_holidays", [True, False])

        active_features = [
            f
            for f in features
            if (use_derived or f not in derived_features)
            and (use_holidays or f not in holiday_features)
        ]

        fold_wmapes: list[float] = []
        for fold in folds:
            fold_data = get_fold_data(ts, fold, active_features, target)

            model = _make_model(params)
            _fit_model(model, fold_data)

            y_pred = np.clip(model.predict(fold_data["X_test"]), 0, None)
            metrics = compute_regression_metrics(
                fold_data["y_test"].values, y_pred
            )
            fold_wmapes.append(metrics["WMAPE"])

            # Optuna pruning — stop underperforming trials early
            trial.report(np.mean(fold_wmapes), step=fold["fold_idx"])
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_wmapes))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(multivariate=True, seed=random_state),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)

    return study


def best_params_to_config(study: Any) -> dict[str, Any]:
    """Convert Optuna best trial to a model config dict.

    Returns a dict ready to merge into ``config["model"]["params"]``.
    """
    bp = study.best_params.copy()

    # Extract feature toggles
    feature_toggles = {
        "use_derived": bp.pop("use_derived", True),
        "use_holidays": bp.pop("use_holidays", True),
    }

    # Remaining params are model hyperparameters
    # LightGBM-specific: ensure n_estimators=1000 (uses early stopping) and verbose=-1
    # Random Forest: params are already complete from the search space — no overrides needed
    is_lgbm = any(
        k in bp for k in ("num_leaves", "learning_rate", "colsample_bytree")
    )
    if is_lgbm:
        model_params = {"n_estimators": 1000, **bp, "verbose": -1}
    else:
        model_params = {**bp}

    return {
        "model_params": model_params,
        "feature_toggles": feature_toggles,
        "best_wmape": study.best_value,
        "n_trials": len(study.trials),
    }
