"""Model factory — create regression models by type string.

Supported model types:
  - ``gradient_boosting`` / ``gbr`` — scikit-learn GradientBoostingRegressor
  - ``lightgbm`` / ``lgbm`` — LightGBM LGBMRegressor (primary)
  - ``xgboost`` / ``xgb`` — XGBoost XGBRegressor (benchmark)
  - ``decision_tree`` / ``dt`` — scikit-learn DecisionTreeRegressor (testing)
  - ``random_forest`` / ``rf`` — scikit-learn RandomForestRegressor (testing)
"""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


def create_model(model_type: str, model_params: dict[str, Any]) -> Any:
    """Instantiate a regression model from a type string and parameter dict."""
    model_type_normalized = model_type.strip().lower()

    if model_type_normalized in {"gradient_boosting", "gradientboosting", "gbr"}:
        return GradientBoostingRegressor(**model_params)

    if model_type_normalized in {"lightgbm", "lgbm"}:
        import lightgbm as lgb

        params = model_params.copy()
        params.setdefault("verbose", -1)
        return lgb.LGBMRegressor(**params)

    if model_type_normalized in {"xgboost", "xgb"}:
        import xgboost as xgb

        params = model_params.copy()
        params.setdefault("verbosity", 0)
        return xgb.XGBRegressor(**params)

    if model_type_normalized in {"decision_tree", "decisiontree", "dt"}:
        params = model_params.copy()
        params.setdefault("random_state", 42)
        return DecisionTreeRegressor(**params)

    if model_type_normalized in {"random_forest", "randomforest", "rf"}:
        params = model_params.copy()
        params.setdefault("n_estimators", 300)
        params.setdefault("n_jobs", -1)
        params.setdefault("random_state", 42)
        return RandomForestRegressor(**params)

    raise ValueError(
        f"Unsupported model type: '{model_type}'. "
        f"Choose from: gradient_boosting, lightgbm, xgboost, decision_tree, random_forest"
    )
