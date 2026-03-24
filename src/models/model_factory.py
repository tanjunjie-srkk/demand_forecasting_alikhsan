from __future__ import annotations

from typing import Any

from sklearn.ensemble import GradientBoostingRegressor


def create_model(model_type: str, model_params: dict[str, Any]):
    model_type_normalized = model_type.strip().lower()

    if model_type_normalized in {"gradient_boosting", "gradientboosting", "gbr"}:
        return GradientBoostingRegressor(**model_params)

    raise ValueError(f"Unsupported model type: {model_type}")
