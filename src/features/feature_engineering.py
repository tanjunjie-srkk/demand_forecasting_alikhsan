from __future__ import annotations

from typing import Any

import pandas as pd


def filter_forecastable_skus(
    weekly_sku_ts: pd.DataFrame,
    min_weeks: int,
) -> tuple[pd.DataFrame, list[str]]:
    week_counts = weekly_sku_ts.groupby("Skuerp")["Week Start"].nunique()
    forecastable_skus = week_counts[week_counts >= min_weeks].index.tolist()

    filtered = weekly_sku_ts[weekly_sku_ts["Skuerp"].isin(forecastable_skus)].copy()
    filtered = filtered.sort_values(["Skuerp", "Week Start"]).reset_index(drop=True)

    return filtered, forecastable_skus


def engineer_features(
    ts: pd.DataFrame,
    lag_features: list[int],
    rolling_windows: list[int],
    include_time_features: bool = True,
) -> pd.DataFrame:
    features_df = ts.copy()
    features_df["Week Start"] = pd.to_datetime(features_df["Week Start"])

    if include_time_features:
        features_df["week_of_year"] = features_df["Week Start"].dt.isocalendar().week.astype(int)
        features_df["month"] = features_df["Week Start"].dt.month
        features_df["year"] = features_df["Week Start"].dt.year

    for lag in lag_features:
        features_df[f"lag_{lag}"] = features_df.groupby("Skuerp")["Sales Qty"].shift(lag)

    for window in rolling_windows:
        features_df[f"rolling_mean_{window}w"] = features_df.groupby("Skuerp")["Sales Qty"].transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=1).mean()
        )
        features_df[f"rolling_std_{window}w"] = features_df.groupby("Skuerp")["Sales Qty"].transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=1).std()
        )

    lag_cols = [f"lag_{lag}" for lag in lag_features]
    features_df = features_df.dropna(subset=lag_cols).reset_index(drop=True)

    return features_df


def build_feature_list(feature_config: dict[str, Any]) -> list[str]:
    features: list[str] = []

    if feature_config.get("include_time_features", True):
        features.extend(["week_of_year", "month", "year"])

    lag_features = feature_config["lag_features"]
    rolling_windows = feature_config["rolling_windows"]

    features.extend([f"lag_{lag}" for lag in lag_features])
    for window in rolling_windows:
        features.append(f"rolling_mean_{window}w")
        features.append(f"rolling_std_{window}w")

    if feature_config.get("include_stock_lock", False):
        features.extend(["stock_lock_total", "stock_lock_division", "stock_lock_division_share"])

    return features


def split_train_test(
    ts: pd.DataFrame,
    features: list[str],
    target: str,
    test_weeks: int,
) -> dict[str, Any]:
    cutoff_date = ts["Week Start"].max() - pd.Timedelta(weeks=test_weeks)
    train = ts[ts["Week Start"] <= cutoff_date].copy()
    test = ts[ts["Week Start"] > cutoff_date].copy()

    return {
        "cutoff_date": cutoff_date,
        "train": train,
        "test": test,
        "X_train": train[features],
        "y_train": train[target],
        "X_test": test[features],
        "y_test": test[target],
    }
