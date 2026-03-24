from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.data_loader import build_weekly_timeseries, load_datasets
from src.features.feature_engineering import (
    build_feature_list,
    engineer_features,
    filter_forecastable_skus,
    split_train_test,
)
from src.tracking.mlflow_tracker import MLflowTracker
from src.training.trainer import run_naive_baseline, train_and_evaluate_model


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def run_training_pipeline(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)

    random_state = int(config["training"]["random_state"])
    set_reproducible_seed(random_state)

    tracker = MLflowTracker(
        tracking_uri=config["mlflow"]["tracking_uri"],
        experiment_name=config["mlflow"]["experiment_name"],
    )

    # ── Step 1: Data loading (timed + fingerprinted) ──────────────
    tracker.timer.start("data_loading")
    datasets = load_datasets(config["data"])
    tracker.timer.stop()

    # ── Step 2: Weekly time-series construction ───────────────────
    tracker.timer.start("weekly_timeseries")
    weekly_sku_ts, weekly_sku_outlet_ts = build_weekly_timeseries(
        sales=datasets["sales"],
        skuerp=datasets["skuerp"],
        outlet_master=datasets["outlet_master"],
    )
    tracker.timer.stop()

    # ── Step 3: Filter forecastable SKUs ──────────────────────────
    tracker.timer.start("filter_skus")
    ts, forecastable_skus = filter_forecastable_skus(
        weekly_sku_ts=weekly_sku_ts,
        min_weeks=int(config["preprocessing"]["min_weeks"]),
    )
    tracker.timer.stop()

    # ── Step 4: Feature engineering ───────────────────────────────
    tracker.timer.start("feature_engineering")
    ts_features = engineer_features(
        ts=ts,
        lag_features=config["feature_engineering"]["lag_features"],
        rolling_windows=config["feature_engineering"]["rolling_windows"],
        include_time_features=bool(config["feature_engineering"].get("include_time_features", True)),
    )
    features = build_feature_list(config["feature_engineering"])
    target = config["training"]["target"]
    tracker.timer.stop()

    # ── Step 5: Train / Test split ────────────────────────────────
    tracker.timer.start("train_test_split")
    split = split_train_test(
        ts=ts_features,
        features=features,
        target=target,
        test_weeks=int(config["training"]["test_weeks"]),
    )
    tracker.timer.stop()

    common_params = {
        "test_weeks": int(config["training"]["test_weeks"]),
        "min_weeks_filter": int(config["preprocessing"]["min_weeks"]),
        "num_forecastable_skus": len(forecastable_skus),
        "train_rows": len(split["X_train"]),
        "test_rows": len(split["X_test"]),
        "random_state": random_state,
    }

    results: list[dict[str, Any]] = []

    # ── Step 6: Baseline model ────────────────────────────────────
    if bool(config["training"].get("run_baseline", True)):
        tracker.timer.start("baseline_training")
        baseline = run_naive_baseline(
            test_df=split["test"],
            y_test=split["y_test"],
            tracker=tracker,
            run_name=config["training"].get("baseline_run_name", "baseline_naive"),
            extra_params={**common_params, "method": "lag_1"},
        )
        results.append(baseline)
        tracker.timer.stop()

    # ── Step 7: ML model training ─────────────────────────────────
    tracker.timer.start("model_training")
    main_result = train_and_evaluate_model(
        model_type=config["model"]["type"],
        model_params=config["model"]["params"],
        X_train=split["X_train"],
        y_train=split["y_train"],
        X_test=split["X_test"],
        y_test=split["y_test"],
        tracker=tracker,
        run_name=config["training"].get("model_run_name", config["model"]["type"]),
        features=features,
        extra_params=common_params,
    )
    results.append(main_result)
    tracker.timer.stop()

    comparison_rows = []
    for item in results:
        comparison_rows.append(
            {
                "Model": item["name"],
                "MAE": item["metrics"]["MAE"],
                "RMSE": item["metrics"]["RMSE"],
                "MAPE": item["metrics"]["MAPE"],
            }
        )

    comparison = pd.DataFrame(comparison_rows).sort_values("MAE")

    # ── Step 8: Summary run with full traceability ────────────────
    with tracker.run(run_name=config["training"].get("summary_run_name", "experiment_summary")):
        tracker.set_tag("run_type", "summary")
        tracker.log_params(common_params)

        # Why was this run created?
        run_description = config["mlflow"].get("run_description", "")
        if run_description:
            tracker.log_run_description(run_description)

        # Full config snapshot — exact reproduction
        tracker.log_config_snapshot(config)

        # Data fingerprints — detect dataset drift
        tracker.log_data_fingerprint(config["data"])

        # Dataset profiles — shape, nulls, dtypes
        tracker.log_dataset_profile(split["train"], "train_set")
        tracker.log_dataset_profile(split["test"], "test_set")
        tracker.log_dataset_profile(weekly_sku_ts, "weekly_sku_ts")

        # Step timing — identify bottlenecks
        tracker.log_step_timing()

        # Model comparison
        tracker.log_dataframe(comparison, "comparison.csv")
        tracker.log_text(
            f"weekly_sku_ts_shape={weekly_sku_ts.shape}\nweekly_sku_outlet_ts_shape={weekly_sku_outlet_ts.shape}",
            "dataset_shapes.txt",
        )

    return {
        "comparison": comparison,
        "weekly_sku_ts": weekly_sku_ts,
        "weekly_sku_outlet_ts": weekly_sku_outlet_ts,
        "train_shape": split["X_train"].shape,
        "test_shape": split["X_test"].shape,
        "cutoff_date": split["cutoff_date"],
        "forecastable_skus": len(forecastable_skus),
    }
