from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

# Add project root to Python path for imports
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from src.tracking.experiment_logger import DevLogEntry, ExperimentLogger
from src.tracking.mlflow_tracker import MLflowTracker
from src.tracking.pipeline_logger import PipelineLogger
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

    # ── Initialise all loggers with shared run_id ─────────────────
    plog = PipelineLogger()
    plog.info("pipeline", "init", f"Pipeline started — {plog.run_id}")
    plog.info("pipeline", "init", f"Config: {config_path}")
    plog.info("pipeline", "init", f"Log file: {plog.log_file_path}")

    try:
        return _run_pipeline_body(config, config_path, plog, random_state)
    except Exception:
        plog.error("pipeline", "CRASH", f"Unhandled exception — see traceback below")
        import traceback
        plog.error("pipeline", "CRASH", traceback.format_exc())
        raise


def _run_pipeline_body(
    config: dict[str, Any],
    config_path: str | Path,
    plog: PipelineLogger,
    random_state: int,
) -> dict[str, Any]:

    tracker = MLflowTracker(
        tracking_uri=config["mlflow"]["tracking_uri"],
        experiment_name=config["mlflow"]["experiment_name"],
    )

    # ── Step 1: Data loading (timed + fingerprinted) ──────────────
    plog.log_stage_start("data_loading")
    tracker.timer.start("data_loading")
    datasets = load_datasets(config["data"])
    elapsed = tracker.timer.stop()

    for name, df in datasets.items():
        plog.log_dataframe_summary("data_loading", "load_datasets", df, name)
    plog.log_stage_end("data_loading", elapsed)

    # ── Step 2: Weekly time-series construction ───────────────────
    plog.log_stage_start("weekly_timeseries")
    tracker.timer.start("weekly_timeseries")
    weekly_sku_ts, weekly_sku_outlet_ts = build_weekly_timeseries(
        sales=datasets["sales"],
        skuerp=datasets["skuerp"],
        outlet_master=datasets["outlet_master"],
    )
    elapsed = tracker.timer.stop()

    plog.log_dataframe_summary("weekly_timeseries", "build_weekly_ts", weekly_sku_ts, "weekly_sku_ts")
    plog.log_dataframe_summary("weekly_timeseries", "build_weekly_ts", weekly_sku_outlet_ts, "weekly_sku_outlet_ts")
    plog.log_stage_end("weekly_timeseries", elapsed)

    # ── Step 3: Filter forecastable SKUs ──────────────────────────
    plog.log_stage_start("filter_skus")
    tracker.timer.start("filter_skus")
    ts, forecastable_skus = filter_forecastable_skus(
        weekly_sku_ts=weekly_sku_ts,
        min_weeks=int(config["preprocessing"]["min_weeks"]),
    )
    elapsed = tracker.timer.stop()

    plog.info(
        "filter_skus", "filter_forecastable",
        f"SKUs: {weekly_sku_ts['Skuerp'].nunique()} → {len(forecastable_skus)} "
        f"(min_weeks={config['preprocessing']['min_weeks']})"
    )
    plog.log_dataframe_summary("filter_skus", "filtered_ts", ts, "filtered_ts")
    plog.log_stage_end("filter_skus", elapsed)

    # ── Step 4: Feature engineering ───────────────────────────────
    plog.log_stage_start("feature_engineering")
    tracker.timer.start("feature_engineering")

    rows_before = len(ts)
    ts_features = engineer_features(
        ts=ts,
        lag_features=config["feature_engineering"]["lag_features"],
        rolling_windows=config["feature_engineering"]["rolling_windows"],
        include_time_features=bool(config["feature_engineering"].get("include_time_features", True)),
    )
    features = build_feature_list(config["feature_engineering"])
    target = config["training"]["target"]
    elapsed = tracker.timer.stop()

    rows_dropped = rows_before - len(ts_features)
    plog.info(
        "feature_engineering", "engineer_features",
        f"{len(features)} features, dropped {rows_dropped:,} NaN rows → {len(ts_features):,} rows remain"
    )
    plog.info("feature_engineering", "feature_list", f"Features: {features}")
    if rows_dropped > rows_before * 0.3:
        plog.warning(
            "feature_engineering", "nan_drop_check",
            f"High NaN drop rate: {rows_dropped}/{rows_before} ({rows_dropped/rows_before:.0%})"
        )
    plog.log_stage_end("feature_engineering", elapsed)

    # ── Step 5: Train / Test split ────────────────────────────────
    plog.log_stage_start("train_test_split")
    tracker.timer.start("train_test_split")
    split = split_train_test(
        ts=ts_features,
        features=features,
        target=target,
        test_weeks=int(config["training"]["test_weeks"]),
    )
    elapsed = tracker.timer.stop()

    plog.log_split_summary("train_test_split", "split_train_test", split)
    plog.log_stage_end("train_test_split", elapsed)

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
        plog.log_stage_start("baseline_training")
        tracker.timer.start("baseline_training")
        baseline = run_naive_baseline(
            test_df=split["test"],
            y_test=split["y_test"],
            tracker=tracker,
            run_name=config["training"].get("baseline_run_name", "baseline_naive"),
            extra_params={**common_params, "method": "lag_1"},
        )
        results.append(baseline)
        elapsed = tracker.timer.stop()

        plog.log_metrics_summary(
            "baseline_training", "evaluate", baseline["metrics"], baseline["name"]
        )
        plog.log_stage_end("baseline_training", elapsed)

    # ── Step 7: ML model training ─────────────────────────────────
    plog.log_stage_start("model_training")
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
    elapsed = tracker.timer.stop()

    plog.log_metrics_summary(
        "model_training", "evaluate", main_result["metrics"], main_result["name"]
    )
    plog.log_stage_end("model_training", elapsed)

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
    plog.info("summary", "model_comparison", f"\n{comparison.to_string(index=False)}")

    # ── Step 8: Summary run with full traceability ────────────────
    plog.log_stage_start("summary")
    exp_logger = ExperimentLogger()

    with tracker.run(run_name=config["training"].get("summary_run_name", "experiment_summary")):
        tracker.set_tag("run_type", "summary")
        tracker.log_params(common_params)

        # Tag MLflow with shared pipeline_run_id for cross-referencing
        plog.tag_mlflow_run(tracker)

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

        # Store operational log path as artifact reference
        tracker.set_tag("pipeline.log_file", str(plog.log_file_path))

        # ── Auto-log changelog entry (with shared run_id) ─────────
        best = comparison.iloc[0]
        run_description = config["mlflow"].get("run_description", "Pipeline run")
        exp_logger.log(
            title=config["training"].get("summary_run_name", "experiment_summary"),
            phase="model_training",
            change=run_description.strip(),
            rationale=f"Model={config['model']['type']}, "
                      f"n_estimators={config['model']['params'].get('n_estimators', 'N/A')}, "
                      f"lr={config['model']['params'].get('learning_rate', 'N/A')}, "
                      f"depth={config['model']['params'].get('max_depth', 'N/A')}",
            result=f"Best model: {best['Model']} — MAE={best['MAE']:.2f}, MAPE={best['MAPE']:.2f}%",
            verdict="KEEP",
            metrics={"MAE": best["MAE"], "RMSE": best["RMSE"], "MAPE": best["MAPE"]},
            mlflow_run=config["training"].get("summary_run_name", "experiment_summary"),
            tracker=tracker,
            pipeline_run_id=plog.run_id,
        )

        # ── Auto-append devlog entry (with shared run_id) ─────────
        dev_logger = DevLogEntry()
        dev_logger.auto_append_pipeline_summary(
            metrics={"MAE": best["MAE"], "RMSE": best["RMSE"], "MAPE": best["MAPE"]},
            stage="model_training",
            note=f"best={best['Model']}, forecastable_skus={len(forecastable_skus)}",
            pipeline_run_id=plog.run_id,
        )

    plog.info("summary", "traceability", f"Experiment changelog updated (pipeline_run_id={plog.run_id})")
    plog.info("summary", "traceability", f"DevLog auto-entry appended (pipeline_run_id={plog.run_id})")
    plog.log_stage_end("summary", 0)
    plog.info("pipeline", "complete", f"Pipeline finished — {plog.run_id}")

    return {
        "comparison": comparison,
        "weekly_sku_ts": weekly_sku_ts,
        "weekly_sku_outlet_ts": weekly_sku_outlet_ts,
        "train_shape": split["X_train"].shape,
        "test_shape": split["X_test"].shape,
        "cutoff_date": split["cutoff_date"],
        "forecastable_skus": len(forecastable_skus),
        "pipeline_run_id": plog.run_id,
    }


if __name__ == "__main__":
    # Load config from configs/ directory
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    result = run_training_pipeline(config_path)
    print(f"\n✓ Pipeline completed successfully")
    print(f"  Pipeline Run ID: {result['pipeline_run_id']}")
    print(f"  Train shape: {result['train_shape']}")
    print(f"  Test shape: {result['test_shape']}")
    print(f"  Forecastable SKUs: {result['forecastable_skus']}")
