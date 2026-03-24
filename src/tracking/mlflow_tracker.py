from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import mlflow
import mlflow.sklearn
import pandas as pd


class StepTimer:
    """Captures wall-clock duration per pipeline step."""

    def __init__(self) -> None:
        self._steps: list[dict[str, Any]] = []
        self._current: str | None = None
        self._start: float | None = None

    def start(self, step_name: str) -> None:
        self._current = step_name
        self._start = time.perf_counter()

    def stop(self) -> float:
        if self._start is None or self._current is None:
            return 0.0
        elapsed = round(time.perf_counter() - self._start, 3)
        self._steps.append({"step": self._current, "duration_sec": elapsed})
        self._current = None
        self._start = None
        return elapsed

    def summary(self) -> list[dict[str, Any]]:
        return list(self._steps)

    def total_seconds(self) -> float:
        return round(sum(s["duration_sec"] for s in self._steps), 3)


def compute_file_hash(path: str | Path, algorithm: str = "sha256") -> str:
    """Return hex digest of a file for data fingerprinting."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class MLflowTracker:
    def __init__(self, tracking_uri: str, experiment_name: str) -> None:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name
        self.timer = StepTimer()

    @contextmanager
    def run(self, run_name: str, nested: bool = False) -> Iterator[None]:
        with mlflow.start_run(run_name=run_name, nested=nested):
            yield

    # ── Core logging ────────────────────────────────────────────

    def log_params(self, params: dict[str, Any]) -> None:
        sanitized: dict[str, Any] = {}
        for key, value in params.items():
            if isinstance(value, (list, tuple, dict)):
                sanitized[key] = json.dumps(value)
            else:
                sanitized[key] = value
        mlflow.log_params(sanitized)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            if value == value:
                mlflow.log_metric(key, float(value))

    def log_metric_step(self, key: str, value: float, step: int) -> None:
        """Log a metric at a specific training step (for learning curves)."""
        mlflow.log_metric(key, float(value), step=step)

    def log_text(self, text: str, artifact_file: str) -> None:
        mlflow.log_text(text, artifact_file)

    def log_dataframe(self, df: pd.DataFrame, artifact_file: str) -> None:
        mlflow.log_text(df.to_csv(index=False), artifact_file)

    def log_model(self, model: Any, artifact_path: str = "model") -> None:
        try:
            mlflow.sklearn.log_model(model, name=artifact_path)
        except TypeError:
            mlflow.sklearn.log_model(model, artifact_path)

    def log_artifact(self, file_path: str | Path) -> None:
        mlflow.log_artifact(str(file_path))

    def set_tag(self, key: str, value: str) -> None:
        mlflow.set_tag(key, value)

    # ── Deep tracing helpers ────────────────────────────────────

    def log_run_description(self, description: str) -> None:
        """Store a human-readable note explaining *why* this run was created."""
        mlflow.set_tag("mlflow.note.content", description)

    def log_config_snapshot(self, config: dict[str, Any]) -> None:
        """Save the full YAML config as an artifact so the run is reproducible."""
        import yaml
        mlflow.log_text(yaml.dump(config, default_flow_style=False), "config_snapshot.yaml")

    def log_data_fingerprint(self, data_paths: dict[str, str | Path]) -> dict[str, str]:
        """Compute and log SHA-256 hashes of input data files."""
        fingerprints: dict[str, str] = {}
        for name, path in data_paths.items():
            file_hash = compute_file_hash(path)
            fingerprints[name] = file_hash
            mlflow.set_tag(f"data.hash.{name}", file_hash)
        mlflow.log_text(
            json.dumps(fingerprints, indent=2),
            "data_fingerprints.json",
        )
        return fingerprints

    def log_step_timing(self) -> None:
        """Log the accumulated step durations as metrics + an artifact."""
        for entry in self.timer.summary():
            mlflow.log_metric(f"time_{entry['step']}_sec", entry["duration_sec"])
        mlflow.log_metric("time_total_sec", self.timer.total_seconds())
        mlflow.log_text(
            json.dumps(self.timer.summary(), indent=2),
            "step_timing.json",
        )

    def log_dataset_profile(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> None:
        """Log shape, null counts, and basic stats as an artifact."""
        profile = {
            "name": name,
            "rows": len(df),
            "columns": len(df.columns),
            "null_counts": df.isna().sum().to_dict(),
            "dtypes": df.dtypes.astype(str).to_dict(),
        }
        mlflow.log_text(json.dumps(profile, indent=2, default=str), f"profile_{name}.json")
        mlflow.set_tag(f"data.rows.{name}", str(len(df)))
        mlflow.set_tag(f"data.cols.{name}", str(len(df.columns)))
