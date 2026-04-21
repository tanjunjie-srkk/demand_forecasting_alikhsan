"""Operational pipeline logger — structured step-level logging with shared run_id.

Ties together all four tracking systems via a single ``pipeline_run_id``::

    ┌────────────────────────────────────────────────────────────┐
    │                    pipeline_run_id                         │
    │  (e.g. "RUN-20260324-143201")                             │
    │                                                           │
    │  ┌──────────────┐  ┌────────────────┐  ┌──────────────┐  │
    │  │ Operational   │  │ MLflow         │  │ Experiment   │  │
    │  │ Log (.log)    │  │ Tags + Params  │  │ Changelog    │  │
    │  │               │  │                │  │ (.md)        │  │
    │  │ Date|Time|    │  │ pipeline.run_id│  │ EXP-N:       │  │
    │  │ Stage|Step|   │  │ = RUN-xxx      │  │ Run: RUN-xxx │  │
    │  │ Output        │  │                │  │              │  │
    │  └──────────────┘  └────────────────┘  └──────────────┘  │
    │                                                           │
    │  ┌──────────────┐                                         │
    │  │ DevLog       │                                         │
    │  │ (.md)        │                                         │
    │  │ RUN-xxx ...  │                                         │
    │  └──────────────┘                                         │
    └────────────────────────────────────────────────────────────┘

Usage::

    from src.tracking.pipeline_logger import PipelineLogger

    plog = PipelineLogger()
    plog.info("data_loading", "load_datasets", "Loaded 4 datasets (125,432 rows)")
    plog.info("feature_eng", "engineer_features", "Added 11 features, dropped 1,204 NaN rows")
    plog.warning("splitting", "split_train_test", "Test set has only 3,862 rows")

    # Get the shared run_id to pass to other loggers
    run_id = plog.run_id
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"


def generate_run_id() -> str:
    """Generate a deterministic run ID based on UTC timestamp."""
    return datetime.now(timezone.utc).strftime("RUN-%Y%m%d-%H%M%S")


class PipelineLogger:
    """Structured operational logger for ML pipeline steps.

    Output format per line::

        2026-03-24 14:32:01 | RUN-20260324-143201 | INFO  | data_loading | load_datasets | Loaded 4 datasets

    Logs to both console (for notebook/terminal visibility) and a log file
    under ``logs/pipeline_YYYYMMDD.log`` (for history).
    """

    def __init__(
        self,
        run_id: str | None = None,
        log_dir: str | Path = DEFAULT_LOG_DIR,
        level: int = logging.INFO,
    ) -> None:
        self.run_id = run_id or generate_run_id()
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Daily log file — keeps things manageable
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        log_file = self.log_dir / f"pipeline_{today}.log"

        # Create a dedicated logger (not root) to avoid conflicts
        self._logger = logging.getLogger(f"pipeline.{self.run_id}")
        self._logger.setLevel(level)
        self._logger.propagate = False

        # Prevent duplicate handlers on repeated instantiation
        if not self._logger.handlers:
            fmt = logging.Formatter(
                fmt="%(asctime)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )

            # File handler — append mode, full history
            fh = logging.FileHandler(str(log_file), encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(fmt)
            self._logger.addHandler(fh)

            # Console handler — visible in terminal / notebook
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(level)
            ch.setFormatter(fmt)
            self._logger.addHandler(ch)

    # ── Logging methods ─────────────────────────────────────────

    def _log(self, level: int, stage: str, step: str, output: str) -> None:
        """Core log method. All public methods delegate here."""
        msg = f"{self.run_id} | {logging.getLevelName(level):5s} | {stage:<20s} | {step:<25s} | {output}"
        self._logger.log(level, msg)

    def info(self, stage: str, step: str, output: str) -> None:
        """Log an INFO-level pipeline event."""
        self._log(logging.INFO, stage, step, output)

    def warning(self, stage: str, step: str, output: str) -> None:
        """Log a WARNING-level pipeline event (data quality issues, etc.)."""
        self._log(logging.WARNING, stage, step, output)

    def error(self, stage: str, step: str, output: str) -> None:
        """Log an ERROR-level pipeline event."""
        self._log(logging.ERROR, stage, step, output)

    # ── Convenience: DataFrame summary ──────────────────────────

    def log_dataframe_summary(self, stage: str, step: str, df: Any, name: str = "") -> None:
        """Log shape, null count, and memory of a DataFrame."""
        label = name or "DataFrame"
        rows, cols = df.shape
        nulls = int(df.isna().sum().sum())
        mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        self.info(stage, step, f"{label}: {rows:,} rows x {cols} cols, {nulls:,} nulls, {mem_mb:.1f}MB")

    def log_split_summary(self, stage: str, step: str, split: dict[str, Any]) -> None:
        """Log train/test split details."""
        train_rows = len(split["X_train"])
        test_rows = len(split["X_test"])
        cutoff = split["cutoff_date"]
        n_features = split["X_train"].shape[1]
        self.info(
            stage, step,
            f"cutoff={cutoff.date()}, train={train_rows:,}, test={test_rows:,}, features={n_features}"
        )

    def log_metrics_summary(self, stage: str, step: str, metrics: dict[str, float], model_name: str = "") -> None:
        """Log evaluation metrics."""
        parts = [f"{k}={v:.4f}" for k, v in metrics.items()]
        label = f"{model_name}: " if model_name else ""
        self.info(stage, step, f"{label}{', '.join(parts)}")

    def log_stage_start(self, stage: str) -> None:
        """Mark the beginning of a pipeline stage."""
        self.info(stage, "START", f"── {stage.replace('_', ' ').title()} ──")

    def log_stage_end(self, stage: str, elapsed: float) -> None:
        """Mark the end of a pipeline stage with duration."""
        self.info(stage, "DONE", f"Completed in {elapsed:.2f}s")

    # ── Link to MLflow ──────────────────────────────────────────

    def tag_mlflow_run(self, tracker: Any) -> None:
        """Set the shared run_id as an MLflow tag for cross-referencing."""
        tracker.set_tag("pipeline.run_id", self.run_id)

    # ── Link to log file path ───────────────────────────────────

    @property
    def log_file_path(self) -> Path:
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        return self.log_dir / f"pipeline_{today}.log"
