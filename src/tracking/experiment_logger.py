"""Structured experiment logging — bridges MLflow tags and the markdown changelog.

Usage in notebooks or pipeline code::

    from src.tracking.experiment_logger import ExperimentLogger

    logger = ExperimentLogger()                         # uses default path
    logger.log(
        title="Added 7-day rolling mean",
        phase="feature_engineering",
        change="Added rolling_mean_7 as a new feature alongside existing lag features.",
        rationale="Weekly seasonality should be captured by a 7-day window.",
        result="MAPE improved from 18.2% to 15.7%.",
        verdict="KEEP",
        metrics={"MAE": 12.3, "RMSE": 18.1, "MAPE": 15.7},
        mlflow_run="gradient_boosting_v2",
        tracker=tracker,                                # optional MLflowTracker instance
    )
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_PHASES = {
    "data_cleaning",
    "feature_engineering",
    "feature_selection",
    "model_training",
    "hyperparameter_tuning",
    "evaluation",
    "bugfix",
    "infrastructure",
}

VALID_VERDICTS = {"KEEP", "REVERT", "NEUTRAL", "INVESTIGATE"}

DEFAULT_CHANGELOG = Path(__file__).resolve().parents[2] / "EXPERIMENT_CHANGELOG.md"


class ExperimentLogger:
    """Append structured entries to ``EXPERIMENT_CHANGELOG.md`` and optionally
    mirror them into MLflow tags on the active run."""

    def __init__(self, changelog_path: str | Path = DEFAULT_CHANGELOG) -> None:
        self.changelog_path = Path(changelog_path)
        self._next_id: int | None = None

    # ── Public API ──────────────────────────────────────────────

    def log(
        self,
        title: str,
        phase: str,
        change: str,
        rationale: str,
        result: str = "",
        verdict: str = "NEUTRAL",
        metrics: dict[str, float] | None = None,
        mlflow_run: str = "",
        tracker: Any | None = None,
        pipeline_run_id: str = "",
    ) -> int:
        """Append one changelog entry.  Returns the entry ID (EXP-N)."""

        phase = phase.lower().strip()
        verdict = verdict.upper().strip()
        if phase not in VALID_PHASES:
            raise ValueError(f"Invalid phase '{phase}'. Choose from: {sorted(VALID_PHASES)}")
        if verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict '{verdict}'. Choose from: {sorted(VALID_VERDICTS)}")

        entry_id = self._get_next_id()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        # ── Build markdown block ────────────────────────────────
        lines = [
            f"\n### EXP-{entry_id}: {title}",
            f"- **Date:** {today}",
            f"- **Phase:** {phase}",
            f"- **Change:** {change}",
            f"- **Rationale:** {rationale}",
        ]
        if result:
            lines.append(f"- **Result:** {result}")
        lines.append(f"- **Verdict:** {verdict}")
        if mlflow_run:
            lines.append(f"- **MLflow Run:** {mlflow_run}")
        if pipeline_run_id:
            lines.append(f"- **Pipeline Run ID:** {pipeline_run_id}")
        if metrics:
            formatted = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            lines.append(f"- **Metrics:** {formatted}")
        lines.append("")

        entry_text = "\n".join(lines)

        # ── Append to changelog file ────────────────────────────
        with open(self.changelog_path, "a", encoding="utf-8") as f:
            f.write(entry_text)

        # ── Update quick-reference table ────────────────────────
        if metrics:
            self._append_summary_row(entry_id, today, title, metrics, verdict)

        # ── Mirror to MLflow tags (if tracker provided) ─────────
        if tracker is not None:
            tracker.set_tag("changelog.entry_id", f"EXP-{entry_id}")
            tracker.set_tag("changelog.phase", phase)
            tracker.set_tag("changelog.change", change[:250])
            tracker.set_tag("changelog.rationale", rationale[:250])
            tracker.set_tag("changelog.verdict", verdict)
            if result:
                tracker.set_tag("changelog.result", result[:250])
            if pipeline_run_id:
                tracker.set_tag("pipeline.run_id", pipeline_run_id)

        self._next_id = entry_id + 1
        return entry_id

    # ── Convenience shortcuts ───────────────────────────────────

    def log_data_change(self, title: str, change: str, rationale: str, **kw: Any) -> int:
        return self.log(title=title, phase="data_cleaning", change=change, rationale=rationale, **kw)

    def log_feature_change(self, title: str, change: str, rationale: str, **kw: Any) -> int:
        return self.log(title=title, phase="feature_engineering", change=change, rationale=rationale, **kw)

    def log_model_change(self, title: str, change: str, rationale: str, **kw: Any) -> int:
        return self.log(title=title, phase="model_training", change=change, rationale=rationale, **kw)

    def log_tuning_change(self, title: str, change: str, rationale: str, **kw: Any) -> int:
        return self.log(title=title, phase="hyperparameter_tuning", change=change, rationale=rationale, **kw)

    def log_bugfix(self, title: str, change: str, rationale: str, **kw: Any) -> int:
        return self.log(title=title, phase="bugfix", change=change, rationale=rationale, **kw)

    # ── Internals ───────────────────────────────────────────────

    def _get_next_id(self) -> int:
        if self._next_id is not None:
            return self._next_id

        if not self.changelog_path.exists():
            return 1

        text = self.changelog_path.read_text(encoding="utf-8")
        ids = [int(m) for m in re.findall(r"### EXP-(\d+):", text)]
        return max(ids) + 1 if ids else 1

    def _append_summary_row(
        self,
        entry_id: int,
        date: str,
        title: str,
        metrics: dict[str, float],
        verdict: str,
    ) -> None:
        """Insert a row into the quick-reference table near the top of the file."""
        text = self.changelog_path.read_text(encoding="utf-8")

        marker = "| _auto-populated by ExperimentLogger_ | | | | | | |"
        mae = metrics.get("MAE", "")
        rmse = metrics.get("RMSE", "")
        mape = metrics.get("MAPE", "")

        mae_s = f"{mae:.2f}" if isinstance(mae, (int, float)) else str(mae)
        rmse_s = f"{rmse:.2f}" if isinstance(rmse, (int, float)) else str(rmse)
        mape_s = f"{mape:.2f}" if isinstance(mape, (int, float)) else str(mape)

        new_row = f"| {entry_id} | {date} | {title} | {mae_s} | {rmse_s} | {mape_s} | {verdict} |"

        if marker in text:
            text = text.replace(marker, f"{new_row}\n{marker}")
        else:
            # Fallback: append after the table header
            table_end = text.find("## Changelog Entries")
            if table_end != -1:
                text = text[:table_end] + new_row + "\n\n" + text[table_end:]

        self.changelog_path.write_text(text, encoding="utf-8")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DevLog: 20% auto-assist for development journal
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DEFAULT_DEVLOG = Path(__file__).resolve().parents[2] / "DEVLOG.md"


class DevLogEntry:
    """Auto-structure devlog entries — human adds the narrative.
    
    Provides skeleton templates and auto-appends pipeline run summaries.
    Human fills in the gaps.
    
    Usage::
    
        from src.tracking.experiment_logger import DevLogEntry
        dev_log = DevLogEntry()
        
        # Get a skeleton to paste into DEVLOG.md
        skeleton = dev_log.suggest_entry(
            task_type="bug",
            auto_context={"error": "Negative sales", "file": "SALES_ANALYSIS.csv"}
        )
        print(skeleton)  # Copy → paste into DEVLOG.md
        
        # Auto-append pipeline summary (minimal, human expands)
        dev_log.auto_append_pipeline_summary(
            metrics={"MAE": 12.3, "MAPE": 15.7},
            stage="model_training"
        )
    """

    def __init__(self, devlog_path: str | Path = DEFAULT_DEVLOG) -> None:
        self.devlog_path = Path(devlog_path)

    def suggest_entry(
        self,
        task_type: str,  # "task" | "bug" | "observation" | "decision"
        auto_context: dict[str, Any] | None = None,
    ) -> str:
        """Return a pre-formatted skeleton for human to fill in.
        
        Args:
            task_type: Category of entry
            auto_context: Optional dict with hints (e.g., {"error": "...", "file": "..."})
        
        Returns:
            Markdown skeleton ready to copy-paste into DEVLOG.md
        """
        if auto_context is None:
            auto_context = {}

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        day_abbr = datetime.now(timezone.utc).strftime("%a")

        if task_type == "bug":
            return f"""
- [ ] **{day_abbr} | BUG:** {auto_context.get('error', '[describe error]')} in {auto_context.get('file', '[filename]')}
      - **Found:** [when / how discovered]
      - **Cause:** [investigation result]
      - **Fix:** [solution or status]
"""
        elif task_type == "task":
            return f"""
- [ ] **{day_abbr}:** {auto_context.get('task', '[task description]')}
      - **Status:** In progress
      - **Next:** [what's next]
"""
        elif task_type == "observation":
            return f"""
- [ ] **{day_abbr} | OBS:** {auto_context.get('stage', '[stage/area]')}
      - **Finding:** [describe observation]
      - **Impact:** {auto_context.get('impact', 'TBD')}
      - **Action:** [keep / investigate / revert]
"""
        elif task_type == "decision":
            return f"""
- **{day_abbr} | DECISION:** {auto_context.get('title', '[decision title]')}
  - **Rationale:** [why this decision]
  - **Impact:** [expected effect]
"""
        else:
            return f"- [ ] **{day_abbr}:** [fill in your entry]\n"

    def auto_append_pipeline_summary(
        self,
        metrics: dict[str, float],
        stage: str,
        note: str = "",
        pipeline_run_id: str = "",
    ) -> None:
        """Append minimal pipeline run entry to devlog (human expands).
        
        Args:
            metrics: Dict with at least one of {MAE, RMSE, MAPE}
            stage: Pipeline stage name (e.g., "model_training", "feature_engineering")
            note: Optional extra context (e.g., "best model", "baseline rejected")
        """
        today = datetime.now(timezone.utc).strftime("%a %b %d")
        stage_label = stage.upper().replace("_", " ")

        entry = f"  - [ ] **{today} | {stage_label}:**"

        # Format metrics
        metric_parts = []
        if "MAPE" in metrics:
            metric_parts.append(f"MAPE={metrics['MAPE']:.2f}%")
        if "MAE" in metrics:
            metric_parts.append(f"MAE={metrics['MAE']:.2f}")
        if "RMSE" in metrics:
            metric_parts.append(f"RMSE={metrics['RMSE']:.2f}")

        if metric_parts:
            entry += f" {', '.join(metric_parts)}"
        if note:
            entry += f" — {note}"
        if pipeline_run_id:
            entry += f" `[{pipeline_run_id}]`"

        entry += " _(review & expand)_\n"

        # Append to devlog (find current day section or append to end)
        with open(self.devlog_path, "a", encoding="utf-8") as f:
            f.write(entry)
