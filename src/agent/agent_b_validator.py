"""
Agent B — Forecast Validator
==============================
Al-Ikhsan Sports | Multi-Agent Forecast Analysis Pipeline

Validates LightGBM demand forecasts using:
  Tier 1: Hard rules (deterministic — negatives, nulls, extreme spikes)
  Tier 2: Statistical rules (deterministic — bounds, z-scores, flatness)
  Tier 3: Contextual rules (LLM — business judgment on flagged rows)

Interface:
    validator = AgentBValidator(config, llm_client)
    results_df = validator.run(forecast_df, actuals_df, event_context)
"""

import pandas as pd
import numpy as np
import json
import logging
from typing import Optional

from models import (
    ValidationResult, PipelineConfig, results_to_dataframe,
)
from llm_client import LLMClient

logger = logging.getLogger("pipeline.agent_b")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Configurable Thresholds
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

THRESHOLDS = {
    "max_multiplier": 3.0,
    "spike_std_dev": 2.5,
    "zero_min_mean": 5.0,
    "flatness_cv_min": 0.3,
    "min_weeks_for_stats": 12,
    "extreme_multiplier": 5.0,
}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Historical Stats Computation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_historical_stats(
    actuals_df: pd.DataFrame,
    group_keys: list[str] = None,
) -> pd.DataFrame:
    """
    Aggregate actuals into per-group historical statistics.

    Parameters
    ----------
    actuals_df : pd.DataFrame
        Must contain columns in group_keys plus: week, actual_qty
    group_keys : list[str], optional
        Columns that define the aggregation grain.
        Defaults to ["outlet_id", "category"].

    Returns
    -------
    pd.DataFrame
        One row per unique group with stats.
    """
    if group_keys is None:
        group_keys = ["outlet_id", "category"]

    actuals_df = actuals_df.sort_values(group_keys + ["week"])

    stats = actuals_df.groupby(group_keys).agg(
        hist_mean=("actual_qty", "mean"),
        hist_std=("actual_qty", "std"),
        hist_min=("actual_qty", "min"),
        hist_max=("actual_qty", "max"),
        hist_median=("actual_qty", "median"),
        hist_p25=("actual_qty", lambda x: np.percentile(x, 25)),
        hist_p75=("actual_qty", lambda x: np.percentile(x, 75)),
        hist_weeks=("actual_qty", "count"),
    ).reset_index()

    stats["hist_cv"] = (stats["hist_std"] / stats["hist_mean"]).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)
    stats["hist_iqr"] = stats["hist_p75"] - stats["hist_p25"]

    trailing = (
        actuals_df.groupby(group_keys)
        .tail(4)
        .groupby(group_keys)["actual_qty"]
        .mean()
        .reset_index()
        .rename(columns={"actual_qty": "last_4w_avg"})
    )
    stats = stats.merge(trailing, on=group_keys, how="left")

    float_cols = [c for c in stats.columns if c.startswith("hist_") or c == "last_4w_avg"]
    stats[float_cols] = stats[float_cols].round(2)

    return stats


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Deterministic Check Functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _check_hard_rules(row: pd.Series, group_keys: list[str]) -> Optional[ValidationResult]:
    """Tier 1: Always-wrong checks. Returns result if violated, else None."""
    flags, reasons = [], []

    if row["forecasted_qty"] < 0:
        flags.append("negative_forecast")
        reasons.append(f"Forecast is {row['forecasted_qty']:.1f} — demand cannot be negative.")

    if pd.isna(row["forecasted_qty"]):
        flags.append("null_forecast")
        reasons.append("Model produced no forecast (NaN/null).")

    if (
        not pd.isna(row.get("hist_mean"))
        and row["hist_mean"] > 0
        and row["forecasted_qty"] > THRESHOLDS["extreme_multiplier"] * row["hist_mean"]
    ):
        flags.append("extreme_spike")
        reasons.append(
            f"Forecast ({row['forecasted_qty']:.0f}) is "
            f"{row['forecasted_qty'] / row['hist_mean']:.1f}x the historical mean "
            f"({row['hist_mean']:.0f}). Hard rejection threshold: {THRESHOLDS['extreme_multiplier']}x."
        )

    if flags:
        return ValidationResult(
            group_key={k: row[k] for k in group_keys},
            forecast_week=row["forecast_week"],
            forecasted_qty=float(row["forecasted_qty"]) if not pd.isna(row["forecasted_qty"]) else None,
            status="rejected", confidence="high",
            flags=flags, flag_reasons=reasons, check_tier="hard_rule",
        )
    return None


def _check_statistical_rules(row: pd.Series, group_keys: list[str]) -> Optional[ValidationResult]:
    """Tier 2: Statistical checks against historical bounds. Returns result if flagged."""
    if row.get("hist_weeks", 0) < THRESHOLDS["min_weeks_for_stats"]:
        return ValidationResult(
            group_key={k: row[k] for k in group_keys},
            forecast_week=row["forecast_week"],
            forecasted_qty=float(row["forecasted_qty"]),
            status="flagged", confidence="low",
            flags=["insufficient_history"],
            flag_reasons=[
                f"Only {row.get('hist_weeks', 0)} weeks of history "
                f"(need {THRESHOLDS['min_weeks_for_stats']}). Low confidence."
            ],
            check_tier="statistical",
        )

    flags, reasons = [], []
    mean = row["hist_mean"]
    std = row["hist_std"] if not pd.isna(row["hist_std"]) else 0

    if mean > 0 and row["forecasted_qty"] > THRESHOLDS["max_multiplier"] * mean:
        flags.append("high_bound_breach")
        reasons.append(
            f"Forecast ({row['forecasted_qty']:.0f}) is "
            f"{row['forecasted_qty'] / mean:.1f}x the historical mean ({mean:.0f})."
        )

    upper_bound = mean + THRESHOLDS["spike_std_dev"] * std
    if std > 0 and row["forecasted_qty"] > upper_bound:
        z = (row["forecasted_qty"] - mean) / std
        flags.append("spike_detected")
        reasons.append(f"Forecast is {z:.1f} std dev above mean. Upper bound: {upper_bound:.0f}.")

    if row["forecasted_qty"] == 0 and mean > THRESHOLDS["zero_min_mean"]:
        flags.append("zero_forecast_active_category")
        reasons.append(f"Forecast is 0 but historical mean is {mean:.0f} units/week.")

    if (
        row.get("hist_cv", 0) > THRESHOLDS["flatness_cv_min"]
        and not pd.isna(row.get("last_4w_avg"))
        and abs(row["forecasted_qty"] - row["last_4w_avg"]) < 1.0
    ):
        flags.append("suspiciously_flat")
        reasons.append(
            f"Forecast equals trailing 4-week avg but CV={row['hist_cv']:.2f}. "
            f"Model may not be learning."
        )

    if row["forecasted_qty"] < row["hist_min"] and row["hist_min"] > 0:
        flags.append("below_historical_min")
        reasons.append(f"Forecast ({row['forecasted_qty']:.0f}) below historical min ({row['hist_min']:.0f}).")

    if flags:
        return ValidationResult(
            group_key={k: row[k] for k in group_keys},
            forecast_week=row["forecast_week"],
            forecasted_qty=float(row["forecasted_qty"]),
            status="flagged", confidence="medium",
            flags=flags, flag_reasons=reasons, check_tier="statistical",
        )
    return None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LLM Prompt
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _build_system_prompt(group_keys: list[str]) -> str:
    """Build the LLM system prompt with the correct key schema for the current grain."""
    key_schema = ", ".join(f'"{k}": "str"' for k in group_keys)
    return f"""You are a demand forecast validation agent for Al-Ikhsan Sports, a Malaysian sports retail chain with ~80 outlets.

You receive forecast rows that were FLAGGED by statistical checks. Apply contextual business judgment:
- Consider known events (Ramadan, national sales, school reopen, EPL, monsoon)
- Consider outlet maturity (new outlets may have legitimate ramp-up)
- Consider category seasonality

For each row, decide:
- "approved" — False alarm; plausible business reason for the anomaly.
- "flagged" — Legitimate concern; needs human review.

Return ONLY valid JSON. No markdown, no preamble.
[{{{key_schema}, "revised_status": "approved"|"flagged", "confidence": "high"|"medium"|"low", "llm_reasoning": "1-2 sentence explanation"}}]""".strip()

USER_MSG_TEMPLATE = """Flagged forecast rows for contextual review:

FLAGGED ROWS:
{records_json}

EVENT CONTEXT:
{event_context}

Return your judgment for each row as JSON."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent B Class
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class AgentBValidator:
    """
    Forecast validation agent.

    Usage:
        validator = AgentBValidator(config, llm_client)
        results_df = validator.run(forecast_df, actuals_df, event_context)
    """

    def __init__(self, config: PipelineConfig, llm_client: Optional[LLMClient] = None):
        self.config = config
        self.llm_client = llm_client
        self._hist_stats: Optional[pd.DataFrame] = None

    @property
    def hist_stats(self) -> Optional[pd.DataFrame]:
        """Access cached historical stats (available after run)."""
        return self._hist_stats

    def run(
        self,
        forecast_df: pd.DataFrame,
        actuals_df: pd.DataFrame,
        event_context: str = "",
        group_keys: list[str] = None,
    ) -> pd.DataFrame:
        """
        Full validation pipeline.

        Parameters
        ----------
        forecast_df : pd.DataFrame
            Must contain columns in group_keys plus: forecast_week, forecasted_qty
        actuals_df : pd.DataFrame
            Must contain columns in group_keys plus: week, actual_qty
        event_context : str
            Auto-generated from event_context_generator.
        group_keys : list[str], optional
            Columns defining the aggregation grain.
            Defaults to ["outlet_id", "category"].

        Returns
        -------
        pd.DataFrame with columns from ValidationResult
        """
        if group_keys is None:
            group_keys = ["outlet_id", "category"]

        # Step 1: Historical stats
        logger.info("Computing historical statistics...")
        self._hist_stats = compute_historical_stats(actuals_df, group_keys)
        logger.info(f"Stats for {len(self._hist_stats)} groups.")

        # Step 2: Deterministic checks
        logger.info("Running deterministic checks...")
        merged = forecast_df.merge(self._hist_stats, on=group_keys, how="left")

        results: list[ValidationResult] = []
        flagged_rows: list[dict] = []

        for _, row in merged.iterrows():
            hard = _check_hard_rules(row, group_keys)
            if hard:
                results.append(hard)
                continue

            stat = _check_statistical_rules(row, group_keys)
            if stat:
                results.append(stat)
                flagged_rows.append(row.to_dict())
                continue

            results.append(ValidationResult(
                group_key={k: row[k] for k in group_keys},
                forecast_week=row["forecast_week"],
                forecasted_qty=float(row["forecasted_qty"]),
                status="approved", confidence="high",
                flags=[], flag_reasons=[], check_tier="statistical",
            ))

        n_a = sum(1 for r in results if r.status == "approved")
        n_f = sum(1 for r in results if r.status == "flagged")
        n_r = sum(1 for r in results if r.status == "rejected")
        logger.info(f"Deterministic: {n_a} approved, {n_f} flagged, {n_r} rejected")

        # Step 3: LLM contextual check
        if self.config.use_llm_validator and flagged_rows and self.llm_client:
            logger.info(f"Sending {len(flagged_rows)} flagged rows to LLM...")

            cols = set(group_keys + [
                "forecast_week", "forecasted_qty",
                "hist_mean", "hist_std", "hist_min", "hist_max", "hist_cv",
                "hist_weeks", "last_4w_avg",
            ])
            payload = [{k: v for k, v in r.items() if k in cols} for r in flagged_rows]

            llm_results = self.llm_client.call_batched(
                system_prompt=_build_system_prompt(group_keys),
                user_message_template=USER_MSG_TEMPLATE,
                records=payload,
                extra_context={"event_context": event_context},
            )

            judgments = {tuple(r[k] for k in group_keys): r for r in llm_results}

            n_upgraded = 0
            for result in results:
                key = tuple(result.group_key[k] for k in group_keys)
                if key in judgments:
                    j = judgments[key]
                    result.status = j["revised_status"]
                    result.confidence = j.get("confidence", result.confidence)
                    result.flag_reasons.append(f"[LLM] {j.get('llm_reasoning', '')}")
                    result.check_tier = "contextual_llm"
                    if j["revised_status"] == "approved":
                        n_upgraded += 1

            logger.info(f"LLM upgraded {n_upgraded}/{len(judgments)} flagged -> approved")

        return results_to_dataframe(results)
