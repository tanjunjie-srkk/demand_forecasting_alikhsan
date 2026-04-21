"""
Functional API — Agent Pipeline
================================
Call any pipeline step as a plain function.
No class instantiation needed for deterministic operations;
pass config + llm_client only when you want the LLM layer.

Deterministic only (zero API calls):
    from functional import validate_deterministic, explain_deterministic

    validated_df, hist_stats = validate_deterministic(
        forecast_df, actuals_df, group_keys=["category"]
    )
    explained_df = explain_deterministic(validated_df, shap_df)

Full pipeline (with LLM):
    from functional import validate_forecasts, explain_forecasts

    validated_df, hist_stats = validate_forecasts(
        forecast_df, actuals_df, event_context,
        group_keys=["category"], config=config,
    )
    explained_df = explain_forecasts(
        validated_df, shap_df, event_context, config=config,
    )

Available functions
-------------------
Core pipeline steps:
    validate_deterministic      Tier 1+2 validation, no LLM
    validate_forecasts          Full validation with optional LLM (Tier 3)
    explain_deterministic       SHAP narratives without LLM
    explain_forecasts           Full explanation with optional LLM
    compute_monthly_order_quantity  Order qty calculation (already standalone)

Building blocks:
    generate_event_context      External features → event string
    compute_historical_stats    Actuals → per-group stats
    preprocess_shap_values      Raw SHAP → sorted top-N per row
    build_shap_dataframe        Raw SHAP arrays → DataFrame
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional

from models import (
    ValidationResult,
    ExplanationResult,
    FeatureExplanation,
    PipelineConfig,
    results_to_dataframe,
)
from llm_client import LLMClient

# ── Re-exports (so users import everything from one place) ───────
from event_context_generator import generate_event_context  # noqa: F401
from agent_b_validator import (  # noqa: F401
    compute_historical_stats,
    _check_hard_rules,
    _check_statistical_rules,
    _build_system_prompt as _build_validator_system_prompt,
    THRESHOLDS as VALIDATOR_THRESHOLDS,
    USER_MSG_TEMPLATE as VALIDATOR_USER_MSG_TEMPLATE,
)
from agent_c_explainer import (  # noqa: F401
    preprocess_shap_values,
    build_shap_dataframe,
    FEATURE_LABELS,
    _get_feature_label,
)
from agent_d_recommender import compute_monthly_order_quantity  # noqa: F401

logger = logging.getLogger("pipeline.functional")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent B — Validation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def validate_deterministic(
    forecast_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    group_keys: list[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run Tier 1 (hard rules) + Tier 2 (statistical) validation.
    No LLM, no config object needed.

    Parameters
    ----------
    forecast_df : DataFrame with group_keys + [forecast_week, forecasted_qty]
    actuals_df  : DataFrame with group_keys + [week, actual_qty]
    group_keys  : Aggregation grain. Defaults to ["outlet_id", "category"].

    Returns
    -------
    (validated_df, hist_stats_df)
    """
    if group_keys is None:
        group_keys = ["outlet_id", "category"]

    hist_stats = compute_historical_stats(actuals_df, group_keys)
    merged = forecast_df.merge(hist_stats, on=group_keys, how="left")

    results: list[ValidationResult] = []
    for _, row in merged.iterrows():
        hard = _check_hard_rules(row, group_keys)
        if hard:
            results.append(hard)
            continue

        stat = _check_statistical_rules(row, group_keys)
        if stat:
            results.append(stat)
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

    return results_to_dataframe(results), hist_stats


def validate_forecasts(
    forecast_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    event_context: str = "",
    group_keys: list[str] = None,
    config: Optional[PipelineConfig] = None,
    llm_client: Optional[LLMClient] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full validation: deterministic Tier 1+2 + optional LLM Tier 3.

    If config / llm_client are None, falls back to validate_deterministic().

    Parameters
    ----------
    forecast_df  : DataFrame with group_keys + [forecast_week, forecasted_qty]
    actuals_df   : DataFrame with group_keys + [week, actual_qty]
    event_context: Event string from generate_event_context()
    group_keys   : Aggregation grain. Defaults to ["outlet_id", "category"].
    config       : PipelineConfig (needed for LLM). None = deterministic only.
    llm_client   : LLMClient instance (needed for LLM). None = deterministic only.

    Returns
    -------
    (validated_df, hist_stats_df)
    """
    use_llm = (
        config is not None
        and llm_client is not None
        and getattr(config, "use_llm_validator", False)
    )

    if not use_llm:
        return validate_deterministic(forecast_df, actuals_df, group_keys)

    # Full pipeline via class (keeps LLM batching / retry logic)
    from agent_b_validator import AgentBValidator
    validator = AgentBValidator(config, llm_client)
    validated_df = validator.run(forecast_df, actuals_df, event_context, group_keys)
    return validated_df, validator.hist_stats


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent C — Explanation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _build_fallback_narrative(
    row: dict,
    top_features: list[FeatureExplanation],
) -> str:
    """Basic narrative when LLM is off."""
    qty = row.get("forecasted_qty", 0)
    cat = row.get("category", "unknown")
    outlet = row.get("outlet_id", "")

    location = f" at {outlet}" if outlet else ""

    if not top_features:
        return (
            f"Forecast of {qty:.0f} units for {cat}{location}. "
            f"No SHAP data available for explanation."
        )

    top_3 = top_features[:3]
    drivers = []
    for f in top_3:
        direction = "up" if f.direction == "up" else "down"
        drivers.append(f"{f.feature_label} ({direction} ~{abs(f.shap_value):.0f})")

    return (
        f"Forecast of {qty:.0f} units for {cat}{location}. "
        f"Key drivers: {', '.join(drivers)}."
    )


def explain_deterministic(
    validated_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    top_n: int = 7,
    group_keys: list[str] = None,
) -> pd.DataFrame:
    """
    Generate SHAP-based narratives — deterministic, no LLM.

    Parameters
    ----------
    validated_df : Output of validate_forecasts() / validate_deterministic().
                   Must include: group key columns, forecast_week, forecasted_qty, status
    shap_df      : SHAP DataFrame with group key columns + base_value + feature cols.
    top_n        : Top N SHAP features per row.
    group_keys   : Columns used for matching validated rows to SHAP rows.
                   Defaults to ["outlet_id", "category"].

    Returns
    -------
    pd.DataFrame with ExplanationResult columns.
    """
    if group_keys is None:
        group_keys = ["outlet_id", "category"]

    # Pre-process SHAP values
    shap_records = preprocess_shap_values(shap_df, top_n=top_n)

    # Build lookup keyed by group
    shap_lookup = {}
    for r in shap_records:
        key = tuple(r.get(k, "") for k in group_keys)
        shap_lookup[key] = r

    results: list[ExplanationResult] = []

    for _, row in validated_df.iterrows():
        key = tuple(row.get(k, "") for k in group_keys)
        shap_data = shap_lookup.get(key, {})

        # Build FeatureExplanation objects
        top_features = [
            FeatureExplanation(
                feature_name=f["feature_name"],
                feature_label=f["feature_label"],
                shap_value=f["shap_value"],
                direction=f["direction"],
                description=(
                    f"{f['feature_label']} "
                    f"{'pushed demand up' if f['direction'] == 'up' else 'pulled demand down'} "
                    f"by ~{abs(f['shap_value']):.0f} units"
                ),
            )
            for f in shap_data.get("top_features", [])
        ]

        narrative = _build_fallback_narrative(row.to_dict(), top_features)

        results.append(ExplanationResult(
            group_key={k: row.get(k, "") for k in group_keys},
            forecast_week=row["forecast_week"],
            forecasted_qty=row["forecasted_qty"],
            validation_status=row.get("status", "approved"),
            top_features=top_features,
            narrative=narrative,
            flag_commentary=None,
        ))

    logger.info(f"Explanations generated for {len(results)} rows (deterministic).")
    return results_to_dataframe(results)


def explain_forecasts(
    validated_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    event_context: str = "",
    top_n: int = 7,
    group_keys: list[str] = None,
    config: Optional[PipelineConfig] = None,
    llm_client: Optional[LLMClient] = None,
) -> pd.DataFrame:
    """
    Full explanation: SHAP pre-processing + optional LLM narration.

    Falls back to explain_deterministic() when config/llm_client are absent.

    Returns
    -------
    pd.DataFrame with ExplanationResult columns.
    """
    use_llm = (
        config is not None
        and llm_client is not None
        and getattr(config, "use_llm_explainer", False)
    )

    if not use_llm:
        return explain_deterministic(validated_df, shap_df, top_n, group_keys)

    # Full pipeline via class (keeps LLM batching)
    from agent_c_explainer import AgentCExplainer
    explainer = AgentCExplainer(config, llm_client)
    return explainer.run(validated_df, shap_df, event_context, group_keys)
