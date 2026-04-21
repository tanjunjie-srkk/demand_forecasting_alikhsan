"""
Agent C — Forecast Explainer
==============================
Al-Ikhsan Sports | Multi-Agent Forecast Analysis Pipeline

Translates SHAP values into human-readable narratives:
  1. Pre-processes SHAP output (sort, truncate to top N)
  2. Maps raw feature names to business-friendly labels
  3. Sends to LLM for narrative generation
  4. Returns structured explanations per Outlet x Category

Interface:
    explainer = AgentCExplainer(config, llm_client)
    results_df = explainer.run(validated_df, shap_df, event_context)
"""

import pandas as pd
import numpy as np
import json
import logging
from typing import Optional

from models import (
    ExplanationResult, FeatureExplanation,
    PipelineConfig, results_to_dataframe,
)
from llm_client import LLMClient

logger = logging.getLogger("pipeline.agent_c")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Feature Name → Business Label Mapping
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Extend this dict as you add features to the pipeline.
# The LLM also has a mapping in its prompt, but this one is used
# for the deterministic pre-processing layer.

FEATURE_LABELS = {
    # External / calendar features
    "ramadan_week_num": "Ramadan week effect",
    "is_ramadan": "Ramadan period",
    "is_national_sale": "National sale event",
    "school_reopen_proximity": "School reopening proximity",
    "is_school_holiday": "School holiday period",
    "is_epl_season": "EPL season",
    "is_monsoon": "Monsoon season",
    "monsoon_phase": "Monsoon phase",

    # Lag / rolling features
    "lag_1w": "Last week's demand",
    "lag_2w": "Demand 2 weeks ago",
    "lag_4w": "Demand 4 weeks ago",
    "rolling_mean_4w": "Recent 4-week average demand",
    "rolling_mean_8w": "8-week average demand",
    "rolling_std_4w": "Recent 4-week demand volatility",

    # Outlet / category features
    "outlet_avg_demand": "Outlet's typical demand level",
    "category_avg_demand": "Category's typical demand level",
    "outlet_size": "Outlet size",
    "outlet_age_weeks": "Outlet maturity",

    # Time features
    "week_of_year": "Week of year seasonality",
    "month": "Monthly seasonality",
    "is_month_end": "Month-end effect",
    "is_year_end": "Year-end effect",
}


def _get_feature_label(feature_name: str) -> str:
    """Look up business-friendly label, or auto-generate one."""
    if feature_name in FEATURE_LABELS:
        return FEATURE_LABELS[feature_name]
    # Auto-generate: replace underscores, title-case
    return feature_name.replace("_", " ").title()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SHAP Pre-Processing (Deterministic — No LLM)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def preprocess_shap_values(
    shap_df: pd.DataFrame,
    top_n: int = 7,
) -> list[dict]:
    """
    Sort SHAP values by absolute magnitude and keep top N per row.

    Parameters
    ----------
    shap_df : pd.DataFrame
        Must have columns: outlet_id, category, base_value,
        plus one column per feature containing its SHAP value.
        E.g., columns = [outlet_id, category, base_value,
                          ramadan_week_num, is_national_sale, lag_1w, ...]

    top_n : int
        Number of top features to keep per row.

    Returns
    -------
    list[dict]
        Each dict has: outlet_id, category, base_value,
        shap_values (dict of feature_name → shap_value, sorted by |value|),
        top_features (list of {feature_name, feature_label, shap_value, direction}).
    """
    meta_cols = {"outlet_id", "category", "base_value", "week", "forecast_week"}
    feature_cols = [c for c in shap_df.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(shap_df[c])]
    # Detect which meta columns actually exist in the DataFrame
    present_meta = [c for c in shap_df.columns if c in meta_cols and c != "base_value"]

    records = []
    for _, row in shap_df.iterrows():
        # Extract feature SHAP values
        sv = {col: float(row[col]) for col in feature_cols if not pd.isna(row[col])}

        # Sort by absolute value, keep top N
        sorted_features = sorted(sv.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]

        top_features = []
        for fname, fval in sorted_features:
            top_features.append({
                "feature_name": fname,
                "feature_label": _get_feature_label(fname),
                "shap_value": round(fval, 2),
                "direction": "up" if fval > 0 else "down",
            })

        record = {
            "base_value": round(float(row.get("base_value", 0)), 2),
            "shap_values": dict(sorted_features),
            "top_features": top_features,
        }
        # Add whichever meta columns are present (outlet_id, category, week, etc.)
        for mc in present_meta:
            record[mc] = row[mc]
        records.append(record)

    return records


def build_shap_dataframe(
    shap_values_array: np.ndarray,
    feature_names: list[str],
    forecast_df: pd.DataFrame,
    base_value: float,
) -> pd.DataFrame:
    """
    Convenience function: convert raw SHAP output arrays into the
    DataFrame format expected by preprocess_shap_values().

    Parameters
    ----------
    shap_values_array : np.ndarray
        Shape (n_samples, n_features) from shap.TreeExplainer.
    feature_names : list[str]
        Feature names matching the columns of shap_values_array.
    forecast_df : pd.DataFrame
        Must have outlet_id, category columns (same row order as shap_values_array).
    base_value : float
        Expected value from the SHAP explainer.

    Returns
    -------
    pd.DataFrame
        Ready for preprocess_shap_values().
    """
    shap_df = pd.DataFrame(shap_values_array, columns=feature_names)
    shap_df["outlet_id"] = forecast_df["outlet_id"].values
    shap_df["category"] = forecast_df["category"].values
    shap_df["base_value"] = base_value
    return shap_df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LLM Prompt
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _build_system_prompt(group_keys: Optional[list[str]] = None) -> str:
    """Build the LLM system prompt with a dynamic response format matching group_keys."""
    if group_keys is None:
        group_keys = ["outlet_id", "category"]

    key_fields = "\n".join(f'    "{k}": "str",' for k in group_keys)
    group_label = " x ".join(k.replace("_", " ").title() for k in group_keys)

    return f"""You are a demand forecast explainer agent for Al-Ikhsan Sports, a Malaysian sports retail chain.

You receive validated weekly demand forecasts with their pre-processed SHAP values (top features by importance). Your job is to write clear, human-readable narratives for non-technical retail planners.

INSTRUCTIONS:
1. For each {group_label} group, use the provided top features to write a 2-3 sentence narrative.
2. Use directional language: "pushed demand up by ~X units" or "pulled demand down by ~X units".
3. Translate feature labels into natural business language.
4. If validation_status is "flagged", add a brief commentary on whether the SHAP drivers explain the anomaly.
5. Keep narratives concise — planners read dozens of these.

RESPONSE FORMAT:
Return ONLY valid JSON. No markdown, no preamble.
[
  {{
{key_fields}
    "narrative": "2-3 sentence explanation",
    "flag_commentary": "str or null (only if validation_status is flagged)"
  }}
]""".strip()


# Default prompt (outlet_id x category) — kept for backwards compatibility
SYSTEM_PROMPT = _build_system_prompt(["outlet_id", "category"])

USER_MSG_TEMPLATE = """Generate human-readable explanations for these forecasts.

FORECAST DATA WITH SHAP VALUES:
{records_json}

EVENT CONTEXT:
{event_context}

Return explanations as JSON."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent C Class
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class AgentCExplainer:
    """
    Forecast explanation agent.

    Usage:
        explainer = AgentCExplainer(config, llm_client)
        results_df = explainer.run(validated_df, shap_df, event_context)
    """

    def __init__(self, config: PipelineConfig, llm_client: Optional[LLMClient] = None):
        self.config = config
        self.llm_client = llm_client

    def run(
        self,
        validated_df: pd.DataFrame,
        shap_df: pd.DataFrame,
        event_context: str = "",
        group_keys: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """
        Full explanation pipeline.

        Parameters
        ----------
        validated_df : pd.DataFrame
            Output of AgentBValidator.run(). Must include:
            group_keys columns, forecast_week, forecasted_qty,
            status, confidence, flags, flag_reasons
        shap_df : pd.DataFrame
            SHAP values with columns: group_keys columns + base_value + feature cols.
        event_context : str
            Auto-generated from event_context_generator.
        group_keys : list[str]
            Aggregation grain columns (e.g. ["category"] or ["outlet_id", "category"]).
            Defaults to ["outlet_id", "category"].

        Returns
        -------
        pd.DataFrame with columns from ExplanationResult
        """
        if group_keys is None:
            group_keys = ["outlet_id", "category"]

        # Step 1: Pre-process SHAP values (deterministic)
        logger.info("Pre-processing SHAP values...")
        shap_records = preprocess_shap_values(shap_df, top_n=self.config.shap_top_n)
        shap_lookup = {}
        for r in shap_records:
            key = tuple(r.get(k, "") for k in group_keys)
            shap_lookup[key] = r
        logger.info(f"SHAP data for {len(shap_records)} groups ({group_keys}).")

        # Step 2: Build combined payload for LLM
        # Merge validation results with SHAP data
        llm_payload = []
        for _, row in validated_df.iterrows():
            key = tuple(row.get(k, "") for k in group_keys)
            shap_data = shap_lookup.get(key, {})

            record = {k: row.get(k, "") for k in group_keys}
            record.update({
                "forecast_week": row["forecast_week"],
                "forecasted_qty": row["forecasted_qty"],
                "validation_status": row["status"],
                "base_value": shap_data.get("base_value"),
                "top_features": shap_data.get("top_features", []),
            })
            llm_payload.append(record)

        # Step 3: LLM narration
        results: list[ExplanationResult] = []

        if self.config.use_llm_explainer and self.llm_client:
            logger.info(f"Sending {len(llm_payload)} rows to LLM for narration...")

            # Build a dynamic system prompt that references the actual group keys
            system_prompt = _build_system_prompt(group_keys)

            llm_results = self.llm_client.call_batched(
                system_prompt=system_prompt,
                user_message_template=USER_MSG_TEMPLATE,
                records=llm_payload,
                extra_context={"event_context": event_context},
            )

            narr_lookup = {
                tuple(r.get(k, "") for k in group_keys): r
                for r in llm_results
            }
        else:
            logger.info("LLM explainer disabled — generating basic narratives...")
            narr_lookup = {}

        # Step 4: Assemble final results
        for item in llm_payload:
            key = tuple(item.get(k, "") for k in group_keys)
            narr = narr_lookup.get(key, {})

            # Build FeatureExplanation objects from pre-processed SHAP
            top_features = [
                FeatureExplanation(
                    feature_name=f["feature_name"],
                    feature_label=f["feature_label"],
                    shap_value=f["shap_value"],
                    direction=f["direction"],
                    description=(
                        f"{f['feature_label']} {'pushed demand up' if f['direction'] == 'up' else 'pulled demand down'} "
                        f"by ~{abs(f['shap_value']):.0f} units"
                    ),
                )
                for f in item.get("top_features", [])
            ]

            # Use LLM narrative if available, otherwise build a basic one
            if narr.get("narrative"):
                narrative = narr["narrative"]
            else:
                narrative = self._build_fallback_narrative(item, top_features, group_keys)

            results.append(ExplanationResult(
                group_key={k: item.get(k, "") for k in group_keys},
                forecast_week=item["forecast_week"],
                forecasted_qty=item["forecasted_qty"],
                validation_status=item["validation_status"],
                top_features=top_features,
                narrative=narrative,
                flag_commentary=narr.get("flag_commentary"),
            ))

        logger.info(f"Explanations generated for {len(results)} rows.")
        return results_to_dataframe(results)

    @staticmethod
    def _build_fallback_narrative(
        item: dict,
        top_features: list[FeatureExplanation],
        group_keys: Optional[list[str]] = None,
    ) -> str:
        """
        Generate a basic narrative without LLM (deterministic fallback).
        Used when use_llm_explainer=False or LLM call fails.
        """
        if group_keys is None:
            group_keys = ["outlet_id", "category"]

        label = " | ".join(str(item.get(k, "")) for k in group_keys)

        if not top_features:
            return (
                f"Forecast of {item['forecasted_qty']:.0f} units for {label}. "
                f"No SHAP data available for explanation."
            )

        top_3 = top_features[:3]
        drivers = []
        for f in top_3:
            direction = "up" if f.direction == "up" else "down"
            drivers.append(f"{f.feature_label} ({direction} ~{abs(f.shap_value):.0f})")

        return (
            f"Forecast of {item['forecasted_qty']:.0f} units for {label}. "
            f"Key drivers: {', '.join(drivers)}."
        )
