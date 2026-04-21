"""
Event Context Auto-Generator
==============================
Converts your LightGBM external feature flags into a human-readable
event context string for the LLM agents.

This reads the SAME feature row you feed into the model — no separate
data source needed. The pipeline stays fully automated.

Usage:
    from event_context_generator import generate_event_context

    # feature_row = the external features for the target forecast week
    context = generate_event_context(feature_row)
    # → "Ramadan week 3, EPL season active, school reopen in 2 weeks, monsoon season"
"""

import pandas as pd
from typing import Union


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# APPROACH 1: Rule-Based Translator (Recommended for Production)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# WHY THIS APPROACH:
# - Zero API cost (no LLM call needed just to describe events)
# - Deterministic (same features → same context string every time)
# - Fast (runs in microseconds)
# - You already have the feature columns — just map them to English
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ── Feature-to-English Mapping ──────────────────────────────────
# Each entry: (feature_name, condition_fn, description_template)
#
# condition_fn:  Takes the feature value → returns True if the event is active.
# description_template: A callable that takes the feature value and returns
#                       a human-readable string.
#
# Add new events here as you add features to your pipeline.

EVENT_MAPPINGS = [
    {
        "feature": "ramadan_week_num",
        "condition": lambda v: v is not None and v > 0,
        "describe": lambda v: f"Ramadan week {int(v)}",
        "priority": 1,  # Lower = more important (for ordering)
    },
    {
        "feature": "is_national_sale",
        "condition": lambda v: v == 1,
        "describe": lambda v: "National sale event active",
        "priority": 2,
    },
    {
        "feature": "school_reopen_proximity",
        "condition": lambda v: v is not None and 0 < v <= 3,
        "describe": lambda v: (
            "School reopening this week" if v <= 0.5
            else f"School reopen in ~{int(v)} week{'s' if v > 1 else ''}"
        ),
        "priority": 3,
    },
    {
        "feature": "is_school_holiday",
        "condition": lambda v: v == 1,
        "describe": lambda v: "School holiday period",
        "priority": 4,
    },
    {
        "feature": "is_epl_season",
        "condition": lambda v: v == 1,
        "describe": lambda v: "EPL season active",
        "priority": 5,
    },
    {
        "feature": "is_monsoon",
        "condition": lambda v: v == 1,
        "describe": lambda v: "Monsoon season",
        "priority": 6,
    },
]

# ── Negative context (what's NOT happening — useful for the LLM) ──
NEGATIVE_MAPPINGS = [
    {
        "feature": "is_national_sale",
        "condition": lambda v: v == 0 or v is None,
        "describe": lambda v: "No national sale",
    },
    {
        "feature": "ramadan_week_num",
        "condition": lambda v: v is None or v == 0,
        "describe": lambda v: "Not Ramadan period",
    },
]


def generate_event_context(
    feature_row: Union[dict, pd.Series],
    include_negatives: bool = True,
    include_week_label: bool = True,
    forecast_week: str = None,
) -> str:
    """
    Convert a single week's external features into a human-readable
    event context string.

    Parameters
    ----------
    feature_row : dict or pd.Series
        The external feature values for the forecast week.
        Expected keys match your feature columns:
        ramadan_week_num, is_national_sale, school_reopen_proximity,
        is_school_holiday, is_epl_season, is_monsoon, etc.

    include_negatives : bool
        If True, also mention notable non-events (e.g., "No national sale").
        Helps the LLM rule out causes.

    include_week_label : bool
        If True, prepend the forecast week label.

    forecast_week : str
        E.g., "2026-W16". Included in the output if provided.

    Returns
    -------
    str
        E.g., "Forecast week: 2026-W16. Ramadan week 3, EPL season active,
        school reopen in 2 weeks. No national sale."
    """
    if isinstance(feature_row, pd.Series):
        feature_row = feature_row.to_dict()

    # Collect active events
    active_events = []
    for mapping in sorted(EVENT_MAPPINGS, key=lambda m: m["priority"]):
        feature_name = mapping["feature"]
        value = feature_row.get(feature_name)

        # Handle NaN from pandas
        if isinstance(value, float) and pd.isna(value):
            value = None

        try:
            if mapping["condition"](value):
                active_events.append(mapping["describe"](value))
        except (TypeError, ValueError):
            continue

    # Collect notable non-events
    negative_events = []
    if include_negatives:
        for mapping in NEGATIVE_MAPPINGS:
            feature_name = mapping["feature"]
            value = feature_row.get(feature_name)

            if isinstance(value, float) and pd.isna(value):
                value = None

            try:
                if mapping["condition"](value):
                    negative_events.append(mapping["describe"](value))
            except (TypeError, ValueError):
                continue

    # Build the context string
    parts = []

    if include_week_label and forecast_week:
        parts.append(f"Forecast week: {forecast_week}")

    if active_events:
        parts.append(", ".join(active_events))
    else:
        parts.append("No notable events this week")

    if negative_events:
        parts.append(". ".join(negative_events))

    return ". ".join(parts) + "."


def generate_batch_event_context(
    features_df: pd.DataFrame,
    week_column: str = "week",
) -> dict[str, str]:
    """
    Generate event context for multiple weeks at once.
    Useful when validating forecasts across several weeks.

    Parameters
    ----------
    features_df : pd.DataFrame
        External features with one row per week.
        Must include a week identifier column.

    week_column : str
        Name of the column containing week labels.

    Returns
    -------
    dict
        Mapping of week_label → event context string.
    """
    contexts = {}
    for _, row in features_df.iterrows():
        week_label = row[week_column]
        contexts[week_label] = generate_event_context(
            feature_row=row,
            forecast_week=str(week_label),
        )
    return contexts


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# INTEGRATION: How This Plugs Into Agent B
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# In your pipeline notebook:
#
#   from event_context_generator import generate_event_context
#   from agent_b_validator import run_validation_pipeline
#
#   # Your external features for the target week (already computed)
#   target_week_features = external_features_df[
#       external_features_df["week"] == "2026-W16"
#   ].iloc[0]
#
#   # Auto-generate the context string
#   event_context = generate_event_context(
#       feature_row=target_week_features,
#       forecast_week="2026-W16",
#   )
#   # → "Forecast week: 2026-W16. Ramadan week 3, EPL season active.
#   #    No national sale."
#
#   # Pass it into the validation pipeline
#   results = run_validation_pipeline(
#       forecast_df=forecast_df,
#       actuals_df=actuals_df,
#       event_context=event_context,  # ← fully automated, no manual input
#       openai_api_key=OPENAI_KEY,
#   )
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEMO
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":

    # Simulate different weekly scenarios
    scenarios = [
        {
            "label": "Ramadan peak + EPL",
            "features": {
                "ramadan_week_num": 3,
                "is_national_sale": 0,
                "school_reopen_proximity": 5,
                "is_school_holiday": 0,
                "is_epl_season": 1,
                "is_monsoon": 0,
            },
        },
        {
            "label": "School reopen + national sale",
            "features": {
                "ramadan_week_num": 0,
                "is_national_sale": 1,
                "school_reopen_proximity": 1,
                "is_school_holiday": 0,
                "is_epl_season": 0,
                "is_monsoon": 0,
            },
        },
        {
            "label": "Quiet week (monsoon only)",
            "features": {
                "ramadan_week_num": 0,
                "is_national_sale": 0,
                "school_reopen_proximity": 8,
                "is_school_holiday": 0,
                "is_epl_season": 0,
                "is_monsoon": 1,
            },
        },
        {
            "label": "Nothing happening",
            "features": {
                "ramadan_week_num": 0,
                "is_national_sale": 0,
                "school_reopen_proximity": 10,
                "is_school_holiday": 0,
                "is_epl_season": 0,
                "is_monsoon": 0,
            },
        },
    ]

    print("=" * 70)
    print("EVENT CONTEXT GENERATOR — Demo Scenarios")
    print("=" * 70)

    for scenario in scenarios:
        context = generate_event_context(
            feature_row=scenario["features"],
            forecast_week="2026-W16",
        )
        print(f"\n📅 Scenario: {scenario['label']}")
        print(f"   Features: {scenario['features']}")
        print(f"   Context:  {context}")
