"""
Agent B — Forecast Validator (Deterministic + LLM Hybrid)
==========================================================
Al-Ikhsan Sports | Demand Forecasting Pipeline

This module:
1. Computes historical statistics from your actuals data
2. Runs deterministic checks (hard rules + statistical rules)
3. Sends only ambiguous/flagged rows to the LLM for contextual judgment
4. Returns a unified validation result for every forecast row

Usage:
    from agent_b_validator import run_validation_pipeline
    results = run_validation_pipeline(forecast_df, actuals_df, event_context, openai_api_key)
"""

import pandas as pd
import numpy as np
import json
from openai import OpenAI
from dataclasses import dataclass, asdict
from typing import Optional


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 1: Compute Historical Statistics from Actuals
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# WHY: The validator needs to know "what's normal" for each
# Outlet × Category pair. We compute this once from your actuals
# table and reuse it for every forecast batch.
#
# INPUT: Your actuals DataFrame — the same data you trained on.
# Expected columns:
#   - outlet_id     (str)  e.g., "OUT_012"
#   - category      (str)  e.g., "Footwear"
#   - week          (str)  e.g., "2025-W01" or datetime
#   - actual_qty    (int/float)  weekly demand actuals
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_historical_stats(actuals_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate actuals into per-Outlet × Category historical statistics.

    These stats form the checking criteria for the validator:
    - hist_mean:   Average weekly demand (center of "normal")
    - hist_std:    Standard deviation (spread of "normal")
    - hist_min:    Minimum observed demand
    - hist_max:    Maximum observed demand
    - hist_median: Median weekly demand (robust center)
    - hist_cv:     Coefficient of variation (std/mean) — measures volatility
    - hist_p25:    25th percentile
    - hist_p75:    75th percentile
    - hist_iqr:    Interquartile range (p75 - p25)
    - hist_weeks:  Number of weeks with data (data maturity)
    - last_4w_avg: Trailing 4-week average (recent trend)

    Parameters
    ----------
    actuals_df : pd.DataFrame
        Raw actuals with columns: outlet_id, category, week, actual_qty

    Returns
    -------
    pd.DataFrame
        One row per Outlet × Category with all stats above.
    """
    # Sort to ensure trailing averages are correct
    actuals_df = actuals_df.sort_values(["outlet_id", "category", "week"])

    # Core aggregations
    stats = actuals_df.groupby(["outlet_id", "category"]).agg(
        hist_mean=("actual_qty", "mean"),
        hist_std=("actual_qty", "std"),
        hist_min=("actual_qty", "min"),
        hist_max=("actual_qty", "max"),
        hist_median=("actual_qty", "median"),
        hist_p25=("actual_qty", lambda x: np.percentile(x, 25)),
        hist_p75=("actual_qty", lambda x: np.percentile(x, 75)),
        hist_weeks=("actual_qty", "count"),
    ).reset_index()

    # Derived metrics
    stats["hist_cv"] = (stats["hist_std"] / stats["hist_mean"]).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)
    stats["hist_iqr"] = stats["hist_p75"] - stats["hist_p25"]

    # Trailing 4-week average (most recent trend per outlet-category)
    trailing = (
        actuals_df.groupby(["outlet_id", "category"])
        .tail(4)  # last 4 rows = last 4 weeks (data is sorted)
        .groupby(["outlet_id", "category"])["actual_qty"]
        .mean()
        .reset_index()
        .rename(columns={"actual_qty": "last_4w_avg"})
    )

    stats = stats.merge(trailing, on=["outlet_id", "category"], how="left")

    # Round for cleanliness
    float_cols = [c for c in stats.columns if c.startswith("hist_") or c == "last_4w_avg"]
    stats[float_cols] = stats[float_cols].round(2)

    return stats


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 2: Deterministic Pre-Checks (No LLM Needed)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# These are rules that can be evaluated with pure Python/pandas.
# They run fast, cost nothing, and catch the obvious problems.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@dataclass
class ValidationResult:
    """Result for a single forecast row."""
    outlet_id: str
    category: str
    forecast_week: str
    forecasted_qty: float
    status: str            # "approved" | "flagged" | "rejected"
    confidence: str        # "high" | "medium" | "low"
    flags: list[str]       # e.g., ["spike_detected", "zero_forecast"]
    flag_reasons: list[str]  # Human-readable explanations
    check_tier: str        # "hard_rule" | "statistical" | "contextual_llm"


# ── Configurable Thresholds ─────────────────────────────────────
# Adjust these based on domain knowledge or experimentation.

THRESHOLDS = {
    "max_multiplier": 3.0,      # Flag if forecast > N × hist_mean
    "spike_std_dev": 2.5,       # Flag if forecast > mean + N × std
    "zero_min_mean": 5.0,       # Flag zero forecast if hist_mean > N
    "flatness_cv_min": 0.3,     # Flag flat forecast if hist_cv > N
    "min_weeks_for_stats": 12,  # Below this → "low_confidence" (skip stats checks)
    "extreme_multiplier": 5.0,  # Reject if forecast > N × hist_mean (hard rule)
}


def _check_hard_rules(row: pd.Series) -> Optional[ValidationResult]:
    """
    Tier 1: Hard rules — always wrong, no exceptions.
    Returns a ValidationResult if a hard rule is violated, else None.
    """
    flags = []
    reasons = []

    # Rule 1: Negative forecast
    if row["forecasted_qty"] < 0:
        flags.append("negative_forecast")
        reasons.append(
            f"Forecast is {row['forecasted_qty']:.1f} — demand cannot be negative."
        )

    # Rule 2: NaN / null forecast
    if pd.isna(row["forecasted_qty"]):
        flags.append("null_forecast")
        reasons.append("Model produced no forecast (NaN/null).")

    # Rule 3: Extreme spike (> 5× mean) — hard reject, not just flag
    if (
        not pd.isna(row.get("hist_mean"))
        and row["hist_mean"] > 0
        and row["forecasted_qty"] > THRESHOLDS["extreme_multiplier"] * row["hist_mean"]
    ):
        flags.append("extreme_spike")
        reasons.append(
            f"Forecast ({row['forecasted_qty']:.0f}) is "
            f"{row['forecasted_qty'] / row['hist_mean']:.1f}× the historical mean "
            f"({row['hist_mean']:.0f}). Exceeds hard rejection threshold of "
            f"{THRESHOLDS['extreme_multiplier']}×."
        )

    if flags:
        return ValidationResult(
            outlet_id=row["outlet_id"],
            category=row["category"],
            forecast_week=row["forecast_week"],
            forecasted_qty=float(row["forecasted_qty"]) if not pd.isna(row["forecasted_qty"]) else None,
            status="rejected",
            confidence="high",
            flags=flags,
            flag_reasons=reasons,
            check_tier="hard_rule",
        )
    return None


def _check_statistical_rules(row: pd.Series) -> Optional[ValidationResult]:
    """
    Tier 2: Statistical rules — compare forecast against historical bounds.
    Returns a ValidationResult if flagged, else None (= approved).
    """
    # Skip stats checks for immature outlet-category pairs
    if row.get("hist_weeks", 0) < THRESHOLDS["min_weeks_for_stats"]:
        return ValidationResult(
            outlet_id=row["outlet_id"],
            category=row["category"],
            forecast_week=row["forecast_week"],
            forecasted_qty=float(row["forecasted_qty"]),
            status="flagged",
            confidence="low",
            flags=["insufficient_history"],
            flag_reasons=[
                f"Only {row.get('hist_weeks', 0)} weeks of history "
                f"(need {THRESHOLDS['min_weeks_for_stats']}). "
                f"Cannot validate statistically — marking as low confidence."
            ],
            check_tier="statistical",
        )

    flags = []
    reasons = []
    mean = row["hist_mean"]
    std = row["hist_std"] if not pd.isna(row["hist_std"]) else 0

    # Rule 1: Bound check — forecast > 3× historical mean
    if mean > 0 and row["forecasted_qty"] > THRESHOLDS["max_multiplier"] * mean:
        multiplier = row["forecasted_qty"] / mean
        flags.append("high_bound_breach")
        reasons.append(
            f"Forecast ({row['forecasted_qty']:.0f}) is {multiplier:.1f}× the "
            f"historical mean ({mean:.0f}). Threshold: {THRESHOLDS['max_multiplier']}×."
        )

    # Rule 2: Spike detection — forecast > mean + 2.5σ
    upper_bound = mean + THRESHOLDS["spike_std_dev"] * std
    if std > 0 and row["forecasted_qty"] > upper_bound:
        z_score = (row["forecasted_qty"] - mean) / std
        flags.append("spike_detected")
        reasons.append(
            f"Forecast ({row['forecasted_qty']:.0f}) is {z_score:.1f} standard "
            f"deviations above the mean. Upper bound: {upper_bound:.0f}."
        )

    # Rule 3: Zero forecast for active category
    if row["forecasted_qty"] == 0 and mean > THRESHOLDS["zero_min_mean"]:
        flags.append("zero_forecast_active_category")
        reasons.append(
            f"Forecast is 0 but historical mean is {mean:.0f} units/week. "
            f"Likely under-prediction."
        )

    # Rule 4: Suspicious flatness — forecast == last_4w_avg for volatile category
    if (
        row.get("hist_cv", 0) > THRESHOLDS["flatness_cv_min"]
        and not pd.isna(row.get("last_4w_avg"))
        and abs(row["forecasted_qty"] - row["last_4w_avg"]) < 1.0
    ):
        flags.append("suspiciously_flat")
        reasons.append(
            f"Forecast ({row['forecasted_qty']:.0f}) equals the trailing 4-week "
            f"average ({row['last_4w_avg']:.0f}) but this category has high "
            f"volatility (CV={row['hist_cv']:.2f}). Model may not be learning."
        )

    # Rule 5: Forecast below historical minimum (unusual drop)
    if row["forecasted_qty"] < row["hist_min"] and row["hist_min"] > 0:
        flags.append("below_historical_min")
        reasons.append(
            f"Forecast ({row['forecasted_qty']:.0f}) is below the historical "
            f"minimum ({row['hist_min']:.0f}). Unusual under-prediction."
        )

    if flags:
        return ValidationResult(
            outlet_id=row["outlet_id"],
            category=row["category"],
            forecast_week=row["forecast_week"],
            forecasted_qty=float(row["forecasted_qty"]),
            status="flagged",
            confidence="medium",
            flags=flags,
            flag_reasons=reasons,
            check_tier="statistical",
        )

    # ✅ All checks passed
    return None


def run_deterministic_checks(
    forecast_df: pd.DataFrame,
    hist_stats: pd.DataFrame,
) -> tuple[list[ValidationResult], pd.DataFrame]:
    """
    Run Tier 1 (hard rules) and Tier 2 (statistical rules) on all rows.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Columns: outlet_id, category, forecast_week, forecasted_qty
    hist_stats : pd.DataFrame
        Output of compute_historical_stats()

    Returns
    -------
    results : list[ValidationResult]
        Validation results for rows that were resolved (rejected/flagged/approved)
    flagged_for_llm : pd.DataFrame
        Rows that were flagged and need LLM contextual judgment
    """
    # Merge forecast with historical stats
    merged = forecast_df.merge(
        hist_stats,
        on=["outlet_id", "category"],
        how="left",
    )

    results = []
    flagged_rows = []

    for _, row in merged.iterrows():
        # Tier 1: Hard rules
        hard_result = _check_hard_rules(row)
        if hard_result is not None:
            results.append(hard_result)
            continue

        # Tier 2: Statistical rules
        stat_result = _check_statistical_rules(row)
        if stat_result is not None:
            results.append(stat_result)
            # Also collect flagged rows for optional LLM review
            flagged_rows.append(row.to_dict())
            continue

        # ✅ Passed all checks → approved
        results.append(ValidationResult(
            outlet_id=row["outlet_id"],
            category=row["category"],
            forecast_week=row["forecast_week"],
            forecasted_qty=float(row["forecasted_qty"]),
            status="approved",
            confidence="high",
            flags=[],
            flag_reasons=[],
            check_tier="statistical",
        ))

    flagged_for_llm = pd.DataFrame(flagged_rows) if flagged_rows else pd.DataFrame()
    return results, flagged_for_llm


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 3: LLM Contextual Check (Only for Flagged Rows)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Only the ambiguous rows reach here. The LLM decides whether a
# flagged row should stay "flagged" or be upgraded to "approved"
# based on business context (events, seasonality, outlet profile).
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

AGENT_B_LLM_SYSTEM_PROMPT = """
You are a demand forecast validation agent for Al-Ikhsan Sports, a Malaysian sports retail chain with ~80 outlets.

YOUR ROLE:
You receive forecast rows that have already been FLAGGED by deterministic statistical checks. Your job is to apply contextual business judgment to decide whether the flag is a genuine concern or a false alarm.

CONTEXT YOU SHOULD CONSIDER:
- Known events this week (Ramadan, national sales, school reopen, EPL season, monsoon)
- Outlet maturity (new outlets may have legitimate ramp-up spikes)
- Category seasonality (some categories naturally spike during specific periods)
- Whether the flag type + event context together explain the anomaly

FOR EACH ROW, decide:
- "approved" — The flag is a false alarm; there's a plausible business reason for the anomaly.
- "flagged" — The flag is legitimate; this forecast needs human review before acting on it.

RESPONSE FORMAT:
Return ONLY a valid JSON array. No markdown, no explanation, no preamble.

[
  {
    "outlet_id": "string",
    "category": "string",
    "revised_status": "approved" | "flagged",
    "confidence": "high" | "medium" | "low",
    "llm_reasoning": "string (1-2 sentence explanation of your judgment)"
  }
]
""".strip()


def run_llm_contextual_check(
    flagged_df: pd.DataFrame,
    event_context: str,
    openai_api_key: str,
    model: str = "gpt-4o-mini",
) -> dict:
    """
    Send flagged rows to the LLM for contextual judgment.

    Parameters
    ----------
    flagged_df : pd.DataFrame
        Flagged rows with historical stats (output of run_deterministic_checks)
    event_context : str
        Free-text description of known events this week,
        e.g., "Ramadan week 3, no national sale, schools in session"
    openai_api_key : str
        OpenAI API key
    model : str
        Model to use (default: gpt-4o-mini for cost efficiency)

    Returns
    -------
    dict
        Keyed by (outlet_id, category) → LLM judgment dict
    """
    if flagged_df.empty:
        return {}

    client = OpenAI(api_key=openai_api_key)

    # Prepare the payload — only send columns the LLM needs
    cols_for_llm = [
        "outlet_id", "category", "forecast_week", "forecasted_qty",
        "hist_mean", "hist_std", "hist_min", "hist_max", "hist_cv",
        "hist_weeks", "last_4w_avg",
    ]
    available_cols = [c for c in cols_for_llm if c in flagged_df.columns]
    payload = flagged_df[available_cols].to_dict(orient="records")

    user_message = f"""Here are forecast rows that were FLAGGED by statistical checks. 
Apply contextual judgment to decide if each flag is a genuine concern or a false alarm.

FLAGGED ROWS:
{json.dumps(payload, indent=2)}

EVENT CONTEXT FOR THIS WEEK:
{event_context}

Return your judgment for each row as JSON."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": AGENT_B_LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    raw = json.loads(response.choices[0].message.content)
    # Handle OpenAI JSON mode wrapping
    if isinstance(raw, dict):
        raw = list(raw.values())[0] if len(raw) == 1 else raw

    # Index by (outlet_id, category) for easy lookup
    return {
        (r["outlet_id"], r["category"]): r
        for r in raw
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP 4: Full Pipeline — Orchestrate Everything
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def run_validation_pipeline(
    forecast_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    event_context: str = "",
    openai_api_key: str = None,
    use_llm: bool = True,
    llm_model: str = "gpt-4o-mini",
) -> pd.DataFrame:
    """
    Full Agent B pipeline: compute stats → deterministic checks → LLM review.

    Parameters
    ----------
    forecast_df : pd.DataFrame
        Columns: outlet_id, category, forecast_week, forecasted_qty
    actuals_df : pd.DataFrame
        Columns: outlet_id, category, week, actual_qty
    event_context : str
        E.g., "Ramadan week 3, EPL matchday, no national sale"
    openai_api_key : str
        Required if use_llm=True
    use_llm : bool
        If False, skip the LLM step (useful for testing / cost saving)
    llm_model : str
        OpenAI model for contextual checks

    Returns
    -------
    pd.DataFrame
        One row per forecast with validation results.
    """
    # Step 1: Compute historical stats
    print("📊 Computing historical statistics...")
    hist_stats = compute_historical_stats(actuals_df)
    print(f"   Stats computed for {len(hist_stats)} Outlet × Category pairs.")

    # Step 2: Run deterministic checks
    print("🔍 Running deterministic checks...")
    results, flagged_for_llm = run_deterministic_checks(forecast_df, hist_stats)

    n_approved = sum(1 for r in results if r.status == "approved")
    n_flagged = sum(1 for r in results if r.status == "flagged")
    n_rejected = sum(1 for r in results if r.status == "rejected")
    print(f"   Results: {n_approved} approved, {n_flagged} flagged, {n_rejected} rejected")

    # Step 3: LLM contextual check (only for flagged rows)
    if use_llm and not flagged_for_llm.empty and openai_api_key:
        print(f"🤖 Sending {len(flagged_for_llm)} flagged rows to LLM for contextual review...")
        llm_judgments = run_llm_contextual_check(
            flagged_for_llm, event_context, openai_api_key, model=llm_model
        )

        # Merge LLM judgments back into results
        for result in results:
            key = (result.outlet_id, result.category)
            if key in llm_judgments:
                judgment = llm_judgments[key]
                result.status = judgment["revised_status"]
                result.confidence = judgment.get("confidence", result.confidence)
                result.flag_reasons.append(
                    f"[LLM Review] {judgment.get('llm_reasoning', 'No reasoning provided')}"
                )
                result.check_tier = "contextual_llm"

        n_upgraded = sum(
            1 for k, j in llm_judgments.items() if j["revised_status"] == "approved"
        )
        print(f"   LLM upgraded {n_upgraded}/{len(llm_judgments)} flagged rows to approved.")

    elif not flagged_for_llm.empty:
        print("⚠️  LLM check skipped (no API key or use_llm=False). Flagged rows unchanged.")

    # Convert to DataFrame
    results_df = pd.DataFrame([asdict(r) for r in results])

    print(f"\n✅ Validation complete. Final counts:")
    print(results_df["status"].value_counts().to_string())

    return results_df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EXAMPLE USAGE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":

    # ── Sample actuals data (your real data comes from your pipeline) ──
    actuals_df = pd.DataFrame({
        "outlet_id":  ["OUT_012"] * 20 + ["OUT_045"] * 20 + ["OUT_023"] * 20,
        "category":   ["Footwear"] * 20 + ["Apparel"] * 20 + ["Equipment"] * 20,
        "week":       [f"2025-W{i:02d}" for i in range(1, 21)] * 3,
        "actual_qty": (
            list(np.random.normal(145, 38, 20).clip(40))   # OUT_012 Footwear
            + list(np.random.normal(200, 55, 20).clip(50)) # OUT_045 Apparel
            + list(np.random.normal(150, 45, 20).clip(30)) # OUT_023 Equipment
        ),
    })

    # ── Sample forecast output (from your LightGBM model) ──
    forecast_df = pd.DataFrame({
        "outlet_id":     ["OUT_012", "OUT_045", "OUT_023", "OUT_067"],
        "category":      ["Footwear", "Apparel", "Equipment", "Footwear"],
        "forecast_week": ["2026-W16"] * 4,
        "forecasted_qty": [168.5, -12.0, 890.0, 0.0],
    })

    # ── Run the pipeline ──
    results = run_validation_pipeline(
        forecast_df=forecast_df,
        actuals_df=actuals_df,
        event_context="Ramadan week 3, no national sale, schools in session",
        openai_api_key=None,   # Set your key here to enable LLM
        use_llm=False,         # Set True when you have an API key
    )

    print("\n" + "=" * 70)
    print(results[["outlet_id", "category", "forecasted_qty", "status", "confidence", "flags"]].to_string())
