"""
Agent D — Order Recommender
==============================
Al-Ikhsan Sports | Multi-Agent Forecast Analysis Pipeline

Converts validated + explained forecasts into order recommendations:
  1. Deterministic order qty calculation (formula-based)
  2. Urgency classification based on stock cover
  3. Timing suggestion based on events and stock position
  4. LLM layer for contextual reasoning and edge-case handling

Interface:
    recommender = AgentDRecommender(config, llm_client)
    results_df = recommender.run(explained_df, inventory_df, hist_stats_df, event_context)
"""

import pandas as pd
import numpy as np
import json
import logging
from typing import Optional
from typing import Any

from models import (
    RecommendationResult, PipelineConfig, results_to_dataframe,
)
from llm_client import LLMClient

logger = logging.getLogger("pipeline.agent_d")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Deterministic Order Calculations
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_monthly_order_quantity(
    explained_df: pd.DataFrame,
    df_on_hand: pd.DataFrame,
    df_incoming: pd.DataFrame,
    df_gti: pd.DataFrame | None = None,
    hist_stats_df: pd.DataFrame | None = None,
    overstocked_threshold: int = 9,
) -> pd.DataFrame:
    """
    Compute monthly order recommendations by aggregating weekly forecasts
    to monthly level before comparing against monthly stock snapshots.
 
    This follows the same logic as the calculation engine's
    compute_order_quantity(), but takes agent pipeline DataFrames as input
    (with agent column names like outlet_id, category, forecast_week, etc.).
 
    Parameters
    ----------
    explained_df : pd.DataFrame
        Output of Agent C (or validated_df from Agent B). Must include:
        - category, forecast_week, forecasted_qty
        - validation_status, narrative (carried from upstream agents)
        - outlet_id (optional — if present, will be used as grouping key)
    df_on_hand : pd.DataFrame
        Monthly on-hand stock. Columns depend on your aggregation:
        - Category-level: [Category, week_start, on_hand_qty]
        - Outlet×Category: [Outlet, Category, week_start, on_hand_qty]
    df_incoming : pd.DataFrame
        Incoming (in-transit) stock. Same key structure as df_on_hand,
        with column 'incoming_qty'.
    df_gti : pd.DataFrame or None
        Good-to-issue stock. Keys + 'order_month' + 'gti_qty'.
        Pass None if not available.
    hist_stats_df : pd.DataFrame or None
        Historical demand stats (from Agent B's compute_historical_stats).
        Used for split-order logic. If None, split logic is skipped.
    safety_stock_pct : float
        Safety stock buffer as a fraction (e.g. 0.10 = 10%).
    moh_target : int
        Target months-on-hand. Orders top up to this level.
    overstocked_threshold : int
        MOH above this = overstock flag.
 
    Returns
    -------
    pd.DataFrame
        Monthly order recommendations with columns:
        - category (+ outlet_id if present)
        - order_month
        - predicted_qty (monthly sum of weekly forecasts)
        - on_hand_qty, incoming_qty, gti_qty
        - net_demand, MOH, order_qty
        - urgency, timing, order_flag
        - split_order, split_details
        - reasoning
    """
 
    # ── Step 0: Detect aggregation level ──────────────────────────
    # Check if we're working at outlet×category or category-only level
    has_outlet = "outlet_id" in explained_df.columns
    if has_outlet:
        agg_keys = ["outlet_id", "category"]
    else:
        agg_keys = ["category"]
 
    # ── Step 1: Parse forecast_week into datetime ─────────────────
    df_fc = explained_df.copy()
 
    # forecast_week might be:
    #   - ISO week string like "2025-W45"
    #   - Date string like "2025-11-03"
    #   - Already datetime
    if df_fc["forecast_week"].dtype == object:
        sample = df_fc["forecast_week"].dropna().iloc[0] if len(df_fc) > 0 else ""
        if "W" in str(sample):
            # ISO week string → datetime (Monday of that week)
            df_fc["forecast_week_dt"] = pd.to_datetime(
                df_fc["forecast_week"].str.replace("W", "") + "-1",
                format="%G-%V-%u",
            )
        else:
            # Date string like "2025-11-03"
            df_fc["forecast_week_dt"] = pd.to_datetime(df_fc["forecast_week"])
    else:
        df_fc["forecast_week_dt"] = pd.to_datetime(df_fc["forecast_week"])
 
    # Add order_month (Period) for monthly grouping
    df_fc["order_month"] = df_fc["forecast_week_dt"].dt.to_period("M")
 
    # ── Step 2: Aggregate weekly forecast → monthly ───────────────
    # Sum forecasted_qty across weeks within each month
    monthly_fc = (
        df_fc
        .groupby(agg_keys + ["order_month"], as_index=False)
        .agg(
            predicted_qty=("forecasted_qty", "sum"),
            n_weeks=("forecast_week", "count"),  # how many weeks in this month
        )
    )
 
    # Also carry forward validation_status per category-month
    # (take the worst status: if any week is rejected, month is rejected)
    status_priority = {"rejected": 0, "flagged": 1, "approved": 2}
    if "validation_status" in df_fc.columns:
        df_fc["_status_rank"] = df_fc["validation_status"].map(status_priority).fillna(1)
        worst_status = (
            df_fc
            .groupby(agg_keys + ["order_month"], as_index=False)
            .agg(_status_rank=("_status_rank", "min"))
        )
        rank_to_status = {v: k for k, v in status_priority.items()}
        worst_status["validation_status"] = worst_status["_status_rank"].map(rank_to_status)
        monthly_fc = monthly_fc.merge(
            worst_status[agg_keys + ["order_month", "validation_status"]],
            on=agg_keys + ["order_month"],
            how="left",
        )
    else:
        monthly_fc["validation_status"] = "approved"
 
    # ── Step 3: Prepare on-hand stock (monthly snapshot) ──────────
    # df_on_hand has columns like [Category, week_start, on_hand_qty]
    # or [Outlet, Category, week_start, on_hand_qty]
    # We need to map to agent column names and get latest snapshot per month.
 
    df_oh = df_on_hand.copy()
 
    # Detect and rename columns to match agent convention
    col_map_oh = {}
    if "Outlet" in df_oh.columns and has_outlet:
        col_map_oh["Outlet"] = "outlet_id"
    if "Category" in df_oh.columns:
        col_map_oh["Category"] = "category"
    df_oh = df_oh.rename(columns=col_map_oh)
 
    # Find the time column (could be 'week_start', 'Week Start', 'week', etc.)
    time_col = None
    for candidate in ["week_start", "Week Start", "week", "forecast_week"]:
        if candidate in df_oh.columns:
            time_col = candidate
            break
    if time_col is None:
        raise ValueError(
            f"Cannot find time column in df_on_hand. "
            f"Available columns: {df_oh.columns.tolist()}"
        )
 
    df_oh[time_col] = pd.to_datetime(df_oh[time_col])
    df_oh["order_month"] = df_oh[time_col].dt.to_period("M")
 
    # Get available agg_keys that exist in df_oh
    oh_agg_keys = [k for k in agg_keys if k in df_oh.columns]
 
    # Sum across any extra dimensions (e.g. Outlet when aggregating to category level)
    # so each row is one category × date before taking the latest snapshot per month.
    df_oh_by_date = (
        df_oh
        .groupby(oh_agg_keys + [time_col, "order_month"], as_index=False)["on_hand_qty"]
        .sum()
    )
    # Take latest snapshot per month (closing stock is a point-in-time value)
    monthly_oh = (
        df_oh_by_date
        .sort_values(time_col)
        .groupby(oh_agg_keys + ["order_month"], as_index=False)["on_hand_qty"]
        .last()
    )
 
    # ── Step 4: Prepare incoming stock (monthly sum) ──────────────
    df_inc = df_incoming.copy()
 
    col_map_inc = {}
    if "Outlet" in df_inc.columns and has_outlet:
        col_map_inc["Outlet"] = "outlet_id"
    if "Category" in df_inc.columns:
        col_map_inc["Category"] = "category"
    df_inc = df_inc.rename(columns=col_map_inc)
 
    # Find time column
    inc_time_col = None
    for candidate in ["week_start", "Week Start", "week", "forecast_week"]:
        if candidate in df_inc.columns:
            inc_time_col = candidate
            break
    if inc_time_col is None:
        raise ValueError(
            f"Cannot find time column in df_incoming. "
            f"Available columns: {df_inc.columns.tolist()}"
        )
 
    df_inc[inc_time_col] = pd.to_datetime(df_inc[inc_time_col])
    df_inc["order_month"] = df_inc[inc_time_col].dt.to_period("M")
 
    inc_agg_keys = [k for k in agg_keys if k in df_inc.columns]
 
    # Sum incoming qty per month (multiple POs can arrive in same month)
    monthly_inc = (
        df_inc
        .groupby(inc_agg_keys + ["order_month"], as_index=False)["incoming_qty"]
        .sum()
    )
 
    # ── Step 5: Prepare GTI stock (already monthly) ───────────────
    if df_gti is not None and not df_gti.empty:
        df_g = df_gti.copy()
        col_map_gti = {}
        if "Outlet" in df_g.columns and has_outlet:
            col_map_gti["Outlet"] = "outlet_id"
        if "Category" in df_g.columns:
            col_map_gti["Category"] = "category"
        df_g = df_g.rename(columns=col_map_gti)
 
        gti_agg_keys = [k for k in agg_keys if k in df_g.columns]
        monthly_gti = (
            df_g
            .groupby(gti_agg_keys + ["order_month"], as_index=False)["gti_qty"]
            .sum()
        )
    else:
        monthly_gti = None
 
    # ── Step 6: Merge everything (forecast is the base) ───────────
    merge_keys = agg_keys + ["order_month"]
 
    # Use only keys that exist in each DataFrame
    oh_merge = [k for k in merge_keys if k in monthly_oh.columns]
    inc_merge = [k for k in merge_keys if k in monthly_inc.columns]
 
    df = monthly_fc.merge(monthly_oh, on=oh_merge, how="left")
    df = df.merge(monthly_inc, on=inc_merge, how="left")
 
    if monthly_gti is not None:
        gti_merge = [k for k in merge_keys if k in monthly_gti.columns]
        df = df.merge(monthly_gti, on=gti_merge, how="left")
        df["gti_qty"] = df["gti_qty"].fillna(0)
    else:
        df["gti_qty"] = 0
 
    # Fill missing stock with 0 (no data = assume empty)
    df["on_hand_qty"] = df["on_hand_qty"].fillna(0)
    df["incoming_qty"] = df["incoming_qty"].fillna(0)
 
    # ── Step 7: Compute order quantity (MOH-based) ────────────────
    # net_demand includes safety stock buffer
    df["net_demand"] = df["predicted_qty"] * (1 + safety_stock_pct)
 
    # MOH = months of stock cover
    # MOH = on_hand / net_demand (how many months can current stock cover?)
    df["MOH"] = np.where(
        df["net_demand"] > 0,
        df["on_hand_qty"] / df["net_demand"],
        np.inf,  # no demand = infinite cover
    )
 
    # Target stock = demand × target months of cover
    df["target_stock"] = (df["net_demand"] * moh_target).round().astype(int)
 
    # Order qty: top up to target, minus what you already have
    df["order_qty"] = (
        df["net_demand"] * moh_target
        - df["on_hand_qty"]
        - df["incoming_qty"]
        - df["gti_qty"]
    ).clip(lower=0).round().astype(int)
 
    # ── Step 8: Order flag ────────────────────────────────────────
    conditions_flag = [
        df["MOH"] < moh_target,
        (df["MOH"] >= moh_target) & (df["MOH"] <= overstocked_threshold),
        df["MOH"] > overstocked_threshold,
    ]
    choices_flag = ["🔴 ORDER", "✅ OK", "⚠️ OVER"]
    df["order_flag"] = np.select(conditions_flag, choices_flag, default="✅ OK")
 
    # ── Step 9: Urgency classification ────────────────────────────
    conditions_urgency = [
        (df["MOH"] < 1) & (df["incoming_qty"] == 0) & (df["gti_qty"] == 0),
        df["MOH"] < 2,
        df["MOH"] < 4,
        df["MOH"] < moh_target,
        (df["MOH"] >= moh_target) & (df["MOH"] <= overstocked_threshold),
        df["MOH"] > overstocked_threshold,
    ]
    choices_urgency = ["critical", "high", "medium", "low", "healthy", "overstock"]
    df["urgency"] = np.select(conditions_urgency, choices_urgency, default="low")
 
    # ── Step 10: Timing suggestion ────────────────────────────────
    conditions_timing = [
        df["order_qty"] == 0,
        df["urgency"].isin(["healthy", "overstock"]),
        df["urgency"].isin(["critical", "high"]),
    ]
    choices_timing = ["no_order", "no_order", "order_now"]
    df["timing"] = np.select(conditions_timing, choices_timing, default="order_this_cycle")
 
    # ── Step 11: Split order logic ────────────────────────────────
    df["split_order"] = False
    df["split_details"] = None
 
    if hist_stats_df is not None:
        # Rename hist_stats columns to match agent convention if needed
        hs = hist_stats_df.copy()
        col_map_hs = {}
        if "Outlet" in hs.columns and has_outlet:
            col_map_hs["Outlet"] = "outlet_id"
        if "Category" in hs.columns:
            col_map_hs["Category"] = "category"
        hs = hs.rename(columns=col_map_hs)
 
        # Get the hist_mean column
        hist_mean_col = "hist_mean" if "hist_mean" in hs.columns else None
        if hist_mean_col is None:
            for candidate in ["mean", "avg_qty", "historical_mean"]:
                if candidate in hs.columns:
                    hist_mean_col = candidate
                    break
 
        if hist_mean_col is not None:
            hs_keys = [k for k in agg_keys if k in hs.columns]
            df = df.merge(
                hs[hs_keys + [hist_mean_col]].rename(columns={hist_mean_col: "hist_mean"}),
                on=hs_keys,
                how="left",
            )
 
            # If order qty > 2x historical monthly mean, suggest split
            # Convert weekly hist_mean to approximate monthly (× 4.33)
            df["hist_mean_monthly"] = df["hist_mean"] * 4.33
 
            df["split_order"] = (
                df["hist_mean_monthly"].notna()
                & (df["hist_mean_monthly"] > 0)
                & (df["order_qty"] > 2 * df["hist_mean_monthly"])
            )
 
            df["split_details"] = df.apply(
                lambda r: (
                    f"Split into 2 deliveries of ~{int(r['order_qty'] / 2)} units, "
                    f"1 month apart"
                )
                if r["split_order"] else None,
                axis=1,
            )
 
            # Clean up temp column
            df = df.drop(columns=["hist_mean_monthly"], errors="ignore")
 
    # ── Step 12: Override rejected forecasts ──────────────────────
    rejected_mask = df["validation_status"] == "rejected"
    df.loc[rejected_mask, "order_qty"] = 0
    df.loc[rejected_mask, "timing"] = "no_order"
    df.loc[rejected_mask, "urgency"] = "low"
    df.loc[rejected_mask, "order_flag"] = "✅ OK"
 
 
    # ── Step 14: Clean up and return ──────────────────────────────
    output_cols = agg_keys + [
        "order_month", "n_weeks", "predicted_qty", "net_demand",
        "on_hand_qty", "incoming_qty", "gti_qty",
        "MOH", "target_stock", "order_qty",
        "order_flag", "urgency", "timing",
        "split_order", "split_details",
        "validation_status", "reasoning",
    ]
    # Keep only columns that exist
    output_cols = [c for c in output_cols if c in df.columns]
 
    return df

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LLM Prompt
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SYSTEM_PROMPT = """You are an inventory replenishment recommendation agent for Al-Ikhsan Sports, a Malaysian sports retail chain with ~80 outlets.

You receive pre-calculated order recommendations with deterministic order quantities, urgency levels, and timing suggestions. Your job is to add contextual reasoning and refine the timing based on business events.

INSTRUCTIONS:
1. For each row, write a 2-3 sentence reasoning that a planner can act on.
2. If an event (Ramadan peak, national sale, school reopen) is imminent (within 3 weeks), override timing to "order_now" regardless of stock cover.
3. If validation_status is "flagged", add a caution note recommending human review before ordering.
4. If validation_status is "rejected", explain why the forecast is unreliable.
5. Keep reasoning actionable — planners need to know WHAT to do, not just WHY.

RESPONSE FORMAT:
Return ONLY valid JSON. No markdown, no preamble.
[
  {
    "outlet_id": "str",
    "category": "str",
    "timing": "order_now"|"order_this_cycle"|"defer_1_week"|"no_order",
    "reasoning": "2-3 sentence actionable explanation"
  }
]""".strip()

USER_MSG_TEMPLATE = """Generate contextual recommendations for these order calculations.

ORDER DATA:
{records_json}

EVENT CONTEXT:
{event_context}

Return recommendations as JSON."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent D Class
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class AgentDRecommender:
    """
    Order recommendation agent.

    Usage:
        recommender = AgentDRecommender(config, llm_client)
        results_df = recommender.run(explained_df, inventory_df, hist_stats_df, event_context)
    """

    def __init__(self, config: PipelineConfig, llm_client: Optional[LLMClient] = None):
        self.config = config
        self.llm_client = llm_client

    def run(
        self,
        explained_df: pd.DataFrame,
        inventory_df: pd.DataFrame,
        hist_stats_df: pd.DataFrame = None,
        event_context: str = "",
    ) -> pd.DataFrame:
        """
        Full recommendation pipeline.

        Parameters
        ----------
        explained_df : pd.DataFrame
            Output of AgentCExplainer.run().
        inventory_df : pd.DataFrame
            Columns: outlet_id, category, on_hand_stock, incoming_stock
        hist_stats_df : pd.DataFrame
            Output of compute_historical_stats() (for split-order logic).
        event_context : str
            Auto-generated from event_context_generator.

        Returns
        -------
        pd.DataFrame with columns from RecommendationResult
        """
        # Step 1: Deterministic order calculations
        logger.info("Computing order quantities...")
        calc_df = compute_order_quantities(explained_df, inventory_df, hist_stats_df)
        logger.info(
            f"Orders computed: "
            f"{(calc_df['recommended_order_qty'] > 0).sum()} need ordering, "
            f"{(calc_df['recommended_order_qty'] == 0).sum()} no order needed."
        )

        # Step 2: LLM contextual reasoning
        if self.config.use_llm_recommender and self.llm_client:
            logger.info("Sending to LLM for contextual reasoning...")

            # Build payload for LLM — only actionable rows + context
            llm_cols = [
                "outlet_id", "category", "forecast_week", "forecasted_qty",
                "on_hand_stock", "incoming_stock", "recommended_order_qty",
                "urgency", "timing", "stock_cover_weeks",
                "validation_status", "narrative", "split_order", "split_details",
            ]
            available_cols = [c for c in llm_cols if c in calc_df.columns]
            payload = calc_df[available_cols].to_dict(orient="records")

            # Clean up NaN for JSON serialization
            for record in payload:
                for k, v in record.items():
                    if isinstance(v, float) and (pd.isna(v) or np.isinf(v)):
                        record[k] = None

            llm_results = self.llm_client.call_batched(
                system_prompt=SYSTEM_PROMPT,
                user_message_template=USER_MSG_TEMPLATE,
                records=payload,
                extra_context={"event_context": event_context},
            )

            llm_lookup = {(r["outlet_id"], r["category"]): r for r in llm_results}
        else:
            logger.info("LLM recommender disabled — using deterministic reasoning.")
            llm_lookup = {}

        # Step 3: Assemble final results
        results: list[RecommendationResult] = []

        for _, row in calc_df.iterrows():
            key = (row["outlet_id"], row["category"])
            llm_rec = llm_lookup.get(key, {})

            # LLM can override timing (e.g., event-driven urgency)
            timing = llm_rec.get("timing", row["timing"])

            # Build reasoning
            if llm_rec.get("reasoning"):
                reasoning = llm_rec["reasoning"]
            else:
                reasoning = self._build_fallback_reasoning(row)

            results.append(RecommendationResult(
                outlet_id=row["outlet_id"],
                category=row["category"],
                forecast_week=row.get("forecast_week", ""),
                forecasted_qty=float(row["forecasted_qty"]),
                on_hand_stock=float(row["on_hand_stock"]),
                incoming_stock=float(row["incoming_stock"]),
                recommended_order_qty=int(row["recommended_order_qty"]),
                urgency=row["urgency"],
                timing=timing,
                split_order=bool(row["split_order"]),
                split_details=row["split_details"] if row["split_order"] else None,
                reasoning=reasoning,
                validation_status=row["validation_status"],
                narrative=row.get("narrative", ""),
            ))

        logger.info(f"Recommendations generated for {len(results)} rows.")

        results_df = results_to_dataframe(results)

        # Log summary
        if self.config.verbose:
            self._log_summary(results_df)

        return results_df

    @staticmethod
    def _build_fallback_reasoning(row: pd.Series) -> str:
        """Deterministic fallback reasoning when LLM is disabled."""
        if row["validation_status"] == "rejected":
            return (
                f"Forecast was rejected by validation (unreliable). "
                f"No order recommended. Review the model output before acting."
            )

        if row["recommended_order_qty"] == 0:
            return (
                f"Current stock ({row['on_hand_stock']:.0f} on-hand + "
                f"{row['incoming_stock']:.0f} incoming) covers forecasted demand "
                f"of {row['forecasted_qty']:.0f}. No order needed this cycle."
            )

        cover = row.get("stock_cover_weeks", 0)
        if cover == np.inf:
            cover_str = "infinite"
        else:
            cover_str = f"{cover:.1f} weeks"

        reasoning = (
            f"Order {row['recommended_order_qty']:.0f} units. "
            f"Current stock cover: {cover_str}. "
            f"Urgency: {row['urgency']}."
        )

        if row.get("split_order"):
            reasoning += f" {row['split_details']}."

        if row["validation_status"] == "flagged":
            reasoning += " Note: Forecast was flagged — recommend human review before ordering."

        return reasoning

    @staticmethod
    def _log_summary(results_df: pd.DataFrame):
        """Log a summary of recommendations."""
        total = len(results_df)
        ordering = (results_df["recommended_order_qty"] > 0).sum()
        total_units = results_df["recommended_order_qty"].sum()

        urgency_counts = results_df["urgency"].value_counts().to_dict()
        timing_counts = results_df["timing"].value_counts().to_dict()

        logger.info(f"\n{'='*50}")
        logger.info(f"RECOMMENDATION SUMMARY")
        logger.info(f"{'='*50}")
        logger.info(f"Total rows: {total}")
        logger.info(f"Rows needing orders: {ordering}")
        logger.info(f"Total units to order: {total_units}")
        logger.info(f"Urgency: {urgency_counts}")
        logger.info(f"Timing: {timing_counts}")
        logger.info(f"Split orders: {results_df['split_order'].sum()}")
