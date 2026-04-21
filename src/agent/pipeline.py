"""
Pipeline Orchestrator
======================
Al-Ikhsan Sports | Multi-Agent Forecast Analysis Pipeline

Chains: Event Context → Agent B (Validator) → Agent C (Explainer) → Agent D (Recommender)

Usage:
    from pipeline import ForecastAnalysisPipeline, PipelineInputs

    pipeline = ForecastAnalysisPipeline(config)
    outputs = pipeline.run(inputs)

    # Access results
    outputs.validated_df
    outputs.explained_df
    outputs.recommended_df
"""

import pandas as pd
import logging
from dataclasses import dataclass
from typing import Optional

from models import PipelineConfig
from llm_client import LLMClient
from event_context_generator import generate_event_context
from agent_b_validator import AgentBValidator
from agent_c_explainer import AgentCExplainer
from agent_d_recommender import AgentDRecommender

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Logging Setup
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pipeline I/O Contracts
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@dataclass
class PipelineInputs:
    """
    All data needed to run the full pipeline.

    Attributes
    ----------
    forecast_df : pd.DataFrame
        LightGBM output. Columns: outlet_id, category, forecast_week, forecasted_qty
    actuals_df : pd.DataFrame
        Historical actuals. Columns: outlet_id, category, week, actual_qty
    shap_df : pd.DataFrame
        SHAP values. Columns: outlet_id, category, base_value, + feature columns
    inventory_df : pd.DataFrame
        Current stock snapshot. Columns: outlet_id, category, on_hand_stock, incoming_stock
    external_features : dict or pd.Series
        External feature values for the forecast week.
        E.g., {"ramadan_week_num": 3, "is_national_sale": 0, ...}
    forecast_week : str
        Target week label, e.g., "2026-W16"
    """
    forecast_df: pd.DataFrame
    actuals_df: pd.DataFrame
    shap_df: pd.DataFrame
    inventory_df: pd.DataFrame
    external_features: dict
    forecast_week: str


@dataclass
class PipelineOutputs:
    """
    All outputs from the pipeline.

    Attributes
    ----------
    event_context : str
        Auto-generated event description.
    validated_df : pd.DataFrame
        Agent B output — validation results per forecast row.
    explained_df : pd.DataFrame
        Agent C output — SHAP narratives per forecast row.
    recommended_df : pd.DataFrame
        Agent D output — order recommendations per forecast row.
    hist_stats_df : pd.DataFrame
        Computed historical stats (cached for downstream use).
    llm_usage : dict
        Token usage and cost summary.
    """
    event_context: str
    validated_df: pd.DataFrame
    explained_df: pd.DataFrame
    recommended_df: pd.DataFrame
    hist_stats_df: pd.DataFrame
    llm_usage: dict


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pipeline Class
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class ForecastAnalysisPipeline:
    """
    Orchestrates the full Agent B → C → D pipeline.

    Usage:
        config = PipelineConfig(openai_api_key="sk-...", llm_model="gpt-4o-mini")
        pipeline = ForecastAnalysisPipeline(config)
        outputs = pipeline.run(inputs)
    """

    def __init__(self, config: PipelineConfig):
        config.validate()
        self.config = config

        # Shared LLM client (single instance, tracks cumulative usage)
        self.llm_client = LLMClient(config) if config.api_key else None

        # Initialize agents
        self.validator = AgentBValidator(config, self.llm_client)
        self.explainer = AgentCExplainer(config, self.llm_client)
        self.recommender = AgentDRecommender(config, self.llm_client)

    def run(self, inputs: PipelineInputs) -> PipelineOutputs:
        """
        Execute the full pipeline.

        Parameters
        ----------
        inputs : PipelineInputs
            All required data.

        Returns
        -------
        PipelineOutputs
            Results from all three agents + metadata.
        """
        logger.info("=" * 60)
        logger.info(f"FORECAST ANALYSIS PIPELINE — {inputs.forecast_week}")
        logger.info(f"Rows: {len(inputs.forecast_df)}")
        logger.info("=" * 60)

        # ── Step 0: Generate Event Context ─────────────────────────
        logger.info("\n[Step 0/3] Generating event context...")
        event_context = generate_event_context(
            feature_row=inputs.external_features,
            forecast_week=inputs.forecast_week,
        )
        logger.info(f"Context: {event_context}")

        # ── Step 1: Agent B — Validate ─────────────────────────────
        logger.info("\n[Step 1/3] Agent B — Validating forecasts...")
        validated_df = self.validator.run(
            forecast_df=inputs.forecast_df,
            actuals_df=inputs.actuals_df,
            event_context=event_context,
        )
        hist_stats_df = self.validator.hist_stats

        # Log validation summary
        status_counts = validated_df["status"].value_counts().to_dict()
        logger.info(f"Validation: {status_counts}")

        # ── Step 2: Agent C — Explain ──────────────────────────────
        logger.info("\n[Step 2/3] Agent C — Generating explanations...")
        explained_df = self.explainer.run(
            validated_df=validated_df,
            shap_df=inputs.shap_df,
            event_context=event_context,
        )

        # ── Step 3: Agent D — Recommend ────────────────────────────
        logger.info("\n[Step 3/3] Agent D — Computing recommendations...")
        recommended_df = self.recommender.run(
            explained_df=explained_df,
            inventory_df=inputs.inventory_df,
            hist_stats_df=hist_stats_df,
            event_context=event_context,
        )

        # ── Summary ────────────────────────────────────────────────
        llm_usage = self.llm_client.get_usage_summary() if self.llm_client else {}
        if llm_usage:
            logger.info(f"\nLLM Usage: {llm_usage}")

        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 60)

        return PipelineOutputs(
            event_context=event_context,
            validated_df=validated_df,
            explained_df=explained_df,
            recommended_df=recommended_df,
            hist_stats_df=hist_stats_df,
            llm_usage=llm_usage,
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Demo / Test
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    import numpy as np

    # ── Config (LLM disabled for demo) ────────────────────────────
    config = PipelineConfig(
        api_version="2024-12-01-preview",
        azure_endpoint="https://tanjj-4934-resource.cognitiveservices.azure.com/",
        api_key="",        # Set to enable LLM agents
        use_llm_validator=False,
        use_llm_explainer=False,
        use_llm_recommender=False,
        verbose=True,
    )

    # ── Sample Data ───────────────────────────────────────────────
    np.random.seed(42)
    outlets = ["OUT_012", "OUT_023", "OUT_045", "OUT_067"]
    categories = ["Footwear", "Equipment", "Apparel", "Footwear"]

    # Actuals (20 weeks of history per outlet-category)
    actuals_rows = []
    means = [145, 150, 200, 62]
    stds = [38, 45, 55, 15]
    for outlet, cat, mu, sigma in zip(outlets, categories, means, stds):
        for w in range(1, 21):
            actuals_rows.append({
                "outlet_id": outlet,
                "category": cat,
                "week": f"2025-W{w:02d}",
                "actual_qty": max(10, np.random.normal(mu, sigma)),
            })
    actuals_df = pd.DataFrame(actuals_rows)

    # Forecasts (model output)
    forecast_df = pd.DataFrame({
        "outlet_id": outlets,
        "category": categories,
        "forecast_week": ["2026-W16"] * 4,
        "forecasted_qty": [168.5, 890.0, -12.0, 0.0],
    })

    # SHAP values (simulated)
    shap_df = pd.DataFrame({
        "outlet_id": outlets,
        "category": categories,
        "base_value": [130.0, 130.0, 180.0, 55.0],
        "ramadan_week_num": [23.4, 5.2, -8.0, 1.1],
        "is_national_sale": [0.0, 0.0, 0.0, 0.0],
        "lag_1w": [8.5, -3.1, 15.2, -4.3],
        "rolling_mean_4w": [12.8, 7.6, -5.4, 2.1],
        "is_epl_season": [5.1, 3.2, 1.8, 0.5],
        "is_monsoon": [-2.3, -1.5, -3.2, -0.8],
        "outlet_avg_demand": [45.6, 20.1, 55.3, 8.2],
    })

    # Inventory snapshot
    inventory_df = pd.DataFrame({
        "outlet_id": outlets,
        "category": categories,
        "on_hand_stock": [89, 45, 120, 30],
        "incoming_stock": [50, 0, 80, 0],
    })

    # External features for the forecast week
    external_features = {
        "ramadan_week_num": 3,
        "is_national_sale": 0,
        "school_reopen_proximity": 5,
        "is_school_holiday": 0,
        "is_epl_season": 1,
        "is_monsoon": 0,
    }

    # ── Run Pipeline ──────────────────────────────────────────────
    pipeline = ForecastAnalysisPipeline(config)

    inputs = PipelineInputs(
        forecast_df=forecast_df,
        actuals_df=actuals_df,
        shap_df=shap_df,
        inventory_df=inventory_df,
        external_features=external_features,
        forecast_week="2026-W16",
    )

    outputs = pipeline.run(inputs)

    # ── Display Results ───────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("VALIDATION RESULTS (Agent B)")
    print("=" * 70)
    print(outputs.validated_df[["outlet_id", "category", "forecasted_qty", "status", "confidence"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("EXPLANATIONS (Agent C)")
    print("=" * 70)
    for _, row in outputs.explained_df.iterrows():
        print(f"\n{row['outlet_id']} | {row['category']}")
        print(f"  Narrative: {row['narrative']}")

    print("\n" + "=" * 70)
    print("RECOMMENDATIONS (Agent D)")
    print("=" * 70)
    rec_cols = ["outlet_id", "category", "forecasted_qty", "on_hand_stock",
                "incoming_stock", "recommended_order_qty", "urgency", "timing"]
    print(outputs.recommended_df[rec_cols].to_string(index=False))

    print("\n\nREASONING:")
    for _, row in outputs.recommended_df.iterrows():
        print(f"\n{row['outlet_id']} | {row['category']}")
        print(f"  {row['reasoning']}")
