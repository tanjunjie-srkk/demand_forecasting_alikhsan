"""
Shared Data Models & Types
===========================
Al-Ikhsan Sports | Multi-Agent Forecast Analysis Pipeline

Single source of truth for all data contracts between agents.
Every agent imports from here — no schema duplication.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Literal
import pandas as pd
import json


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Enums / Literal Types
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ValidationStatus = Literal["approved", "flagged", "rejected"]
Confidence = Literal["high", "medium", "low"]
Urgency = Literal["critical", "high", "medium", "low"]
Timing = Literal["order_now", "order_this_cycle", "defer_1_week", "no_order"]
Direction = Literal["up", "down"]
CheckTier = Literal["hard_rule", "statistical", "contextual_llm"]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent B Output: Validation Result
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class ValidationResult:
    """Output of Agent B (Validator) for a single forecast row."""
    group_key: dict  # e.g. {"outlet_id": "O1", "category": "Footwear"} or any grain
    forecast_week: str
    forecasted_qty: Optional[float]
    status: ValidationStatus
    confidence: Confidence
    flags: list[str] = field(default_factory=list)
    flag_reasons: list[str] = field(default_factory=list)
    check_tier: CheckTier = "statistical"

    def to_dict(self) -> dict:
        d = asdict(self)
        # Flatten group_key into top-level columns (preserves backwards-compatible DataFrame shape)
        d.update(d.pop("group_key"))
        return d


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent C Output: Explanation Result
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class FeatureExplanation:
    """A single SHAP feature explanation within an ExplanationResult."""
    feature_name: str
    feature_label: str
    shap_value: float
    direction: Direction
    description: str


@dataclass
class ExplanationResult:
    """Output of Agent C (Explainer) for a single forecast row."""
    group_key: dict  # e.g. {"outlet_id": "O1", "category": "Footwear"} or any grain
    forecast_week: str
    forecasted_qty: float
    validation_status: ValidationStatus
    top_features: list[FeatureExplanation] = field(default_factory=list)
    narrative: str = ""
    flag_commentary: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        # Flatten group_key into top-level columns (preserves backwards-compatible DataFrame shape)
        d.update(d.pop("group_key"))
        return d


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent D Output: Recommendation Result
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class RecommendationResult:
    """Output of Agent D (Recommender) for a single forecast row."""
    outlet_id: str
    category: str
    forecast_week: str
    forecasted_qty: float
    on_hand_stock: float
    incoming_stock: float
    recommended_order_qty: int
    urgency: Urgency
    timing: Timing
    split_order: bool = False
    split_details: Optional[str] = None
    reasoning: str = ""
    validation_status: ValidationStatus = "approved"
    narrative: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pipeline Config
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class PipelineConfig:
    """Central configuration for the entire pipeline."""
    api_version: str = ""
    azure_endpoint: str = ""
    api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    use_llm_validator: bool = True
    use_llm_explainer: bool = True
    use_llm_recommender: bool = True
    shap_top_n: int = 7          # Top N SHAP features to send to LLM
    batch_size: int = 20         # Max rows per LLM call
    lead_time_weeks: int = 8     # ~60 days, for incoming stock window
    verbose: bool = True

    def validate(self):
        """Check that required fields are set."""
        if any([self.use_llm_validator, self.use_llm_explainer, self.use_llm_recommender]):
            if not self.api_version or not self.azure_endpoint or not self.api_key:
                raise ValueError(
                    "API version, Azure endpoint, and API key are required when any LLM agent is enabled. "
                    "Set use_llm_*=False to run in deterministic-only mode."
                )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Utility: Safe JSON Parser for LLM Responses
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def parse_llm_json(raw_content: str) -> list[dict]:
    """
    Parse LLM response into a list of dicts.
    Handles OpenAI JSON mode wrapping (object with single key containing array).
    """
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        # Try stripping markdown fences
        cleaned = raw_content.strip().removeprefix("```json").removesuffix("```").strip()
        parsed = json.loads(cleaned)

    # OpenAI JSON mode often wraps arrays in {"results": [...]}
    if isinstance(parsed, dict):
        # Find the first list value
        for v in parsed.values():
            if isinstance(v, list):
                return v
        # If no list found, return as single-item list
        return [parsed]
    elif isinstance(parsed, list):
        return parsed
    else:
        raise ValueError(f"Unexpected LLM response type: {type(parsed)}")


def results_to_dataframe(results: list) -> pd.DataFrame:
    """Convert a list of dataclass results to a DataFrame."""
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([r.to_dict() if hasattr(r, "to_dict") else asdict(r) for r in results])
