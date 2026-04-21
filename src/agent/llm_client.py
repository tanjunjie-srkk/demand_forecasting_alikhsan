"""
LLM Client Wrapper
====================
Al-Ikhsan Sports | Multi-Agent Forecast Analysis Pipeline

Centralised LLM call interface with retry logic, batching, and logging.
All agents use this — no direct OpenAI imports in agent modules.
"""

import json
import time
import logging
from openai import AzureOpenAI
from models import PipelineConfig, parse_llm_json

logger = logging.getLogger("pipeline.llm")


class LLMClient:
    """
    Wrapper around OpenAI chat completions with:
    - Automatic retry on transient errors
    - Batch splitting for large payloads
    - Token usage logging
    - Consistent JSON parsing
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.client = AzureOpenAI(
            api_version=config.api_version,
            azure_endpoint=config.azure_endpoint,
            api_key=config.api_key
        )
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

    def call(
        self,
        system_prompt: str,
        user_message: str,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> list[dict]:
        """
        Make a single LLM call and return parsed JSON.

        Parameters
        ----------
        system_prompt : str
            Agent system prompt.
        user_message : str
            Data payload + instructions.
        max_retries : int
            Number of retries on transient failures.
        retry_delay : float
            Base delay between retries (doubles each retry).

        Returns
        -------
        list[dict]
            Parsed JSON response as a list of dicts.
        """
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.llm_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    temperature=self.config.llm_temperature,
                    response_format={"type": "json_object"},
                )

                # Track usage
                usage = response.usage
                if usage:
                    self.total_prompt_tokens += usage.prompt_tokens
                    self.total_completion_tokens += usage.completion_tokens
                self.total_calls += 1

                raw = response.choices[0].message.content
                return parse_llm_json(raw)

            except (RateLimitError, APIConnectionError) as e:
                wait = retry_delay * (2 ** attempt)
                logger.warning(
                    f"Transient error (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"Retrying in {wait:.1f}s..."
                )
                time.sleep(wait)

            except APIError as e:
                logger.error(f"OpenAI API error: {e}")
                raise

            except json.JSONDecodeError as e:
                logger.warning(
                    f"JSON parse failed (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"Retrying with nudge..."
                )
                # Add a nudge to the user message for the retry
                user_message = (
                    user_message + "\n\nIMPORTANT: Your previous response was not valid JSON. "
                    "Return ONLY the JSON array, no markdown fences or explanation."
                )
                time.sleep(retry_delay)

        raise RuntimeError(f"LLM call failed after {max_retries} retries.")

    def call_batched(
        self,
        system_prompt: str,
        user_message_template: str,
        records: list[dict],
        batch_size: int = None,
        extra_context: dict = None,
    ) -> list[dict]:
        """
        Split records into batches, make one LLM call per batch,
        and merge results.

        Parameters
        ----------
        system_prompt : str
            Agent system prompt.
        user_message_template : str
            Template with {records_json} placeholder (and optionally others).
        records : list[dict]
            Data rows to process.
        batch_size : int
            Max rows per LLM call. Defaults to config.batch_size.
        extra_context : dict
            Additional key-value pairs to format into user_message_template.

        Returns
        -------
        list[dict]
            Merged results from all batches.
        """
        batch_size = batch_size or self.config.batch_size
        extra_context = extra_context or {}
        all_results = []

        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (len(records) + batch_size - 1) // batch_size

            if self.config.verbose and total_batches > 1:
                logger.info(f"   Processing batch {batch_num}/{total_batches} ({len(batch)} rows)")

            user_message = user_message_template.format(
                records_json=json.dumps(batch, indent=2, default=str),
                **extra_context,
            )
            batch_results = self.call(system_prompt, user_message)
            all_results.extend(batch_results)

        return all_results

    def get_usage_summary(self) -> dict:
        """Return cumulative token usage and cost estimate."""
        # Pricing as of 2025 for gpt-4o-mini (adjust as needed)
        PRICING = {
            "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
            "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
        }
        rates = PRICING.get(self.config.llm_model, PRICING["gpt-4o-mini"])
        cost = (
            self.total_prompt_tokens * rates["input"]
            + self.total_completion_tokens * rates["output"]
        )
        return {
            "total_calls": self.total_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "estimated_cost_usd": round(cost, 4),
        }
