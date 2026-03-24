from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.training_pipeline import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run modular demand forecasting pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_training_pipeline(config_path=args.config)

    print("Training pipeline completed.")
    print(f"Train shape: {result['train_shape']}")
    print(f"Test shape: {result['test_shape']}")
    print(f"Forecastable SKUs: {result['forecastable_skus']}")
    print(f"Cutoff date: {result['cutoff_date'].date()}")
    print("\nModel comparison (sorted by MAE):")
    print(result["comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
