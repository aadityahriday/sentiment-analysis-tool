"""
Training Script
CLI entry point for the training pipeline.

Author: Aaditya Hriday
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline.training_pipeline import TrainingPipeline
from src.utils.logger import get_logger

logger = get_logger("TrainScript")


def main() -> None:
    """Run the training pipeline from CLI."""
    parser = argparse.ArgumentParser(description="Train Sentiment Analysis Model")
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to raw data CSV (overrides config)",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Path to config YAML",
    )
    args = parser.parse_args()

    logger.info("Starting training script...")

    config = None
    if args.config_path:
        from src.utils.common import load_config
        config = load_config(args.config_path)

    pipeline = TrainingPipeline(config)
    results = pipeline.run(args.data_path)

    # Print summary
    metrics = results.get("evaluation", {}).get("metrics", {})
    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    print(f"Best Model:      {results.get('training', {}).get('best_model')}")
    print(f"Accuracy:        {metrics.get('accuracy', 'N/A')}")
    print(f"F1 (weighted):   {metrics.get('f1_weighted', 'N/A')}")
    print(f"Precision:       {metrics.get('precision_weighted', 'N/A')}")
    print(f"Recall:          {metrics.get('recall_weighted', 'N/A')}")
    print(f"Time:            {results.get('elapsed_seconds', 'N/A')}s")
    print("=" * 50)


if __name__ == "__main__":
    main()
