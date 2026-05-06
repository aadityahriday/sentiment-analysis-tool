"""
Inference Script
CLI entry point for running predictions.

Author: Aaditya Hriday
"""

import argparse
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline.inference_pipeline import InferencePipeline
from src.utils.logger import get_logger

logger = get_logger("InferenceScript")


def main() -> None:
    """Run inference from CLI."""
    parser = argparse.ArgumentParser(description="Sentiment Analysis Inference")
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single text to analyze",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to text file (one text per line)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path",
    )
    args = parser.parse_args()

    pipeline = InferencePipeline()
    pipeline.load_artifacts()

    results = []

    if args.text:
        result = pipeline.predict(args.text)
        results.append(result)
        print(json.dumps(result, indent=2))

    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        results = pipeline.predict_batch(texts)
        for r in results:
            print(
                f"{r.get('sentiment_label', 'N/A'):>10} | "
                f"{r.get('confidence', 0):.4f} | "
                f"{r.get('input_text', '')[:60]}"
            )

    else:
        # Interactive mode
        print("Sentiment Analysis Tool - Interactive Mode")
        print("Type 'quit' to exit.\n")
        while True:
            text = input("Enter text: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if not text:
                continue
            result = pipeline.predict(text)
            print(
                f"  -> {result['sentiment_label']} {result['emoji']} "
                f"(confidence: {result.get('confidence', 'N/A')})\n"
            )
            results.append(result)

    if args.output and results:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
