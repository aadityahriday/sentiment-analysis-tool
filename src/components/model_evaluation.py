"""
Model Evaluation Component
Generates classification metrics, confusion matrix, and evaluation reports.

Author: Aaditya Hriday
"""

import sys
from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils.common import PROJECT_ROOT, get_artifact_path, load_config, save_json
from src.utils.exception import ModelEvaluationError
from src.utils.logger import get_logger

logger = get_logger("ModelEvaluation")


class ModelEvaluation:
    """
    Evaluates trained model on test data and generates detailed reports.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        self.target_f1 = self.config.get("training", {}).get("target_f1_score", 0.87)
        logger.info("ModelEvaluation initialized.")

    def evaluate(
        self, model: Any, X_test: Any, y_test: np.ndarray
    ) -> Dict[str, Any]:
        """
        Run full evaluation suite.

        Returns:
            Dictionary with all metrics and reports.
        """
        try:
            y_pred = model.predict(X_test)
        except Exception as e:
            raise ModelEvaluationError(f"Prediction failed: {e}", sys)

        labels = sorted(list(set(y_test)))

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_weighted": round(
                float(f1_score(y_test, y_pred, average="weighted")), 4
            ),
            "f1_macro": round(
                float(f1_score(y_test, y_pred, average="macro")), 4
            ),
            "precision_weighted": round(
                float(precision_score(y_test, y_pred, average="weighted")), 4
            ),
            "recall_weighted": round(
                float(recall_score(y_test, y_pred, average="weighted")), 4
            ),
        }

        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=labels)

        result = {
            "metrics": metrics,
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "labels": labels,
            "target_f1_met": metrics["f1_weighted"] >= self.target_f1,
            "n_test_samples": len(y_test),
        }

        return result

    def save_report(self, result: Dict[str, Any]) -> str:
        """Save evaluation report as JSON."""
        path = get_artifact_path(self.config, "reports_dir", "evaluation_report.json")
        return save_json(result, path)

    def run(
        self, model: Any, X_test: Any, y_test: np.ndarray
    ) -> Dict[str, Any]:
        """Execute complete evaluation pipeline."""
        logger.info("=" * 50)
        logger.info("STAGE 5: MODEL EVALUATION")
        logger.info("=" * 50)

        result = self.evaluate(model, X_test, y_test)
        self.save_report(result)

        m = result["metrics"]
        logger.info(f"Accuracy:  {m['accuracy']}")
        logger.info(f"F1 (weighted): {m['f1_weighted']}")
        logger.info(f"Precision: {m['precision_weighted']}")
        logger.info(f"Recall:    {m['recall_weighted']}")

        status = "ACHIEVED" if result["target_f1_met"] else "NOT MET"
        logger.info(f"Target F1 ({self.target_f1}): {status}")
        logger.info("STAGE 5: MODEL EVALUATION - Complete")

        return result
