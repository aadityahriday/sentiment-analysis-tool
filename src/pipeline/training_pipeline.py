"""
Training Pipeline
Orchestrates the end-to-end training workflow.

Author: Aaditya Hriday
"""

import sys
import time
from typing import Any, Dict, Optional

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluation import ModelEvaluation
from src.utils.common import load_config, save_json, PROJECT_ROOT
from src.utils.exception import SentimentAnalysisException
from src.utils.logger import get_logger

logger = get_logger("TrainingPipeline")


class TrainingPipeline:
    """
    End-to-end training pipeline orchestrator.

    Stages:
    1. Data Ingestion
    2. Data Validation
    3. Data Transformation
    4. Model Training
    5. Model Evaluation
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        logger.info("TrainingPipeline initialized.")

    def run(self, data_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Execute the full training pipeline.

        Args:
            data_path: Optional override path to raw data CSV.

        Returns:
            Dictionary with pipeline results and metrics.
        """
        logger.info("=" * 60)
        logger.info("TRAINING PIPELINE - Starting")
        logger.info("=" * 60)

        start_time = time.time()
        results: Dict[str, Any] = {}

        try:
            # Stage 1: Data Ingestion
            ingestion = DataIngestion(self.config)
            train_df, test_df = ingestion.run(data_path)
            results["ingestion"] = {
                "train_size": len(train_df),
                "test_size": len(test_df),
            }

            # Stage 2: Data Validation
            validation = DataValidation(self.config)
            import pandas as pd
            full_df = pd.concat([train_df, test_df], ignore_index=True)
            is_valid, val_report = validation.run(full_df)
            results["validation"] = val_report

            # Stage 3: Data Transformation
            transformation = DataTransformation(self.config)
            X_train, X_test, y_train, y_test = transformation.run(train_df, test_df)
            results["transformation"] = {
                "X_train_shape": list(X_train.shape),
                "X_test_shape": list(X_test.shape),
                "n_features": X_train.shape[1],
            }

            # Stage 4: Model Training
            trainer = ModelTrainer(self.config)
            best_model, train_results = trainer.run(X_train, y_train)
            results["training"] = {
                "best_model": trainer.model_name,
                "best_cv_f1": trainer.best_score,
                "best_params": trainer.best_params,
            }

            # Stage 5: Model Evaluation
            evaluator = ModelEvaluation(self.config)
            eval_result = evaluator.run(best_model, X_test, y_test)
            results["evaluation"] = eval_result

            elapsed = time.time() - start_time
            results["elapsed_seconds"] = round(elapsed, 2)
            results["status"] = "success"

            # Save pipeline summary
            save_json(
                results,
                PROJECT_ROOT / "artifacts" / "reports" / "pipeline_summary.json",
            )

            logger.info(f"TRAINING PIPELINE - Complete ({elapsed:.1f}s)")
            return results

        except SentimentAnalysisException:
            raise
        except Exception as e:
            raise SentimentAnalysisException(
                f"Training pipeline failed: {e}", sys
            )
