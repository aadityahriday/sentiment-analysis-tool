"""
Model Trainer Component
Trains and tunes multiple classifiers with GridSearchCV and MLflow tracking.

Author: Aaditya Hriday
"""

import sys
import time
from typing import Any, Dict, Optional, Tuple

import mlflow
import mlflow.sklearn
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.utils.common import (
    PROJECT_ROOT, get_artifact_path, load_config, save_object
)
from src.utils.exception import ModelTrainingError
from src.utils.logger import get_logger

logger = get_logger("ModelTrainer")

MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
    "svm": LinearSVC,
    "random_forest": RandomForestClassifier,
    "naive_bayes": MultinomialNB,
}

DEFAULT_PARAMS = {
    "logistic_regression": {
        "C": [0.1, 1, 10],
        "max_iter": [1000],
        "solver": ["lbfgs"],
        "class_weight": ["balanced"],
    },
    "svm": {"C": [0.1, 1, 10], "class_weight": ["balanced"], "max_iter": [5000]},
    "random_forest": {
        "n_estimators": [100, 200],
        "max_depth": [20, None],
        "class_weight": ["balanced"],
    },
    "naive_bayes": {"alpha": [0.01, 0.1, 0.5, 1.0]},
}


class ModelTrainer:
    """
    Trains multiple models, performs hyperparameter tuning,
    and tracks experiments with MLflow.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        model_cfg = self.config.get("model", {})
        mlflow_cfg = self.config.get("mlflow", {})

        self.model_name = model_cfg.get("name", "logistic_regression")
        self.do_tuning = model_cfg.get("hyperparameter_tuning", True)
        self.cv_folds = model_cfg.get("cv_folds", 5)
        self.scoring = model_cfg.get("scoring", "f1_weighted")
        self.target_f1 = self.config.get("training", {}).get("target_f1_score", 0.87)

        # MLflow setup
        tracking_uri = mlflow_cfg.get("tracking_uri", "mlruns")
        tracking_path = PROJECT_ROOT / tracking_uri
        tracking_path.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(tracking_path.as_uri())
        self.experiment_name = mlflow_cfg.get("experiment_name", "sentiment-analysis")
        mlflow.set_experiment(self.experiment_name)

        self.best_model = None
        self.best_params: Dict[str, Any] = {}
        self.best_score: float = 0.0
        logger.info(f"ModelTrainer initialized. Model: {self.model_name}")

    def _get_model_and_params(self, name: str) -> Tuple[Any, Dict]:
        """Get model class and hyperparameter grid."""
        if name not in MODEL_REGISTRY:
            raise ModelTrainingError(
                f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}", sys
            )
        model_cls = MODEL_REGISTRY[name]
        cfg_params = self.config.get("model", {}).get("models", {}).get(name, {})
        params = cfg_params if cfg_params else DEFAULT_PARAMS.get(name, {})
        return model_cls, params

    def train_single_model(
        self,
        X_train: csr_matrix,
        y_train: np.ndarray,
        model_name: str,
    ) -> Tuple[Any, Dict[str, Any], float]:
        """
        Train a single model with optional hyperparameter tuning.

        Returns:
            (best_estimator, best_params, best_cv_score)
        """
        model_cls, param_grid = self._get_model_and_params(model_name)
        logger.info(f"Training {model_name} with params: {list(param_grid.keys())}")

        start = time.time()

        if self.do_tuning and param_grid:
            grid = GridSearchCV(
                estimator=model_cls(),
                param_grid=param_grid,
                cv=self.cv_folds,
                scoring=self.scoring,
                n_jobs=-1,
                verbose=0,
                refit=True,
            )
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
            best_params = grid.best_params_
            best_score = grid.best_score_
        else:
            model = model_cls()
            model.fit(X_train, y_train)
            best_model = model
            best_params = {}
            best_score = 0.0

        elapsed = time.time() - start
        logger.info(
            f"{model_name}: CV F1={best_score:.4f}, "
            f"Params={best_params}, Time={elapsed:.1f}s"
        )
        return best_model, best_params, best_score

    def train_all_models(
        self, X_train: csr_matrix, y_train: np.ndarray
    ) -> Dict[str, Any]:
        """Train all registered models and find the best."""
        results = {}
        for name in MODEL_REGISTRY:
            try:
                model, params, score = self.train_single_model(X_train, y_train, name)
                results[name] = {"model": model, "params": params, "score": score}
            except Exception as e:
                logger.warning(f"Failed to train {name}: {e}")

        # Select best
        best_name = max(results, key=lambda k: results[k]["score"])
        self.best_model = results[best_name]["model"]
        self.best_params = results[best_name]["params"]
        self.best_score = results[best_name]["score"]
        self.model_name = best_name

        logger.info(f"Best model: {best_name} (CV F1={self.best_score:.4f})")
        return results

    def log_to_mlflow(self, metrics: Dict[str, float]) -> None:
        """Log training results to MLflow."""
        try:
            with mlflow.start_run(run_name=f"train_{self.model_name}"):
                mlflow.log_param("model_name", self.model_name)
                for k, v in self.best_params.items():
                    mlflow.log_param(k, v)
                for k, v in metrics.items():
                    mlflow.log_metric(k, v)
                if self.best_model is not None:
                    mlflow.sklearn.log_model(self.best_model, "model")
            logger.info("MLflow logging complete.")
        except Exception as e:
            logger.warning(f"MLflow logging failed: {e}")

    def save_model(self) -> str:
        """Save the best model to artifacts."""
        path = get_artifact_path(self.config, "model_dir", "best_model.pkl")
        return save_object(self.best_model, path)

    def run(
        self, X_train: csr_matrix, y_train: np.ndarray
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Execute complete model training pipeline.

        Returns:
            (best_model, training_results)
        """
        logger.info("=" * 50)
        logger.info("STAGE 4: MODEL TRAINING")
        logger.info("=" * 50)

        try:
            results = self.train_all_models(X_train, y_train)

            # Log to MLflow
            self.log_to_mlflow({"cv_f1_weighted": self.best_score})

            # Save best model
            self.save_model()

            if self.best_score >= self.target_f1:
                logger.info(
                    f"Target F1 ({self.target_f1}) ACHIEVED: {self.best_score:.4f}"
                )
            else:
                logger.warning(
                    f"Target F1 ({self.target_f1}) NOT met: {self.best_score:.4f}"
                )

            logger.info("STAGE 4: MODEL TRAINING - Complete")
            return self.best_model, results

        except Exception as e:
            raise ModelTrainingError(f"Training failed: {e}", sys)
