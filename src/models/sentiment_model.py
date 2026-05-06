"""
Sentiment Model Wrapper
Unified interface for model operations.

Author: Aaditya Hriday
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import BaseEstimator


@dataclass
class SentimentModel:
    """
    Wrapper class for sentiment classification models.
    Provides a unified interface for training, prediction, and metadata.
    """

    name: str
    model: Optional[BaseEstimator] = None
    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    classes: List[str] = field(default_factory=list)
    is_trained: bool = False

    def fit(self, X: Any, y: np.ndarray) -> "SentimentModel":
        """Train the model."""
        if self.model is None:
            raise ValueError("No model instance set.")
        self.model.fit(X, y)
        self.is_trained = True
        if hasattr(self.model, "classes_"):
            self.classes = list(self.model.classes_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict sentiment labels."""
        if not self.is_trained:
            raise ValueError("Model not trained.")
        return self.model.predict(X)

    def predict_proba(self, X: Any) -> Optional[np.ndarray]:
        """Predict class probabilities if supported."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize model metadata."""
        return {
            "name": self.name,
            "params": self.params,
            "metrics": self.metrics,
            "classes": self.classes,
            "is_trained": self.is_trained,
        }
