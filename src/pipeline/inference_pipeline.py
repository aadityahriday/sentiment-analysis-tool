"""
Inference Pipeline
Loads trained model and vectorizer for real-time prediction.

Author: Aaditya Hriday
"""

import sys
from typing import Any, Dict, List, Optional

import numpy as np

from src.components.data_transformation import TextCleaner, TransformationConfig
from src.utils.common import (
    PROJECT_ROOT, get_artifact_path, load_config, load_object
)
from src.utils.exception import InferencePipelineError
from src.utils.logger import get_logger

logger = get_logger("InferencePipeline")

# Sentiment mapping for structured output
SENTIMENT_LABELS = {
    "positive": {"label": "Positive", "emoji": "😊", "score_range": [0.6, 1.0]},
    "negative": {"label": "Negative", "emoji": "😞", "score_range": [0.0, 0.4]},
    "neutral": {"label": "Neutral", "emoji": "😐", "score_range": [0.4, 0.6]},
}


class InferencePipeline:
    """
    Production inference pipeline for sentiment prediction.

    Loads trained model and vectorizer, preprocesses input text,
    and returns structured JSON predictions.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        self.model = None
        self.vectorizer = None
        self.cleaner = None
        self._initialized = False
        logger.info("InferencePipeline created.")

    def load_artifacts(self) -> None:
        """Load trained model and vectorizer from artifacts."""
        try:
            model_path = get_artifact_path(self.config, "model_dir", "best_model.pkl")
            vec_path = get_artifact_path(
                self.config, "vectorizer_dir", "tfidf_vectorizer.pkl"
            )

            self.model = load_object(model_path)
            self.vectorizer = load_object(vec_path)

            # Setup text cleaner
            pre_cfg = self.config.get("preprocessing", {})
            tc = TransformationConfig(
                remove_urls=pre_cfg.get("remove_urls", True),
                remove_mentions=pre_cfg.get("remove_mentions", True),
                remove_hashtag_symbol=pre_cfg.get("remove_hashtag_symbol", True),
                remove_special_chars=pre_cfg.get("remove_special_chars", True),
                remove_numbers=pre_cfg.get("remove_numbers", False),
                lowercase=pre_cfg.get("lowercase", True),
                remove_stopwords=pre_cfg.get("remove_stopwords", True),
                lemmatize=pre_cfg.get("lemmatize", True),
            )
            self.cleaner = TextCleaner(tc)
            self._initialized = True
            logger.info("Inference artifacts loaded successfully.")

        except Exception as e:
            raise InferencePipelineError(f"Failed to load artifacts: {e}", sys)

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text.

        Args:
            text: Input text string.

        Returns:
            Structured prediction dictionary.
        """
        if not self._initialized:
            self.load_artifacts()

        try:
            # Preprocess
            cleaned = self.cleaner.process(text)

            # Vectorize
            features = self.vectorizer.transform([cleaned])

            # Predict
            prediction = self.model.predict(features)[0]

            # Confidence (if model supports predict_proba)
            confidence = None
            if hasattr(self.model, "predict_proba"):
                proba = self.model.predict_proba(features)[0]
                confidence = round(float(max(proba)), 4)
                class_probabilities = {
                    cls: round(float(p), 4)
                    for cls, p in zip(self.model.classes_, proba)
                }
            else:
                class_probabilities = None

            # Build structured output
            sentiment_info = SENTIMENT_LABELS.get(
                prediction, {"label": prediction.title(), "emoji": "❓"}
            )

            result = {
                "input_text": text,
                "cleaned_text": cleaned,
                "sentiment": prediction,
                "sentiment_label": sentiment_info["label"],
                "emoji": sentiment_info["emoji"],
                "confidence": confidence,
                "class_probabilities": class_probabilities,
            }

            logger.info(f"Prediction: '{text[:50]}...' -> {prediction}")
            return result

        except Exception as e:
            raise InferencePipelineError(f"Prediction failed: {e}", sys)

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Predict sentiment for multiple texts.

        Args:
            texts: List of input text strings.

        Returns:
            List of structured prediction dictionaries.
        """
        if not self._initialized:
            self.load_artifacts()

        results = []
        for text in texts:
            try:
                results.append(self.predict(text))
            except Exception as e:
                results.append({
                    "input_text": text,
                    "sentiment": "error",
                    "error": str(e),
                })
        return results
