"""
Unit Tests for Model Trainer Component.

Author: Aaditya Hriday
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.components.model_trainer import ModelTrainer, MODEL_REGISTRY


@pytest.fixture
def training_data():
    """Create sample training data."""
    texts = [
        "love amazing great wonderful happy",
        "terrible awful bad horrible worst",
        "normal regular average typical usual",
        "excellent perfect brilliant outstanding",
        "disappointing frustrating annoying poor",
        "standard okay nothing special moderate",
    ] * 50

    labels = [
        "positive", "negative", "neutral",
        "positive", "negative", "neutral",
    ] * 50

    vectorizer = TfidfVectorizer(max_features=100)
    X = vectorizer.fit_transform(texts)
    y = np.array(labels)
    return X, y


class TestModelTrainer:
    """Test suite for ModelTrainer."""

    def test_init(self):
        """Test initialization."""
        trainer = ModelTrainer()
        assert trainer.model_name in MODEL_REGISTRY

    def test_model_registry(self):
        """Test all models are registered."""
        assert "logistic_regression" in MODEL_REGISTRY
        assert "svm" in MODEL_REGISTRY
        assert "random_forest" in MODEL_REGISTRY
        assert "naive_bayes" in MODEL_REGISTRY

    def test_train_single_model(self, training_data):
        """Test training a single model."""
        X, y = training_data
        trainer = ModelTrainer()
        model, params, score = trainer.train_single_model(
            X, y, "logistic_regression"
        )
        assert model is not None
        assert isinstance(score, float)
        assert 0 <= score <= 1

    def test_train_naive_bayes(self, training_data):
        """Test Naive Bayes training."""
        X, y = training_data
        trainer = ModelTrainer()
        model, params, score = trainer.train_single_model(X, y, "naive_bayes")
        assert model is not None

    def test_prediction_output(self, training_data):
        """Test model prediction output."""
        X, y = training_data
        trainer = ModelTrainer()
        model, _, _ = trainer.train_single_model(X, y, "logistic_regression")
        predictions = model.predict(X[:5])
        assert len(predictions) == 5
        assert all(p in ["positive", "negative", "neutral"] for p in predictions)

    def test_unknown_model(self, training_data):
        """Test error for unknown model name."""
        X, y = training_data
        trainer = ModelTrainer()
        with pytest.raises(Exception):
            trainer.train_single_model(X, y, "unknown_model")
