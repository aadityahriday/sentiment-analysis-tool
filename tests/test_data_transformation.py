"""
Unit Tests for Data Transformation Component.

Author: Aaditya Hriday
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.components.data_transformation import (
    DataTransformation,
    TextCleaner,
    TransformationConfig,
)


@pytest.fixture
def cleaner():
    """Create a TextCleaner instance."""
    config = TransformationConfig()
    return TextCleaner(config)


@pytest.fixture
def sample_dfs():
    """Create sample train/test DataFrames."""
    train = pd.DataFrame({
        "text": [
            "I love this product! @user123 #amazing",
            "Terrible service! http://bad.com",
            "Just a regular day at work",
            "The food was absolutely wonderful",
            "This is the worst experience ever",
        ] * 10,
        "sentiment": ["positive", "negative", "neutral", "positive", "negative"] * 10,
    })
    test = pd.DataFrame({
        "text": [
            "Great quality overall!",
            "Horrible customer support",
            "Nothing special to report",
        ] * 5,
        "sentiment": ["positive", "negative", "neutral"] * 5,
    })
    return train, test


class TestTextCleaner:
    """Test suite for TextCleaner."""

    def test_clean_url(self, cleaner):
        """Test URL removal."""
        text = "Check this http://example.com awesome"
        result = cleaner.clean_text(text)
        assert "http" not in result

    def test_clean_mention(self, cleaner):
        """Test mention removal."""
        result = cleaner.clean_text("Hello @user123 how are you")
        assert "@user123" not in result

    def test_clean_hashtag(self, cleaner):
        """Test hashtag symbol removal."""
        result = cleaner.clean_text("#amazing product")
        assert "#" not in result
        assert "amazing" in result

    def test_lowercase(self, cleaner):
        """Test lowercasing."""
        result = cleaner.clean_text("THIS IS UPPER CASE")
        assert result == result.lower()

    def test_tokenize(self, cleaner):
        """Test tokenization."""
        tokens = cleaner.tokenize("hello world test")
        assert isinstance(tokens, list)
        assert len(tokens) >= 3

    def test_stopword_removal(self, cleaner):
        """Test stopword removal."""
        tokens = ["this", "is", "a", "great", "product"]
        filtered = cleaner.remove_stopwords_from_tokens(tokens)
        assert "is" not in filtered
        assert "great" in filtered

    def test_lemmatization(self, cleaner):
        """Test lemmatization."""
        tokens = ["running", "better", "cats"]
        result = cleaner.lemmatize_tokens(tokens)
        assert isinstance(result, list)

    def test_full_process(self, cleaner):
        """Test full preprocessing pipeline."""
        text = "I'm LOVING this @company product! #bestever http://link.com"
        result = cleaner.process(text)
        assert isinstance(result, str)
        assert "http" not in result
        assert "@" not in result


class TestDataTransformation:
    """Test suite for DataTransformation."""

    def test_init(self):
        """Test initialization."""
        dt = DataTransformation()
        assert dt.cleaner is not None
        assert dt.vectorizer is None

    def test_preprocess(self, sample_dfs):
        """Test text preprocessing."""
        train, _ = sample_dfs
        dt = DataTransformation()
        processed = dt.preprocess_texts(train, "text")
        assert len(processed) == len(train)
        assert all(isinstance(t, str) for t in processed)

    def test_vectorization(self, sample_dfs):
        """Test TF-IDF vectorization."""
        train, test = sample_dfs
        dt = DataTransformation()
        train_proc = dt.preprocess_texts(train, "text")
        test_proc = dt.preprocess_texts(test, "text")
        dt.fit_vectorizer(train_proc)
        X_train = dt.transform_texts(train_proc)
        X_test = dt.transform_texts(test_proc)
        assert X_train.shape[0] == len(train)
        assert X_test.shape[0] == len(test)
        assert X_train.shape[1] == X_test.shape[1]
