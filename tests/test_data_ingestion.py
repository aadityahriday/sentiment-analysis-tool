"""
Unit Tests for Data Ingestion Component.

Author: Aaditya Hriday
"""

import os
import sys
import tempfile

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.components.data_ingestion import DataIngestion, DataIngestionConfig


@pytest.fixture
def sample_csv(tmp_path):
    """Create a sample CSV file for testing."""
    texts = [f"Sample tweet number {i} about a topic" for i in range(60)]
    sentiments = ["positive", "negative", "neutral"] * 20
    data = {"text": texts, "sentiment": sentiments}
    df = pd.DataFrame(data)
    path = tmp_path / "test_tweets.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def ingestion():
    """Create DataIngestion instance."""
    return DataIngestion()


class TestDataIngestion:
    """Test suite for DataIngestion component."""

    def test_config_loading(self):
        """Test configuration is loaded correctly."""
        config = DataIngestionConfig()
        assert config.text_column == "text"
        assert config.target_column == "sentiment"
        assert 0 < config.test_size < 1

    def test_load_data(self, ingestion, sample_csv):
        """Test data loading from CSV."""
        df = ingestion.load_data(sample_csv)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "text" in df.columns
        assert "sentiment" in df.columns

    def test_validate_columns(self, ingestion, sample_csv):
        """Test column validation."""
        df = ingestion.load_data(sample_csv)
        assert ingestion.validate_columns(df) is True

    def test_validate_columns_missing(self, ingestion):
        """Test column validation fails for missing columns."""
        df = pd.DataFrame({"wrong_col": ["test"]})
        with pytest.raises(Exception):
            ingestion.validate_columns(df)

    def test_handle_missing_values(self, ingestion, sample_csv):
        """Test missing value handling."""
        df = ingestion.load_data(sample_csv)
        df.loc[0, "text"] = None
        cleaned = ingestion.handle_missing_values(df)
        assert cleaned["text"].isnull().sum() == 0

    def test_split_data(self, ingestion, sample_csv):
        """Test train/test splitting."""
        df = ingestion.load_data(sample_csv)
        df = ingestion.handle_missing_values(df)
        train_df, test_df = ingestion.split_data(df)
        assert len(train_df) > 0
        assert len(test_df) > 0
        assert len(train_df) + len(test_df) == len(df)

    def test_full_pipeline(self, ingestion, sample_csv):
        """Test complete ingestion pipeline."""
        train_df, test_df = ingestion.run(sample_csv)
        assert len(train_df) > 0
        assert len(test_df) > 0
