"""
Data Ingestion Component
Handles loading, splitting, and persisting raw tweet data.

Author: Aaditya Hriday
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.common import PROJECT_ROOT, ensure_directories, load_config
from src.utils.exception import DataIngestionError
from src.utils.logger import get_logger

logger = get_logger("DataIngestion")


@dataclass
class DataIngestionConfig:
    """Configuration for data ingestion pipeline."""

    raw_data_path: str = "data/raw/tweets.csv"
    processed_data_path: str = "data/processed/processed_tweets.csv"
    train_data_path: str = "data/processed/train.csv"
    test_data_path: str = "data/processed/test.csv"
    text_column: str = "text"
    target_column: str = "sentiment"
    test_size: float = 0.2
    random_state: int = 42

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "DataIngestionConfig":
        """Create instance from configuration dictionary."""
        data_config = config.get("data", {})
        return cls(
            raw_data_path=data_config.get("raw_data_path", cls.raw_data_path),
            processed_data_path=data_config.get(
                "processed_data_path", cls.processed_data_path
            ),
            text_column=data_config.get("text_column", cls.text_column),
            target_column=data_config.get("target_column", cls.target_column),
            test_size=data_config.get("test_size", cls.test_size),
            random_state=data_config.get("random_state", cls.random_state),
        )


class DataIngestion:
    """
    Data Ingestion Component.

    Responsible for:
    - Loading raw CSV data
    - Basic validation of required columns
    - Train/test splitting
    - Persisting split datasets
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize DataIngestion with configuration.

        Args:
            config: Configuration dictionary. Loads from file if None.
        """
        self.config = config or load_config()
        self.ingestion_config = DataIngestionConfig.from_config(self.config)
        ensure_directories(self.config)
        logger.info("DataIngestion component initialized.")

    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load raw tweet data from CSV file.

        Args:
            file_path: Override path to CSV. Uses config default if None.

        Returns:
            Raw DataFrame with tweet data.

        Raises:
            DataIngestionError: If file not found or unreadable.
        """
        try:
            path = file_path or str(
                PROJECT_ROOT / self.ingestion_config.raw_data_path
            )
            logger.info(f"Loading data from: {path}")

            if not os.path.exists(path):
                raise FileNotFoundError(f"Data file not found: {path}")

            df = pd.read_csv(path, encoding="utf-8")
            logger.info(
                f"Data loaded successfully. Shape: {df.shape} | "
                f"Columns: {list(df.columns)}"
            )
            return df

        except FileNotFoundError as e:
            raise DataIngestionError(str(e), sys)
        except Exception as e:
            raise DataIngestionError(
                f"Unexpected error during data loading: {e}", sys
            )

    def validate_columns(self, df: pd.DataFrame) -> bool:
        """
        Verify that required columns exist in the DataFrame.

        Args:
            df: Input DataFrame.

        Returns:
            True if all required columns present.

        Raises:
            DataIngestionError: If required columns are missing.
        """
        required_cols = [
            self.ingestion_config.text_column,
            self.ingestion_config.target_column,
        ]
        missing = [col for col in required_cols if col not in df.columns]

        if missing:
            raise DataIngestionError(
                f"Missing required columns: {missing}. "
                f"Available: {list(df.columns)}",
                sys,
            )

        logger.info("Column validation passed.")
        return True

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.

        Strategy:
        - Drop rows with missing text
        - Fill missing sentiment with 'neutral'
        - Log statistics

        Args:
            df: Input DataFrame.

        Returns:
            Cleaned DataFrame with no critical missing values.
        """
        text_col = self.ingestion_config.text_column
        target_col = self.ingestion_config.target_column

        initial_shape = df.shape[0]

        # Log missing value counts
        missing_counts = df[[text_col, target_col]].isnull().sum()
        if missing_counts.any():
            logger.warning(f"Missing values detected:\n{missing_counts}")

        # Drop rows where text is null (can't classify empty text)
        df = df.dropna(subset=[text_col])

        # Fill missing sentiment labels with 'neutral'
        if df[target_col].isnull().any():
            df[target_col] = df[target_col].fillna("neutral")
            logger.info("Filled missing sentiment labels with 'neutral'.")

        # Remove duplicates
        df = df.drop_duplicates(subset=[text_col], keep="first")

        dropped = initial_shape - df.shape[0]
        logger.info(
            f"Missing value handling complete. "
            f"Dropped {dropped} rows. Final shape: {df.shape}"
        )
        return df.reset_index(drop=True)

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets with stratification.

        Args:
            df: Cleaned DataFrame.

        Returns:
            Tuple of (train_df, test_df).
        """
        try:
            train_df, test_df = train_test_split(
                df,
                test_size=self.ingestion_config.test_size,
                random_state=self.ingestion_config.random_state,
                stratify=df[self.ingestion_config.target_column],
            )

            logger.info(
                f"Data split complete. "
                f"Train: {train_df.shape} | Test: {test_df.shape}"
            )

            # Save splits
            train_path = PROJECT_ROOT / self.ingestion_config.train_data_path
            test_path = PROJECT_ROOT / self.ingestion_config.test_data_path
            train_path.parent.mkdir(parents=True, exist_ok=True)

            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            logger.info(f"Train data saved to: {train_path}")
            logger.info(f"Test data saved to: {test_path}")

            return train_df, test_df

        except Exception as e:
            raise DataIngestionError(f"Error splitting data: {e}", sys)

    def run(self, file_path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Execute the complete data ingestion pipeline.

        Args:
            file_path: Optional override for data file path.

        Returns:
            Tuple of (train_df, test_df).
        """
        logger.info("=" * 60)
        logger.info("STAGE 1: DATA INGESTION - Starting")
        logger.info("=" * 60)

        df = self.load_data(file_path)
        self.validate_columns(df)
        df = self.handle_missing_values(df)
        train_df, test_df = self.split_data(df)

        logger.info("STAGE 1: DATA INGESTION - Complete")
        return train_df, test_df
