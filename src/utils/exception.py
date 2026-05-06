"""
Custom Exception Handling Module
Provides structured, traceable exceptions for the ML pipeline.

Author: Aaditya Hriday
"""

import sys
import traceback
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger("ExceptionHandler")


class SentimentAnalysisException(Exception):
    """
    Base custom exception for the Sentiment Analysis Tool.

    Captures full traceback context including file name, line number,
    and error message for production debugging.
    """

    def __init__(self, error_message: str, error_detail: Optional[sys] = None) -> None:
        """
        Initialize custom exception with detailed error context.

        Args:
            error_message: Human-readable error description.
            error_detail: sys module reference for traceback extraction.
        """
        super().__init__(error_message)

        if error_detail is not None:
            _, _, exc_tb = error_detail.exc_info()
            if exc_tb is not None:
                self.filename = exc_tb.tb_frame.f_code.co_filename
                self.lineno = exc_tb.tb_lineno
                self.error_message = (
                    f"Error in [{self.filename}] at line [{self.lineno}]: "
                    f"{error_message}"
                )
            else:
                self.filename = "unknown"
                self.lineno = 0
                self.error_message = error_message
        else:
            self.filename = "unknown"
            self.lineno = 0
            self.error_message = error_message

        # Log the exception
        logger.error(self.error_message)

    def __str__(self) -> str:
        return self.error_message

    def __repr__(self) -> str:
        return f"SentimentAnalysisException('{self.error_message}')"


class DataIngestionError(SentimentAnalysisException):
    """Exception raised during data ingestion phase."""
    pass


class DataValidationError(SentimentAnalysisException):
    """Exception raised during data validation phase."""
    pass


class DataTransformationError(SentimentAnalysisException):
    """Exception raised during data transformation phase."""
    pass


class ModelTrainingError(SentimentAnalysisException):
    """Exception raised during model training phase."""
    pass


class ModelEvaluationError(SentimentAnalysisException):
    """Exception raised during model evaluation phase."""
    pass


class InferencePipelineError(SentimentAnalysisException):
    """Exception raised during inference pipeline execution."""
    pass


class ConfigurationError(SentimentAnalysisException):
    """Exception raised for configuration-related issues."""
    pass
