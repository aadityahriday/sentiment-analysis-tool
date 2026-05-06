"""
Common Utility Functions
Provides shared helpers for config loading, file I/O, and artifact management.

Author: Aaditya Hriday
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib
import yaml

from src.utils.exception import ConfigurationError, SentimentAnalysisException
from src.utils.logger import get_logger

logger = get_logger("CommonUtils")

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load and return the YAML configuration dictionary.

    Args:
        config_path: Path to config file. Defaults to config/config.yaml.

    Returns:
        Dictionary containing all configuration parameters.

    Raises:
        ConfigurationError: If config file is not found or malformed.
    """
    if config_path is None:
        config_path = str(PROJECT_ROOT / "config" / "config.yaml")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from: {config_path}")
        return config
    except FileNotFoundError:
        raise ConfigurationError(
            f"Configuration file not found: {config_path}", sys
        )
    except yaml.YAMLError as e:
        raise ConfigurationError(
            f"Error parsing config file: {e}", sys
        )


def ensure_directories(config: Dict[str, Any]) -> None:
    """
    Create all required artifact directories from configuration.

    Args:
        config: Configuration dictionary with 'artifacts' section.
    """
    artifacts_config = config.get("artifacts", {})
    dirs_to_create = [
        artifacts_config.get("model_dir", "artifacts/models"),
        artifacts_config.get("vectorizer_dir", "artifacts/vectorizers"),
        artifacts_config.get("reports_dir", "artifacts/reports"),
        artifacts_config.get("plots_dir", "artifacts/plots"),
        artifacts_config.get("logs_dir", "logs"),
        "data/raw",
        "data/processed",
    ]

    for dir_path in dirs_to_create:
        full_path = PROJECT_ROOT / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Directory ensured: {full_path}")


def save_object(obj: Any, file_path: Union[str, Path]) -> str:
    """
    Serialize and save a Python object using joblib.

    Args:
        obj: Python object to serialize.
        file_path: Destination file path.

    Returns:
        Absolute path to the saved file.

    Raises:
        SentimentAnalysisException: If serialization fails.
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, file_path)
        logger.info(f"Object saved: {file_path}")
        return str(file_path.resolve())
    except Exception as e:
        raise SentimentAnalysisException(f"Failed to save object: {e}", sys)


def load_object(file_path: Union[str, Path]) -> Any:
    """
    Deserialize and load a Python object using joblib.

    Args:
        file_path: Path to the serialized object.

    Returns:
        Deserialized Python object.

    Raises:
        SentimentAnalysisException: If deserialization fails.
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Object file not found: {file_path}")
        obj = joblib.load(file_path)
        logger.info(f"Object loaded: {file_path}")
        return obj
    except Exception as e:
        raise SentimentAnalysisException(f"Failed to load object: {e}", sys)


def save_json(data: Dict[str, Any], file_path: Union[str, Path]) -> str:
    """
    Save dictionary as a formatted JSON file.

    Args:
        data: Dictionary to serialize.
        file_path: Destination file path.

    Returns:
        Absolute path to the saved file.
    """
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info(f"JSON saved: {file_path}")
        return str(file_path.resolve())
    except Exception as e:
        raise SentimentAnalysisException(f"Failed to save JSON: {e}", sys)


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load and return a JSON file as a dictionary.

    Args:
        file_path: Path to JSON file.

    Returns:
        Parsed dictionary.
    """
    try:
        file_path = Path(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"JSON loaded: {file_path}")
        return data
    except Exception as e:
        raise SentimentAnalysisException(f"Failed to load JSON: {e}", sys)


def get_artifact_path(config: Dict[str, Any], artifact_type: str, filename: str) -> Path:
    """
    Construct full artifact path from config and type.

    Args:
        config: Configuration dictionary.
        artifact_type: Type key (model_dir, vectorizer_dir, reports_dir, plots_dir).
        filename: Name of the artifact file.

    Returns:
        Full Path object to the artifact.
    """
    artifacts_config = config.get("artifacts", {})
    base_dir = artifacts_config.get(artifact_type, f"artifacts/{artifact_type}")
    return PROJECT_ROOT / base_dir / filename
