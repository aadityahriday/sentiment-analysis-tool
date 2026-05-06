"""
Production Logging Module
Configures structured, color-coded logging with file rotation.

Author: Aaditya Hriday
"""

import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Optional

import yaml


def _load_log_config() -> dict:
    """Load logging configuration from config.yaml."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "config",
        "config.yaml",
    )
    defaults = {
        "level": "INFO",
        "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        "date_format": "%Y-%m-%d %H:%M:%S",
        "file": "logs/app.log",
        "max_bytes": 10485760,
        "backup_count": 5,
    }
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config.get("logging", defaults)
    except FileNotFoundError:
        return defaults


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Create and configure a production-grade logger instance.

    Args:
        name: Logger name. Defaults to calling module name.

    Returns:
        Configured logging.Logger instance with console and file handlers.
    """
    log_config = _load_log_config()
    logger = logging.getLogger(name or __name__)

    # Prevent duplicate handlers
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, log_config.get("level", "INFO").upper()))
    logger.propagate = False

    # Log format
    formatter = logging.Formatter(
        fmt=log_config.get(
            "format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        ),
        datefmt=log_config.get("date_format", "%Y-%m-%d %H:%M:%S"),
    )

    # Console handler with color support
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.DEBUG)
    logger.addHandler(console_handler)

    # File handler with rotation
    log_file = log_config.get("file", "logs/app.log")
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=log_config.get("max_bytes", 10485760),
        backupCount=log_config.get("backup_count", 5),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)

    return logger


# Module-level logger
logger = get_logger("SentimentAnalysisTool")
