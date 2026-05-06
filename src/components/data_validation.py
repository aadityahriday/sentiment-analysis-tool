"""
Data Validation Component
Validates data quality, schema, and distribution before transformation.

Author: Aaditya Hriday
"""

import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.common import PROJECT_ROOT, load_config, save_json
from src.utils.exception import DataValidationError
from src.utils.logger import get_logger

logger = get_logger("DataValidation")


@dataclass
class DataValidationConfig:
    """Configuration for data validation."""
    text_column: str = "text"
    target_column: str = "sentiment"
    min_samples: int = 1000
    min_text_length: int = 3
    max_text_length: int = 512
    expected_labels: Tuple[str, ...] = ("positive", "negative", "neutral")
    max_class_imbalance_ratio: float = 5.0
    report_path: str = "artifacts/reports/validation_report.json"


class DataValidation:
    """
    Performs comprehensive data quality checks including schema validation,
    sample size, text quality, and label distribution analysis.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        data_cfg = self.config.get("data", {})
        pre_cfg = self.config.get("preprocessing", {})
        self.vc = DataValidationConfig(
            text_column=data_cfg.get("text_column", "text"),
            target_column=data_cfg.get("target_column", "sentiment"),
            min_samples=data_cfg.get("min_samples", 1000),
            min_text_length=pre_cfg.get("min_text_length", 3),
            max_text_length=pre_cfg.get("max_text_length", 512),
        )
        self.results: Dict[str, Any] = {}
        logger.info("DataValidation initialized.")

    def validate_schema(self, df: pd.DataFrame) -> bool:
        for col in [self.vc.text_column, self.vc.target_column]:
            if col not in df.columns:
                raise DataValidationError(f"Column '{col}' not found.", sys)
        self.results["schema_valid"] = True
        logger.info("Schema validation passed.")
        return True

    def validate_sample_size(self, df: pd.DataFrame) -> bool:
        n = len(df)
        ok = n >= self.vc.min_samples
        self.results["sample_size_valid"] = ok
        self.results["n_samples"] = n
        if not ok:
            logger.warning(f"Sample size {n} < minimum {self.vc.min_samples}.")
        else:
            logger.info(f"Sample size OK: {n}")
        return ok

    def validate_text_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        lens = df[self.vc.text_column].str.len()
        m = {
            "mean_length": float(lens.mean()),
            "median_length": float(lens.median()),
            "min_length": int(lens.min()),
            "max_length": int(lens.max()),
            "too_short": int((lens < self.vc.min_text_length).sum()),
            "empty": int((df[self.vc.text_column].str.strip() == "").sum()),
        }
        self.results["text_quality"] = m
        logger.info(f"Text quality: mean_len={m['mean_length']:.1f}")
        return m

    def validate_label_distribution(self, df: pd.DataFrame) -> Dict[str, Any]:
        col = self.vc.target_column
        df[col] = df[col].str.lower().str.strip()
        vc = df[col].value_counts()
        dist = vc.to_dict()
        ratio = float(vc.max() / vc.min()) if len(vc) > 1 else 1.0
        m = {
            "labels": list(dist.keys()),
            "distribution": dist,
            "imbalance_ratio": round(ratio, 2),
            "is_balanced": ratio <= self.vc.max_class_imbalance_ratio,
        }
        self.results["label_distribution"] = m
        logger.info(f"Labels: {dist}")
        return m

    def run(self, df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
        logger.info("=" * 50)
        logger.info("STAGE 2: DATA VALIDATION")
        logger.info("=" * 50)
        self.validate_schema(df)
        self.validate_sample_size(df)
        self.validate_text_quality(df)
        self.validate_label_distribution(df)
        report = {
            "status": all(v for k, v in self.results.items() if k.endswith("_valid")),
            "results": self.results,
        }
        save_json(report, PROJECT_ROOT / self.vc.report_path)
        logger.info("STAGE 2: DATA VALIDATION - Complete")
        return report["status"], report
