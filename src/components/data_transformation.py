"""
Data Transformation Component
NLP preprocessing: cleaning, tokenization, lemmatization, stopwords, TF-IDF.

Author: Aaditya Hriday
"""

import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.common import (
    PROJECT_ROOT, load_config, save_object, get_artifact_path
)
from src.utils.exception import DataTransformationError
from src.utils.logger import get_logger

logger = get_logger("DataTransformation")

# Download NLTK data
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass


@dataclass
class TransformationConfig:
    """Configuration for text transformation."""
    remove_urls: bool = True
    remove_mentions: bool = True
    remove_hashtag_symbol: bool = True
    remove_special_chars: bool = True
    remove_numbers: bool = False
    lowercase: bool = True
    remove_stopwords: bool = True
    lemmatize: bool = True
    language: str = "english"
    max_features: int = 10000
    ngram_range: Tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    sublinear_tf: bool = True


class TextCleaner:
    """Handles all text cleaning operations."""

    def __init__(self, config: TransformationConfig) -> None:
        self.config = config
        self.lemmatizer = WordNetLemmatizer() if config.lemmatize else None
        try:
            self.stop_words = set(stopwords.words(config.language))
        except Exception:
            self.stop_words = set()

    def clean_text(self, text: str) -> str:
        """Apply all cleaning transformations to a single text."""
        if not isinstance(text, str):
            return ""

        # Lowercase
        if self.config.lowercase:
            text = text.lower()

        # Remove URLs
        if self.config.remove_urls:
            text = re.sub(r"http\S+|www\.\S+", "", text)

        # Remove mentions
        if self.config.remove_mentions:
            text = re.sub(r"@\w+", "", text)

        # Remove hashtag symbol (keep the word)
        if self.config.remove_hashtag_symbol:
            text = re.sub(r"#", "", text)

        # Remove special characters
        if self.config.remove_special_chars:
            text = re.sub(r"[^a-zA-Z\s]", "", text)

        # Remove numbers
        if self.config.remove_numbers:
            text = re.sub(r"\d+", "", text)

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        try:
            return word_tokenize(text)
        except Exception:
            return text.split()

    def remove_stopwords_from_tokens(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from token list."""
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Lemmatize token list."""
        if self.lemmatizer is None:
            return tokens
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def process(self, text: str) -> str:
        """Full preprocessing pipeline for a single text."""
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        if self.config.remove_stopwords:
            tokens = self.remove_stopwords_from_tokens(tokens)
        if self.config.lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        return " ".join(tokens)


class DataTransformation:
    """
    Data Transformation Component.

    Handles text preprocessing and TF-IDF vectorization.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        pre_cfg = self.config.get("preprocessing", {})
        vec_cfg = self.config.get("vectorization", {})

        ngram = vec_cfg.get("ngram_range", [1, 2])
        self.transform_config = TransformationConfig(
            remove_urls=pre_cfg.get("remove_urls", True),
            remove_mentions=pre_cfg.get("remove_mentions", True),
            remove_hashtag_symbol=pre_cfg.get("remove_hashtag_symbol", True),
            remove_special_chars=pre_cfg.get("remove_special_chars", True),
            remove_numbers=pre_cfg.get("remove_numbers", False),
            lowercase=pre_cfg.get("lowercase", True),
            remove_stopwords=pre_cfg.get("remove_stopwords", True),
            lemmatize=pre_cfg.get("lemmatize", True),
            language=pre_cfg.get("language", "english"),
            max_features=vec_cfg.get("max_features", 10000),
            ngram_range=tuple(ngram),
            min_df=vec_cfg.get("min_df", 2),
            max_df=vec_cfg.get("max_df", 0.95),
            sublinear_tf=vec_cfg.get("sublinear_tf", True),
        )

        self.cleaner = TextCleaner(self.transform_config)
        self.vectorizer: Optional[TfidfVectorizer] = None
        logger.info("DataTransformation initialized.")

    def preprocess_texts(self, df: pd.DataFrame, text_col: str) -> pd.Series:
        """Preprocess all texts in the DataFrame."""
        logger.info(f"Preprocessing {len(df)} texts...")
        processed = df[text_col].apply(self.cleaner.process)
        empty_count = (processed.str.strip() == "").sum()
        if empty_count > 0:
            logger.warning(f"{empty_count} texts became empty after processing.")
            processed = processed.replace("", "empty")
        logger.info("Text preprocessing complete.")
        return processed

    def fit_vectorizer(self, texts: pd.Series) -> TfidfVectorizer:
        """Fit TF-IDF vectorizer on training texts."""
        cfg = self.transform_config
        self.vectorizer = TfidfVectorizer(
            max_features=cfg.max_features,
            ngram_range=cfg.ngram_range,
            min_df=cfg.min_df,
            max_df=cfg.max_df,
            sublinear_tf=cfg.sublinear_tf,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\b[a-zA-Z]{2,}\b",
        )
        self.vectorizer.fit(texts)
        n_features = len(self.vectorizer.vocabulary_)
        logger.info(f"TF-IDF vectorizer fitted. Vocabulary size: {n_features}")
        return self.vectorizer

    def transform_texts(self, texts: pd.Series) -> csr_matrix:
        """Transform texts using fitted vectorizer."""
        if self.vectorizer is None:
            raise DataTransformationError("Vectorizer not fitted.", sys)
        return self.vectorizer.transform(texts)

    def save_vectorizer(self) -> str:
        """Save the fitted vectorizer."""
        path = get_artifact_path(self.config, "vectorizer_dir", "tfidf_vectorizer.pkl")
        return save_object(self.vectorizer, path)

    def run(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> Tuple[csr_matrix, csr_matrix, np.ndarray, np.ndarray]:
        """
        Execute complete data transformation pipeline.

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        logger.info("=" * 50)
        logger.info("STAGE 3: DATA TRANSFORMATION")
        logger.info("=" * 50)

        text_col = self.config.get("data", {}).get("text_column", "text")
        target_col = self.config.get("data", {}).get("target_column", "sentiment")

        # Preprocess
        train_processed = self.preprocess_texts(train_df, text_col)
        test_processed = self.preprocess_texts(test_df, text_col)

        # Vectorize
        self.fit_vectorizer(train_processed)
        X_train = self.transform_texts(train_processed)
        X_test = self.transform_texts(test_processed)

        # Labels
        y_train = train_df[target_col].str.lower().str.strip().values
        y_test = test_df[target_col].str.lower().str.strip().values

        # Save vectorizer
        self.save_vectorizer()

        logger.info(
            f"Transformation complete. X_train: {X_train.shape}, X_test: {X_test.shape}"
        )
        logger.info("STAGE 3: DATA TRANSFORMATION - Complete")
        return X_train, X_test, y_train, y_test
