"""
Pydantic Schemas for API request/response validation.

Author: Aaditya Hriday
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TextInput(BaseModel):
    """Single text input for prediction."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Text to analyze for sentiment",
        examples=["I absolutely love this product! Best purchase ever!"],
    )


class BatchTextInput(BaseModel):
    """Batch text input for multiple predictions."""
    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to analyze",
    )


class SentimentResponse(BaseModel):
    """Structured sentiment prediction response."""
    input_text: str
    cleaned_text: str
    sentiment: str
    sentiment_label: str
    emoji: str
    confidence: Optional[float] = None
    class_probabilities: Optional[Dict[str, float]] = None


class BatchSentimentResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[SentimentResponse]
    total: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    model_loaded: bool


class TrainingResponse(BaseModel):
    """Training pipeline response."""
    status: str
    message: str
    metrics: Optional[Dict[str, Any]] = None


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: str
