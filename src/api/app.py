"""
FastAPI Application
Production REST API for sentiment analysis.

Author: Aaditya Hriday
"""

import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.schemas import (
    BatchSentimentResponse,
    BatchTextInput,
    ErrorResponse,
    HealthResponse,
    SentimentResponse,
    TextInput,
    TrainingResponse,
)
from src.pipeline.inference_pipeline import InferencePipeline
from src.pipeline.training_pipeline import TrainingPipeline
from src.utils.common import load_config
from src.utils.logger import get_logger

logger = get_logger("API")

# Global inference pipeline
inference_pipeline: InferencePipeline = None  # type: ignore


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load model on startup."""
    global inference_pipeline
    try:
        config = load_config()
        inference_pipeline = InferencePipeline(config)
        inference_pipeline.load_artifacts()
        logger.info("Model loaded successfully on startup.")
    except Exception as e:
        logger.warning(f"Model not loaded on startup: {e}")
        inference_pipeline = InferencePipeline()
    yield
    logger.info("Application shutting down.")


app = FastAPI(
    title="Sentiment Analysis API",
    description=(
        "Production-grade NLP Sentiment Analysis REST API. "
        "Classifies text into Positive, Negative, or Neutral sentiment. "
        "Built by Aaditya Hriday."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add processing time to response headers."""
    start = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time"] = str(round(time.time() - start, 4))
    return response


@app.get("/", tags=["Root"])
async def root() -> Dict[str, str]:
    """Root endpoint."""
    return {
        "message": "Sentiment Analysis API",
        "version": "1.0.0",
        "author": "Aaditya Hriday",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Check API health and model status."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model_loaded=inference_pipeline is not None
        and inference_pipeline._initialized,
    )


@app.post(
    "/predict",
    response_model=SentimentResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Prediction"],
)
async def predict_sentiment(payload: TextInput) -> SentimentResponse:
    """
    Predict sentiment for a single text input.

    Returns structured JSON with sentiment label, confidence,
    and class probabilities.
    """
    try:
        if not inference_pipeline or not inference_pipeline._initialized:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Run /train first.",
            )
        result = inference_pipeline.predict(payload.text)
        return SentimentResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/predict/batch",
    response_model=BatchSentimentResponse,
    tags=["Prediction"],
)
async def predict_batch(payload: BatchTextInput) -> BatchSentimentResponse:
    """Predict sentiment for multiple texts."""
    try:
        if not inference_pipeline or not inference_pipeline._initialized:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Run /train first.",
            )
        results = inference_pipeline.predict_batch(payload.texts)
        predictions = [SentimentResponse(**r) for r in results if "error" not in r]
        return BatchSentimentResponse(
            predictions=predictions, total=len(predictions)
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/train",
    response_model=TrainingResponse,
    tags=["Training"],
)
async def train_model() -> TrainingResponse:
    """Trigger model training pipeline."""
    global inference_pipeline
    try:
        pipeline = TrainingPipeline()
        results = pipeline.run()

        # Reload inference pipeline
        inference_pipeline = InferencePipeline()
        inference_pipeline.load_artifacts()

        metrics = results.get("evaluation", {}).get("metrics", {})
        return TrainingResponse(
            status="success",
            message="Model trained successfully.",
            metrics=metrics,
        )
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
