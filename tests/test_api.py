"""
Unit Tests for API Endpoints.

Author: Aaditya Hriday
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.api.app import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


class TestAPI:
    """Test suite for FastAPI endpoints."""

    def test_root(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "Sentiment Analysis" in data["message"]

    def test_health(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"

    def test_docs_accessible(self, client):
        """Test Swagger docs are accessible."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_predict_no_model(self, client):
        """Test prediction returns error when model not loaded."""
        response = client.post(
            "/predict",
            json={"text": "I love this product!"},
        )
        # Should return 503 if model not loaded
        assert response.status_code in [200, 503]

    def test_predict_empty_text(self, client):
        """Test prediction with empty text."""
        response = client.post("/predict", json={"text": ""})
        assert response.status_code == 422  # Validation error

    def test_batch_predict_structure(self, client):
        """Test batch prediction endpoint exists."""
        response = client.post(
            "/predict/batch",
            json={"texts": ["Hello world"]},
        )
        assert response.status_code in [200, 503]

    def test_process_time_header(self, client):
        """Test X-Process-Time header is present."""
        response = client.get("/")
        assert "x-process-time" in response.headers
