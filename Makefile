# ============================================
# Sentiment Analysis Tool - Makefile
# Author: Aaditya Hriday
# ============================================

.PHONY: help install setup generate-data train test lint api docker-build docker-run clean

PYTHON = python
PIP = pip
UVICORN = uvicorn

help: ## Show this help message
	@echo.
	@echo Sentiment Analysis Tool - Available Commands:
	@echo ================================================
	@echo   make install         Install dependencies
	@echo   make setup           Full project setup
	@echo   make generate-data   Generate synthetic dataset
	@echo   make train           Train the model
	@echo   make test            Run unit tests
	@echo   make lint            Run code quality checks
	@echo   make api             Start FastAPI server
	@echo   make docker-build    Build Docker image
	@echo   make docker-run      Run Docker container
	@echo   make clean           Clean artifacts
	@echo   make all             Full pipeline
	@echo.

install: ## Install dependencies
	$(PIP) install -r requirements.txt

setup: install ## Full project setup
	$(PYTHON) -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
	@if not exist data\raw mkdir data\raw
	@if not exist data\processed mkdir data\processed
	@if not exist artifacts\models mkdir artifacts\models
	@if not exist artifacts\vectorizers mkdir artifacts\vectorizers
	@if not exist artifacts\reports mkdir artifacts\reports
	@if not exist artifacts\plots mkdir artifacts\plots
	@if not exist logs mkdir logs

generate-data: ## Generate synthetic tweet dataset
	$(PYTHON) scripts/generate_dataset.py

train: ## Train the model
	$(PYTHON) scripts/train.py

test: ## Run unit tests
	$(PYTHON) -m pytest tests/ -v --tb=short

lint: ## Run code quality checks
	$(PYTHON) -m flake8 src/ --max-line-length=100 --ignore=E501,W503
	$(PYTHON) -m black src/ --check
	$(PYTHON) -m isort src/ --check-only

api: ## Start FastAPI server
	$(UVICORN) src.api.app:app --reload --host 0.0.0.0 --port 8000

docker-build: ## Build Docker image
	docker build -t sentiment-analysis-tool .

docker-run: ## Run Docker container
	docker run -p 8000:8000 --name sentiment-api sentiment-analysis-tool

clean: ## Clean generated artifacts
	@if exist artifacts\models rmdir /s /q artifacts\models
	@if exist artifacts\vectorizers rmdir /s /q artifacts\vectorizers
	@if exist artifacts\reports rmdir /s /q artifacts\reports
	@if exist data\processed rmdir /s /q data\processed
	@if exist logs rmdir /s /q logs
	@if exist mlruns rmdir /s /q mlruns
	@echo Cleaned all artifacts.

all: setup generate-data train test ## Run full pipeline
	@echo Full pipeline complete!
