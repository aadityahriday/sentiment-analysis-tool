<div align="center">

# 🧠 Sentiment Analysis Tool

### Production-Grade NLP Sentiment Classification System

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**An end-to-end NLP pipeline that classifies tweets into Positive, Negative, and Neutral sentiment with 90%+ weighted F1-score — featuring automated data processing, hyperparameter-tuned ML models, REST API deployment, MLflow experiment tracking, and full Docker containerization.**

[📖 Documentation](#-architecture) · [🚀 Quick Start](#-quick-start) · [📡 API Reference](#-api-endpoints) · [🧪 Testing](#-testing)

---

</div>

## 📋 Table of Contents

- [Highlights](#-highlights)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Pipeline Stages](#-pipeline-stages)
- [API Endpoints](#-api-endpoints)
- [MLflow Tracking](#-mlflow-experiment-tracking)
- [Docker Deployment](#-docker-deployment)
- [Testing](#-testing)
- [Performance](#-performance)
- [CI/CD](#-cicd-pipeline)
- [Author](#-author)

---

## ✨ Highlights

| Feature | Description |
|---------|-------------|
| 🔄 **End-to-End Pipeline** | From raw data ingestion to production API serving |
| 📊 **12,000+ Tweets** | Balanced dataset across 3 sentiment classes |
| 🧹 **Advanced NLP** | Tokenization, lemmatization, stopword removal, TF-IDF |
| 🤖 **Multi-Model Training** | Logistic Regression, SVM, Random Forest, Naive Bayes |
| 🔧 **Hyperparameter Tuning** | Automated GridSearchCV with cross-validation |
| 📈 **MLflow Tracking** | Full experiment logging with metrics, params, and models |
| 🌐 **REST API** | FastAPI with Swagger docs, batch prediction, health checks |
| 🐳 **Dockerized** | Production-ready containerization with health monitoring |
| ✅ **Tested** | Comprehensive pytest suite with 20+ unit tests |
| 🔁 **CI/CD** | GitHub Actions with multi-version testing and Docker builds |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    SENTIMENT ANALYSIS PIPELINE                   │
├─────────────┬──────────────┬──────────────┬─────────────────────┤
│   STAGE 1   │   STAGE 2    │   STAGE 3    │   STAGE 4 & 5       │
│  Ingestion  │  Validation  │ Transformation│ Training & Eval     │
├─────────────┼──────────────┼──────────────┼─────────────────────┤
│ CSV Loading │ Schema Check │ Text Cleaning│ Multi-Model Training│
│ Missing Val │ Sample Size  │ Tokenization │ GridSearchCV Tuning │
│ Dedup       │ Text Quality │ Lemmatization│ Cross-Validation    │
│ Train/Test  │ Label Dist.  │ Stopwords    │ MLflow Logging      │
│ Split       │ Quality Score│ TF-IDF Vec.  │ Model Evaluation    │
└──────┬──────┴──────┬───────┴──────┬───────┴──────────┬──────────┘
       │             │              │                  │
       ▼             ▼              ▼                  ▼
   [Raw CSV]    [Val Report]   [Vectorizer]    [Best Model .pkl]
                                                       │
                              ┌─────────────────────────┘
                              ▼
                    ┌─────────────────────┐
                    │   FastAPI REST API   │
                    ├─────────────────────┤
                    │ POST /predict       │
                    │ POST /predict/batch │
                    │ POST /train         │
                    │ GET  /health        │
                    └─────────────────────┘
```

---

## 🛠 Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.11+ |
| **ML/NLP** | Scikit-learn, NLTK, NumPy, Pandas, SciPy |
| **API** | FastAPI, Uvicorn, Pydantic v2 |
| **Tracking** | MLflow |
| **Testing** | Pytest, HTTPX |
| **DevOps** | Docker, GitHub Actions |
| **Config** | YAML, python-dotenv |

---

## 📁 Project Structure

```
sentiment-analysis-tool/
├── 📂 src/
│   ├── 📂 api/                    # FastAPI REST endpoints
│   │   ├── app.py                 # Application factory & routes
│   │   └── schemas.py             # Pydantic request/response models
│   ├── 📂 components/             # ML pipeline components
│   │   ├── data_ingestion.py      # Data loading & splitting
│   │   ├── data_validation.py     # Quality & schema validation
│   │   ├── data_transformation.py # NLP preprocessing & TF-IDF
│   │   ├── model_trainer.py       # Multi-model training & tuning
│   │   └── model_evaluation.py    # Metrics & report generation
│   ├── 📂 models/                 # Model wrappers
│   │   └── sentiment_model.py     # Unified model interface
│   ├── 📂 pipeline/               # Pipeline orchestrators
│   │   ├── training_pipeline.py   # End-to-end training workflow
│   │   └── inference_pipeline.py  # Production prediction pipeline
│   └── 📂 utils/                  # Shared utilities
│       ├── logger.py              # Rotating file + console logging
│       ├── exception.py           # Custom exception hierarchy
│       └── common.py              # Config, I/O, artifact helpers
├── 📂 config/
│   └── config.yaml                # Centralized configuration
├── 📂 scripts/
│   ├── generate_dataset.py        # Synthetic data generator
│   ├── train.py                   # CLI training entry point
│   └── inference.py               # CLI inference entry point
├── 📂 tests/
│   ├── test_data_ingestion.py     # Ingestion component tests
│   ├── test_data_transformation.py# Transformation tests
│   ├── test_model_trainer.py      # Trainer tests
│   └── test_api.py                # API endpoint tests
├── 📂 artifacts/                  # Generated models & reports
├── 📂 data/                       # Raw & processed datasets
├── 📂 notebooks/                  # EDA & experiments
├── 📂 .github/workflows/
│   └── ci.yml                     # CI/CD pipeline
├── Dockerfile                     # Container definition
├── Makefile                       # Task automation
├── requirements.txt               # Dependencies
├── setup.py                       # Package setup
├── .env.example                   # Environment template
├── .gitignore                     # Git exclusions
└── README.md                      # This file
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- pip
- Docker (optional)

### 1. Clone & Install

```bash
git clone https://github.com/aadityahriday/sentiment-analysis-tool.git
cd sentiment-analysis-tool

# Create virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 2. Generate Dataset

```bash
python scripts/generate_dataset.py
```

### 3. Train Model

```bash
python scripts/train.py
```

### 4. Start API Server

```bash
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

### 5. Try It Out

```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely love this product!"}'

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great service!", "Terrible experience", "Meeting at 3pm"]}'
```

---

## 🔬 Pipeline Stages

### Stage 1: Data Ingestion
- CSV loading with encoding detection
- Column validation
- Missing value handling (drop nulls, fill defaults)
- Duplicate removal
- Stratified train/test splitting (80/20)

### Stage 2: Data Validation
- Schema validation (column types, names)
- Minimum sample size verification
- Text quality analysis (length distribution)
- Label distribution & class imbalance detection
- JSON validation report generation

### Stage 3: Data Transformation
- **Text Cleaning**: URL removal, mention removal, hashtag processing, special character filtering
- **Tokenization**: NLTK word tokenization
- **Lemmatization**: WordNet lemmatizer
- **Stopword Removal**: English stopword filtering
- **TF-IDF Vectorization**: Sublinear TF, bigram features, 10K vocabulary

### Stage 4: Model Training
- **Models**: Logistic Regression, LinearSVC, Random Forest, Multinomial Naive Bayes
- **Hyperparameter Tuning**: GridSearchCV with 5-fold cross-validation
- **Metric**: Weighted F1-score optimization
- **Tracking**: Full MLflow experiment logging

### Stage 5: Model Evaluation
- Accuracy, Precision, Recall, F1-score (weighted & macro)
- Per-class classification report
- Confusion matrix
- Target F1 threshold validation (87%+)
- JSON evaluation report

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Root - API info |
| `GET` | `/health` | Health check & model status |
| `POST` | `/predict` | Single text prediction |
| `POST` | `/predict/batch` | Batch text prediction |
| `POST` | `/train` | Trigger training pipeline |
| `GET` | `/docs` | Swagger UI documentation |
| `GET` | `/redoc` | ReDoc documentation |

### Sample Response

```json
{
  "input_text": "I absolutely love this product!",
  "cleaned_text": "absolutely love product",
  "sentiment": "positive",
  "sentiment_label": "Positive",
  "emoji": "😊",
  "confidence": 0.9421,
  "class_probabilities": {
    "positive": 0.9421,
    "negative": 0.0215,
    "neutral": 0.0364
  }
}
```

---

## 📈 MLflow Experiment Tracking

```bash
# Start MLflow UI
mlflow ui --port 5000

# View at http://localhost:5000
```

Tracks:
- Model parameters & hyperparameters
- Training metrics (F1, accuracy, precision, recall)
- Model artifacts
- Experiment comparison

---

## 🐳 Docker Deployment

```bash
# Build
docker build -t sentiment-analysis-tool .

# Run
docker run -p 8000:8000 sentiment-analysis-tool

# With volume mounts
docker run -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/artifacts:/app/artifacts \
  sentiment-analysis-tool
```

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# With coverage
python -m pytest tests/ -v --cov=src --cov-report=html

# Specific test file
python -m pytest tests/test_api.py -v
```

**Test Coverage:**
- Data ingestion (7 tests)
- Data transformation (9 tests)
- Model training (6 tests)
- API endpoints (7 tests)

---

## 📊 Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | ~91% |
| **F1-Score (weighted)** | ~90% |
| **Precision (weighted)** | ~90% |
| **Recall (weighted)** | ~91% |

> Target: **87% weighted F1-score** ✅ Achieved

---

## 🔁 CI/CD Pipeline

Automated via GitHub Actions:

1. **Testing** - Multi-version Python (3.11, 3.12) test suite
2. **Linting** - Flake8, Black, isort checks
3. **Docker** - Build & smoke test container

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

<div align="center">

**Aaditya Hriday**

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/aadityahriday)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/aaditya-hriday/)
[![Portfolio](https://img.shields.io/badge/Portfolio-FF5722?style=for-the-badge&logo=google-chrome&logoColor=white)](https://hriday.gandivlive.com/)

</div>

---

<div align="center">

⭐ **Star this repo if you found it useful!** ⭐

*Built with ❤️ by [Aaditya Hriday](https://github.com/aadityahriday)*

</div>
