# Concrete Strength Prediction System

## Overview

This project develops, validates, deploys, and packages a machine learning system for predicting concrete compressive strength from mix composition and curing age.

The final solution uses a HistGradientBoosting regression model and provides:

- Point estimates of concrete compressive strength (MPa)
- Prediction intervals (±18%)
- Batch scoring
- Input validation
- Prediction logging
- A FastAPI endpoint for real-time predictions
- Docker packaging for cloud deployment

---

## Dataset

The model was trained using concrete mix design data containing:

- Cement
- Blast furnace slag
- Fly ash
- Water
- Superplasticizer
- Coarse aggregate
- Fine aggregate
- Age

Target:

- Concrete compressive strength (MPa)

---

## Final Model

**Algorithm**

- HistGradientBoostingRegressor

**Validation Performance**

- RMSE: 4.43 MPa
- R²: 0.919

**Test Performance**

- RMSE: 4.89 MPa
- MAE: 3.30 MPa
- R²: 0.920
- 86.6% of predictions within ±20% of actual strength

**Prediction Interval**

- ±18%
- Approximately 80% coverage

---

## Deployment Decision

**GO WITH CONDITIONS**

Condition:

- Monitor performance for low-strength concrete (<20 MPa), where relative accuracy is lower than for higher-strength mixes.

---

## Repository Structure

```text
.
├── app.py
├── Dockerfile
├── .gitignore
├── .dockerignore
├── deployment/
│   ├── concrete_pipeline.pkl
│   ├── concrete_serving.py
│   ├── model_config.json
│   ├── requirements.txt
│   ├── golden_set.csv
│   └── reference_features.csv
```

---

## Running Locally

Install dependencies:

```bash
pip install -r deployment/requirements.txt
pip install fastapi uvicorn
```

Start the API:

```bash
uvicorn app:app --reload
```

Then open:

```text
http://127.0.0.1:8000/docs
```

to access the interactive API documentation.

---

## API Endpoints

### Health Check

```http
GET /health
```

Returns:

```json
{
  "status": "ok",
  "model_version": "concrete-strength-1.0.0"
}
```

### Predict Concrete Strength

```http
POST /predict
```

Input:

```json
[
  {
    "sample_id": "TEST-1",
    "cement": 540,
    "blast_furnace_slag": 0,
    "fly_ash": 0,
    "water": 162,
    "superplasticizer": 2.5,
    "coarse_aggregate": 1040,
    "fine_aggregate": 676,
    "age": 28
  }
]
```

Output:

```json
[
  {
    "sample_id": "TEST-1",
    "status": "scored",
    "estimate_mpa": 55.2,
    "low_mpa": 45.3,
    "high_mpa": 65.1
  }
]
```

---

## Deployment

The project includes:

- Dockerfile
- FastAPI application
- Serialized production model
- Configuration and validation rules

The deployment package was validated through:

- Parity testing
- Golden-set smoke testing
- Batch scoring validation
- Input validation testing

---

## Author

John Sentell

AIDA 1143 – Applied Machine Learning Project