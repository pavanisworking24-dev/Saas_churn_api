"""
main.py — RavenStack Churn Prediction API
Logistic Regression model trained on SaaS subscription, usage & support data.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from app.schemas import PredictRequest, PredictResponse, BatchPredictRequest, BatchPredictResponse
from app.model import ChurnPredictor
import time

# ── App setup ────────────────────────────────────────────────
app = FastAPI(
    title="RavenStack Churn Prediction API",
    description=(
        "Predicts 30-day churn probability for SaaS accounts using "
        "subscription, feature usage, and support ticket signals."
    ),
    version="1.0.0",
)

predictor = ChurnPredictor()


# ── Routes ───────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "RavenStack Churn Prediction API",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "model": "Tuned Logistic Regression",
        "threshold": predictor.threshold,
        "num_features": len(predictor.feature_names),
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(request: PredictRequest):
    """
    Predict churn probability for a single account snapshot.

    Returns:
    - **churn_probability**: float in [0, 1]
    - **churn_predicted**: True if probability >= optimal threshold
    - **risk_tier**: LOW / MEDIUM / HIGH / CRITICAL
    - **threshold_used**: the decision threshold applied
    """
    try:
        t0 = time.time()
        result = predictor.predict_single(request.dict())
        result["latency_ms"] = round((time.time() - t0) * 1000, 2)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
def predict_batch(request: BatchPredictRequest):
    """
    Predict churn probability for up to 100 accounts in one call.
    """
    if len(request.accounts) > 100:
        raise HTTPException(status_code=400, detail="Batch size must be ≤ 100.")
    try:
        t0 = time.time()
        results = predictor.predict_batch([a.dict() for a in request.accounts])
        return {
            "predictions": results,
            "count": len(results),
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info", tags=["Model"])
def model_info():
    """Return model metadata: features, threshold, categorical options."""
    return {
        "model_type": "Logistic Regression (tuned, SMOTETomek resampled)",
        "prediction_window_days": 30,
        "threshold": predictor.threshold,
        "feature_names": predictor.feature_names,
        "categorical_columns": predictor.cat_cols,
        "risk_tiers": {
            "LOW":      "probability < 0.30",
            "MEDIUM":   "0.30 ≤ probability < 0.50",
            "HIGH":     "0.50 ≤ probability < 0.75",
            "CRITICAL": "probability ≥ 0.75",
        },
    }
