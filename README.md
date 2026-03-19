# RavenStack Churn Prediction API

FastAPI service that predicts 30-day churn probability for SaaS accounts using
a tuned Logistic Regression model trained on subscription, feature-usage, and
support-ticket signals.

---

## Project Structure

```
churn_api/
├── app/
│   ├── __init__.py
│   ├── main.py          ← FastAPI routes
│   ├── model.py         ← Model loading & inference
│   └── schemas.py       ← Pydantic request / response models
├── model_artifacts/     ← Created after running the export script
│   ├── lr_model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   ├── feature_names.pkl
│   ├── threshold.json
│   └── metadata.json
├── scripts/
│   └── export_model_colab.py   ← Paste into Colab to export artifacts
├── Dockerfile
├── render.yaml
├── requirements.txt
└── README.md
```

---

## Step-by-Step Deployment

### Step 1 — Export model artifacts from Colab

1. Open your notebook in Google Colab.
2. Make sure all cells up to **Step 7** (tuning) have been run.
3. Paste the entire contents of `scripts/export_model_colab.py` into a **new cell at the bottom**.
4. Run the cell — it will create `model_artifacts.zip` and download it automatically.
5. Unzip locally and place the `model_artifacts/` folder inside `churn_api/`.

### Step 2 — Test locally (optional but recommended)

```bash
cd churn_api
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Visit http://localhost:8000/docs to test via the interactive Swagger UI.

### Step 3 — Push to GitHub

```bash
git init
git add .
git commit -m "chore: initial churn API"
git branch -M main
git remote add origin https://github.com/<your-username>/churn-api.git
git push -u origin main
```

### Step 4 — Deploy on Render

1. Go to https://render.com and sign in.
2. Click **New → Web Service**.
3. Connect your GitHub repo.
4. Render will auto-detect `render.yaml` and configure everything.
5. Click **Create Web Service** — your API is live in ~3 minutes.

---

## API Reference

| Method | Endpoint        | Description                         |
|--------|-----------------|-------------------------------------|
| GET    | `/`             | Health check                        |
| GET    | `/health`       | Model info + threshold              |
| GET    | `/model/info`   | Feature list, risk tiers, metadata  |
| POST   | `/predict`      | Single account churn prediction     |
| POST   | `/predict/batch`| Batch prediction (up to 100)        |

Full interactive docs: `https://<your-render-url>/docs`

---

## Example Request

```bash
curl -X POST "https://<your-render-url>/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "industry": "FinTech",
    "plan_tier": "Pro",
    "account_age_days": 180,
    "current_mrr": 380,
    "is_downgraded": 1,
    "avg_daily_events_30d": 2.1,
    "usage_trend_30_vs_60": -0.30,
    "avg_satisfaction": 2.5,
    "num_tickets_30d": 3
  }'
```

### Example Response

```json
{
  "churn_probability": 0.6821,
  "churn_predicted": true,
  "risk_tier": "HIGH",
  "threshold_used": 0.32,
  "latency_ms": 4.2
}
```

### Risk Tiers

| Tier     | Probability Range | Recommended Action        |
|----------|-------------------|---------------------------|
| LOW      | < 0.30            | No action needed          |
| MEDIUM   | 0.30 – 0.50       | Monitor closely           |
| HIGH     | 0.50 – 0.75       | Trigger retention offer   |
| CRITICAL | ≥ 0.75            | Immediate CSM outreach    |
