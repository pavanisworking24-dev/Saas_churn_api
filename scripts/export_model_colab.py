# ============================================================
#  PASTE THIS AS A NEW CELL AT THE END OF YOUR COLAB NOTEBOOK
#  Run AFTER Step 7 (tuning) is complete.
#  It saves all artifacts needed by the FastAPI deployment.
# ============================================================

import joblib, json, os
import numpy as np

# ── 1. Create output folder ─────────────────────────────────
os.makedirs("model_artifacts", exist_ok=True)

# ── 2. Save the tuned Logistic Regression model ─────────────
joblib.dump(lr_tuned, "model_artifacts/lr_model.pkl")
print("✅ lr_model.pkl saved")

# ── 3. Save the StandardScaler ──────────────────────────────
joblib.dump(scaler, "model_artifacts/scaler.pkl")
print("✅ scaler.pkl saved")

# ── 4. Save the LabelEncoders dict ──────────────────────────
joblib.dump(encoders, "model_artifacts/encoders.pkl")
print("✅ encoders.pkl saved")

# ── 5. Save feature names (column order matters!) ───────────
joblib.dump(feature_names, "model_artifacts/feature_names.pkl")
print(f"✅ feature_names.pkl saved  ({len(feature_names)} features)")

# ── 6. Save the optimal threshold ───────────────────────────
threshold_data = {
    "threshold": float(best_t),
    "note": "Recall-optimised threshold selected from validation set"
}
with open("model_artifacts/threshold.json", "w") as f:
    json.dump(threshold_data, f, indent=2)
print(f"✅ threshold.json saved  (threshold={best_t:.3f})")

# ── 7. Save categorical column metadata ─────────────────────
cat_meta = {
    "categorical_cols": cat_cols_to_encode,   # ['industry', 'plan_tier', 'country', 'referral_source']
    "numeric_defaults": {
        # Sensible fallback values for missing numeric inputs
        "total_revenue": 0,
        "avg_mrr_last3m": 0,
        "avg_mrr_last6m": 0,
        "mrr_trend": 0,
        "num_plan_changes": 0,
        "days_since_last_plan_change": 999,
        "current_mrr": 0,
        "is_downgraded": 0,
        "avg_daily_events_7d": 0,
        "avg_daily_events_30d": 0,
        "avg_daily_events_60d": 0,
        "days_since_last_usage": 999,
        "num_features_used_30d": 0,
        "num_features_used_60d": 0,
        "usage_trend_30_vs_60": 0,
        "total_events_ever": 0,
        "days_active_ratio_30d": 0,
        "avg_session_duration_30d": 0,
        "total_tickets_ever": 0,
        "num_tickets_30d": 0,
        "num_tickets_90d": 0,
        "avg_resolution_hours": 0,
        "avg_satisfaction": 3.0,
        "min_satisfaction": 3.0,
        "pct_escalated": 0,
        "num_high_priority_30d": 0,
        "days_since_last_ticket": 999,
        "is_trial": 0,
        "seats": 1,
        "account_age_days": 0,
    }
}
with open("model_artifacts/metadata.json", "w") as f:
    json.dump(cat_meta, f, indent=2)
print("✅ metadata.json saved")

# ── 8. Verify a quick test inference ────────────────────────
import pandas as pd

sample = pd.DataFrame([{f: 0 for f in feature_names}])
# Encode categoricals with default 'Unknown'
for col in cat_cols_to_encode:
    if col in sample.columns:
        try:
            sample[col] = encoders[col].transform(['Unknown'])
        except ValueError:
            sample[col] = 0

sample_scaled = scaler.transform(sample)
prob = lr_tuned.predict_proba(sample_scaled)[:, 1][0]
pred = int(prob >= best_t)
print(f"\n🔎 Quick smoke test → prob={prob:.4f}, pred={pred}  ✅")

# ── 9. Zip and download from Colab ──────────────────────────
import shutil
shutil.make_archive("model_artifacts", "zip", "model_artifacts")
print("\n📦 model_artifacts.zip ready!")

# Download it to your local machine
try:
    from google.colab import files
    files.download("model_artifacts.zip")
    print("⬇️  Download started in your browser!")
except ImportError:
    print("ℹ️  Not running in Colab. model_artifacts.zip is in your working directory.")
