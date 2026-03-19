"""
model.py — Loads artifacts and runs inference.
Handles label encoding, feature ordering, scaling, and threshold-based prediction.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from typing import List, Dict, Any


ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "model_artifacts")


def _path(filename: str) -> str:
    return os.path.join(ARTIFACTS_DIR, filename)


class ChurnPredictor:
    """
    Loads all saved artifacts and exposes predict_single / predict_batch.
    """

    def __init__(self):
        self.model         = joblib.load(_path("lr_model.pkl"))
        self.scaler        = joblib.load(_path("scaler.pkl"))
        self.encoders: Dict = joblib.load(_path("encoders.pkl"))
        self.feature_names: List[str] = joblib.load(_path("feature_names.pkl"))

        with open(_path("threshold.json")) as f:
            thresh_data = json.load(f)
        self.threshold: float = thresh_data["threshold"]

        with open(_path("metadata.json")) as f:
            meta = json.load(f)
        self.cat_cols: List[str] = meta["categorical_cols"]
        self.numeric_defaults: Dict = meta["numeric_defaults"]

        print(
            f"✅ ChurnPredictor loaded | "
            f"threshold={self.threshold:.3f} | "
            f"{len(self.feature_names)} features"
        )

    # ── Internal helpers ─────────────────────────────────────

    def _build_df(self, raw: Dict[str, Any]) -> pd.DataFrame:
        """
        Turn a raw request dict into a properly ordered, encoded DataFrame row.
        Missing features fall back to numeric_defaults.
        Unknown categories fall back to 0 (safe index).
        """
        row = {}
        for feat in self.feature_names:
            if feat in raw:
                row[feat] = raw[feat]
            else:
                row[feat] = self.numeric_defaults.get(feat, 0)

        df = pd.DataFrame([row])

        # Encode categoricals
        for col in self.cat_cols:
            if col in df.columns and col in self.encoders:
                le = self.encoders[col]
                raw_val = str(df[col].iloc[0])
                if raw_val in le.classes_:
                    df[col] = le.transform([raw_val])
                else:
                    df[col] = 0   # unseen category → fallback

        # Ensure correct dtype & column order
        df = df[self.feature_names].astype(float)
        return df

    @staticmethod
    def _risk_tier(prob: float) -> str:
        if prob < 0.30:
            return "LOW"
        elif prob < 0.50:
            return "MEDIUM"
        elif prob < 0.75:
            return "HIGH"
        return "CRITICAL"

    # ── Public API ───────────────────────────────────────────

    def predict_single(self, raw: Dict[str, Any]) -> Dict:
        df     = self._build_df(raw)
        scaled = self.scaler.transform(df)
        prob   = float(self.model.predict_proba(scaled)[:, 1][0])
        return {
            "churn_probability": round(prob, 4),
            "churn_predicted":   bool(prob >= self.threshold),
            "risk_tier":         self._risk_tier(prob),
            "threshold_used":    self.threshold,
        }

    def predict_batch(self, records: List[Dict[str, Any]]) -> List[Dict]:
        rows = [self._build_df(r) for r in records]
        df_all = pd.concat(rows, ignore_index=True)
        scaled = self.scaler.transform(df_all)
        probs  = self.model.predict_proba(scaled)[:, 1]

        return [
            {
                "churn_probability": round(float(p), 4),
                "churn_predicted":   bool(p >= self.threshold),
                "risk_tier":         self._risk_tier(float(p)),
                "threshold_used":    self.threshold,
            }
            for p in probs
        ]
