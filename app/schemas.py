"""
schemas.py — Pydantic models for request/response validation.
All 33 engineered features from the notebook, with sensible defaults.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class PredictRequest(BaseModel):
    """
    Single account snapshot.
    All numeric features default to 0 / 999 (safe fallback).
    Categorical features default to 'Unknown'.
    """

    # ── Account static ─────────────────────────────────────────
    industry:          str   = Field(default="Unknown",  description="e.g. 'SaaS', 'FinTech'")
    plan_tier:         str   = Field(default="Unknown",  description="e.g. 'Starter', 'Pro', 'Enterprise'")
    country:           str   = Field(default="Unknown",  description="ISO country code or name")
    referral_source:   str   = Field(default="Unknown",  description="How the account was acquired")
    is_trial:          int   = Field(default=0,          ge=0, le=1)
    seats:             int   = Field(default=1,          ge=0)
    account_age_days:  float = Field(default=0.0,        ge=0)

    # ── Subscription / revenue ─────────────────────────────────
    total_revenue:               float = Field(default=0.0)
    avg_mrr_last3m:              float = Field(default=0.0)
    avg_mrr_last6m:              float = Field(default=0.0)
    mrr_trend:                   float = Field(default=0.0,  description="(recent_mrr - prior_mrr) / prior_mrr")
    num_plan_changes:            int   = Field(default=0,   ge=0)
    days_since_last_plan_change: float = Field(default=999.0)
    current_mrr:                 float = Field(default=0.0)
    is_downgraded:               int   = Field(default=0,   ge=0, le=1)

    # ── Feature usage ───────────────────────────────────────────
    avg_daily_events_7d:    float = Field(default=0.0)
    avg_daily_events_30d:   float = Field(default=0.0)
    avg_daily_events_60d:   float = Field(default=0.0)
    days_since_last_usage:  float = Field(default=999.0)
    num_features_used_30d:  int   = Field(default=0, ge=0)
    num_features_used_60d:  int   = Field(default=0, ge=0)
    usage_trend_30_vs_60:   float = Field(default=0.0, description="(last30 - prior30) / prior30")
    total_events_ever:      float = Field(default=0.0)
    days_active_ratio_30d:  float = Field(default=0.0, ge=0.0, le=1.0)
    avg_session_duration_30d: float = Field(default=0.0, description="Seconds")

    # ── Support tickets ─────────────────────────────────────────
    total_tickets_ever:       int   = Field(default=0, ge=0)
    num_tickets_30d:          int   = Field(default=0, ge=0)
    num_tickets_90d:          int   = Field(default=0, ge=0)
    avg_resolution_hours:     float = Field(default=0.0)
    avg_satisfaction:         float = Field(default=3.0, ge=1.0, le=5.0)
    min_satisfaction:         float = Field(default=3.0, ge=1.0, le=5.0)
    pct_escalated:            float = Field(default=0.0, ge=0.0, le=1.0)
    num_high_priority_30d:    int   = Field(default=0, ge=0)
    days_since_last_ticket:   float = Field(default=999.0)

    class Config:
        json_schema_extra = {
            "example": {
                "industry": "FinTech",
                "plan_tier": "Pro",
                "country": "US",
                "referral_source": "Organic",
                "is_trial": 0,
                "seats": 5,
                "account_age_days": 180,
                "total_revenue": 2400.0,
                "avg_mrr_last3m": 400.0,
                "avg_mrr_last6m": 420.0,
                "mrr_trend": -0.05,
                "num_plan_changes": 1,
                "days_since_last_plan_change": 45,
                "current_mrr": 380.0,
                "is_downgraded": 1,
                "avg_daily_events_7d": 2.1,
                "avg_daily_events_30d": 3.5,
                "avg_daily_events_60d": 5.0,
                "days_since_last_usage": 12,
                "num_features_used_30d": 3,
                "num_features_used_60d": 6,
                "usage_trend_30_vs_60": -0.30,
                "total_events_ever": 450.0,
                "days_active_ratio_30d": 0.40,
                "avg_session_duration_30d": 120.0,
                "total_tickets_ever": 8,
                "num_tickets_30d": 3,
                "num_tickets_90d": 5,
                "avg_resolution_hours": 18.5,
                "avg_satisfaction": 2.5,
                "min_satisfaction": 1.0,
                "pct_escalated": 0.25,
                "num_high_priority_30d": 2,
                "days_since_last_ticket": 5,
            }
        }


class PredictResponse(BaseModel):
    churn_probability: float
    churn_predicted:   bool
    risk_tier:         str   # LOW / MEDIUM / HIGH / CRITICAL
    threshold_used:    float
    latency_ms:        float


class BatchPredictRequest(BaseModel):
    accounts: List[PredictRequest]


class BatchPrediction(BaseModel):
    churn_probability: float
    churn_predicted:   bool
    risk_tier:         str
    threshold_used:    float


class BatchPredictResponse(BaseModel):
    predictions: List[BatchPrediction]
    count:       int
    latency_ms:  float
