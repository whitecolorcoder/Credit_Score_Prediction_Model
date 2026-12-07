# src/app.py
import logging
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from src.features import FEATURE_COLUMNS, engineer_features

# ======================================================
# CONFIG
# ======================================================
MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.pkl"

# ======================================================
# LOGGING
# ======================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("credit-risk-api")

# ======================================================
# LOAD MODEL
# ======================================================
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

artifact = joblib.load(MODEL_PATH)

pipeline = artifact["pipeline"]
FEATURES = artifact["features"]
if FEATURES != FEATURE_COLUMNS:
    raise ValueError("Model feature schema does not match src.features.FEATURE_COLUMNS")

MODEL_NAME = artifact.get("model_name", "LightGBM-Credit-Risk")
LOW_RISK_THRESHOLD = float(artifact.get("low_risk_threshold", 0.25))
HIGH_RISK_THRESHOLD = float(artifact.get("high_risk_threshold", 0.75))
if not 0 <= LOW_RISK_THRESHOLD < HIGH_RISK_THRESHOLD <= 1:
    raise ValueError("Model artifact contains invalid triage thresholds")

# ======================================================
# FASTAPI APP
# ======================================================
app = FastAPI(
    title="Credit Default Risk API",
    version="2.1",
    description="Minimal-input credit risk scoring API"
)

# ======================================================
# INPUT SCHEMA (MINIMAL)
# ======================================================
class CreditApplication(BaseModel):
    age: int = Field(ge=0)
    MonthlyIncome: float | None = None
    DebtRatio: float = Field(ge=0)
    RevolvingUtilizationOfUnsecuredLines: float = Field(ge=0)
    NumberOfOpenCreditLinesAndLoans: int = Field(ge=0)

    NumberOfTime30_59DaysPastDueNotWorse: int = Field(
        0, alias="NumberOfTime30-59DaysPastDueNotWorse", ge=0
    )
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(
        0, alias="NumberOfTime60-89DaysPastDueNotWorse", ge=0
    )
    NumberOfTimes90DaysLate: int = Field(0, ge=0)

    NumberRealEstateLoansOrLines: int = Field(0, ge=0)
    NumberOfDependents: int | None = Field(None, ge=0)

    model_config = ConfigDict(populate_by_name=True)


# ======================================================
# RESPONSE SCHEMA
# ======================================================
class FeatureImportance(BaseModel):
    feature: str
    importance: float


class ScoreResponse(BaseModel):
    probability_default: float
    decision: int
    decision_label: str
    low_risk_threshold: float
    high_risk_threshold: float
    model_features: int
    top_model_features: List[FeatureImportance]


def build_features(app: CreditApplication) -> pd.DataFrame:
    raw = pd.DataFrame([app.model_dump(by_alias=True)])
    return engineer_features(raw)


# ======================================================
# ENDPOINTS
# ======================================================
@app.get("/")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/score", response_model=ScoreResponse)
def score(application: CreditApplication):
    try:
        X = build_features(application)
        proba = pipeline.predict_proba(X)[:, 1][0]

        if proba >= HIGH_RISK_THRESHOLD:
            decision, label = 1, "REJECT"
        elif proba <= LOW_RISK_THRESHOLD:
            decision, label = 0, "APPROVE"
        else:
            decision, label = -1, "MANUAL_REVIEW"

        model = pipeline.named_steps["model"]
        importances = model.feature_importances_

        top_features = sorted(
            zip(FEATURES, importances),
            key=lambda x: x[1],
            reverse=True
        )[:5]

        return ScoreResponse(
            probability_default=round(float(proba), 4),
            decision=decision,
            decision_label=label,
            low_risk_threshold=LOW_RISK_THRESHOLD,
            high_risk_threshold=HIGH_RISK_THRESHOLD,
            model_features=len(FEATURE_COLUMNS),
            top_model_features=[
                FeatureImportance(feature=f, importance=float(i))
                for f, i in top_features
            ],
        )

    except Exception as e:
        logger.exception("Scoring failed")
        raise HTTPException(status_code=500, detail="Model scoring failed") from e