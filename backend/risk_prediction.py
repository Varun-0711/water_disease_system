"""
risk_prediction.py – API routes for risk score prediction.

POST /predict/risk    → Compute risk score from latest water + patient data
POST /predict/gan-sim → Run GAN simulation and return synthetic outbreak curves
GET  /predict/status  → Get latest computed risk status

Risk Levels:
    Low    : probability < 40%
    Medium : 40% ≤ probability < 70%
    High   : probability ≥ 70%
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .database import get_db, WaterQualityReading, PatientRecord

router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
#  Pydantic Schemas
# ─────────────────────────────────────────────────────────────────────────────
class RiskPredictionRequest(BaseModel):
    """
    Optional manual override of input features.
    If empty, values are automatically read from the latest DB records.
    """
    avg_quality_score:  Optional[float] = None  # 0–100
    avg_turbidity:      Optional[float] = None
    avg_ph:             Optional[float] = None
    total_cases:        Optional[int]   = None
    rainfall_mm:        Optional[float] = 50.0  # Synthetic rainfall input
    population_density: Optional[float] = 800.0 # persons/km²


class GANSimulationRequest(BaseModel):
    """
    Inputs for the Conditional GAN outbreak simulation.
    """
    water_quality_score: float = 60.0
    rainfall_mm:         float = 80.0
    population_density:  float = 1000.0
    prev_case_count:     int   = 20
    simulation_days:     int   = 30


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: Read latest water and patient data from DB
# ─────────────────────────────────────────────────────────────────────────────
def _get_latest_features(db: Session) -> dict:
    """
    Pull the most recent 10 water readings and total patient count
    to build input feature vector for risk model.
    """
    # Recent water readings (last 10)
    water_records = (
        db.query(WaterQualityReading)
        .order_by(WaterQualityReading.timestamp.desc())
        .limit(10)
        .all()
    )

    if water_records:
        avg_qs   = sum(r.quality_score or 50 for r in water_records) / len(water_records)
        avg_turb = sum(r.turbidity or 5    for r in water_records) / len(water_records)
        avg_ph   = sum(r.ph or 7.0         for r in water_records) / len(water_records)
    else:
        avg_qs, avg_turb, avg_ph = 70.0, 2.0, 7.2

    # Total patient case count in DB
    total_cases = db.query(PatientRecord).count()

    return {
        "avg_quality_score":  avg_qs,
        "avg_turbidity":      avg_turb,
        "avg_ph":             avg_ph,
        "total_cases":        total_cases,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Risk Computation (heuristic + model)
# ─────────────────────────────────────────────────────────────────────────────
def _compute_risk(features: dict) -> dict:
    """
    Try to load the trained Random Forest / LSTM model.
    If not yet trained, fall back to a deterministic heuristic.

    Risk formula (heuristic):
        risk = w1*(1 - quality_score/100) + w2*(turbidity/20) + w3*(cases/200)
        
    Returns:
        dict with probability (0–1), risk_level, and contributing factors.
    """
    qs    = features.get("avg_quality_score", 70.0)
    turb  = features.get("avg_turbidity", 2.0)
    cases = features.get("total_cases", 0)
    rain  = features.get("rainfall_mm", 50.0)
    dens  = features.get("population_density", 800.0)

    # Try trained model first
    try:
        import os, pickle
        BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(BASE_DIR, "models", "risk_rf_model.pkl")
        if os.path.exists(model_path):
            import numpy as np
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            feature_vec = [[qs, turb, features.get("avg_ph", 7.0),
                            cases, rain, dens]]
            prob = float(model.predict_proba(feature_vec)[0][1])
            source = "Random Forest Model"
        else:
            raise FileNotFoundError("Model not trained yet")
    except Exception:
        # Heuristic fallback
        w1, w2, w3, w4 = 0.35, 0.25, 0.25, 0.15
        prob = (
            w1 * (1 - qs / 100) +
            w2 * min(turb / 20, 1.0) +
            w3 * min(cases / 200, 1.0) +
            w4 * min(rain / 200, 1.0)
        )
        prob   = min(1.0, max(0.0, prob))
        source = "Heuristic (model not trained)"

    # Classify
    if prob >= 0.70:
        level = "High"
    elif prob >= 0.40:
        level = "Medium"
    else:
        level = "Low"

    return {
        "probability":         round(prob, 4),
        "probability_percent": round(prob * 100, 1),
        "risk_level":          level,
        "model_source":        source,
        "features_used": {
            "avg_quality_score":  round(qs, 2),
            "avg_turbidity":      round(turb, 2),
            "total_cases":        cases,
            "rainfall_mm":        rain,
            "population_density": dens,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Route : POST /predict/risk
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/risk", summary="Predict disease outbreak risk score")
def predict_risk(request: RiskPredictionRequest, db: Session = Depends(get_db)):
    """
    Predict the current outbreak risk for Coimbatore District.

    Steps:
        1. Read latest water quality + patient data from DB
        2. Override with request values if provided
        3. Run risk model (RF if trained, else heuristic)
        4. Return probability, risk level, and feature breakdown

    Returns:
        Risk probability %, risk level, and recommendation to trigger alert.
    """
    features = _get_latest_features(db)

    # Apply manual overrides from request
    if request.avg_quality_score is not None:
        features["avg_quality_score"] = request.avg_quality_score
    if request.avg_turbidity is not None:
        features["avg_turbidity"] = request.avg_turbidity
    if request.avg_ph is not None:
        features["avg_ph"] = request.avg_ph
    if request.total_cases is not None:
        features["total_cases"] = request.total_cases
    features["rainfall_mm"]        = request.rainfall_mm
    features["population_density"] = request.population_density

    result = _compute_risk(features)

    result["trigger_alert"] = result["probability"] >= 0.70
    result["recommendation"] = (
        "Trigger an alert immediately and follow High-risk protocols."
        if result["trigger_alert"]
        else "Continue monitoring. No immediate alert required."
    )

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Route : POST /predict/gan-sim
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/gan-sim", summary="Run GAN outbreak simulation")
def run_gan_simulation(request: GANSimulationRequest):
    """
    Use the trained Conditional GAN to generate synthetic outbreak curves
    for the given environmental and population inputs.

    If GAN is not yet trained, returns a mathematically plausible
    synthetic curve using a parameterized SIR-like function.

    Returns:
        List of {day, synthetic_cases} for simulation_days.
    """
    try:
        import torch
        import os
        BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        GAN_PATH  = os.path.join(BASE_DIR, "models", "gan_generator.pt")

        if os.path.exists(GAN_PATH):
            from models.gan_simulator import Generator
            G = Generator(input_dim=6, output_dim=request.simulation_days)
            G.load_state_dict(torch.load(GAN_PATH, map_location="cpu"))
            G.eval()
            with torch.no_grad():
                condition = torch.tensor([[
                    request.water_quality_score / 100,
                    request.rainfall_mm / 200,
                    request.population_density / 2000,
                    request.prev_case_count / 100,
                    0.5,  # placeholder feature 5
                    0.5,  # placeholder feature 6
                ]], dtype=torch.float32)
                noise  = torch.randn(1, request.simulation_days)
                output = G(condition, noise).squeeze().numpy()
                # Scale output to realistic case counts
                output = (output * request.prev_case_count).clip(0).tolist()
            source = "Trained GAN"
        else:
            raise FileNotFoundError("GAN not trained")
    except Exception:
        # Synthetic SIR-curve fallback
        import math
        R0        = 2.5 * (1 - request.water_quality_score / 100)
        peak_day  = request.simulation_days // 3
        base_cases = request.prev_case_count

        output = []
        for day in range(request.simulation_days):
            # Bell-shaped epidemic curve
            cases = base_cases * R0 * math.exp(
                -0.5 * ((day - peak_day) / (peak_day * 0.4)) ** 2
            )
            output.append(round(max(0, cases), 1))
        source = "Synthetic SIR-curve (GAN not trained)"

    curve = [{"day": i + 1, "synthetic_cases": v} for i, v in enumerate(output)]

    return {
        "simulation_source":  source,
        "simulation_days":    request.simulation_days,
        "input_parameters": {
            "water_quality_score": request.water_quality_score,
            "rainfall_mm":         request.rainfall_mm,
            "population_density":  request.population_density,
            "prev_case_count":     request.prev_case_count,
        },
        "outbreak_curve": curve,
        "peak_day":   max(range(len(output)), key=lambda i: output[i]) + 1,
        "peak_cases": round(max(output), 1),
    }
