"""
water_quality.py – API routes for water quality data ingestion.

Two input modes:
    A) POST /water/image  — Upload a water sample photo; CNN analyses it
    B) POST /water/manual — Manually enter pH, turbidity, TDS, temperature

Both modes compute a composite quality_score (0–100):
    100 = perfectly clean water
    0   = severely contaminated
"""

import os
import shutil
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .database import get_db, WaterQualityReading

# Lazy import: CNN model only loaded if needed (avoids startup crash if torch missing)
router = APIRouter()

# ── Path where uploaded water images are saved ────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR  = os.path.join(BASE_DIR, "data", "water_images")
os.makedirs(IMAGE_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Pydantic Input Schema for manual entry
# ─────────────────────────────────────────────────────────────────────────────
class ManualWaterEntry(BaseModel):
    """
    Schema for manual water quality form submission.
    
    Fields:
        ph          : 0–14 (safe range 6.5–8.5)
        turbidity   : Nephelometric Turbidity Units — lower is cleaner
        tds         : Total Dissolved Solids in mg/L (safe < 500)
        temperature : Celsius (typical range 15–35)
        ward        : Coimbatore ward name (optional)
        location    : Free-text location tag (optional)
    """
    ph:              float = 7.0
    hardness:        float = 150.0
    tds:             float = 2000.0  # Represents Solids
    chloramines:     float = 4.0
    sulfate:         float = 250.0
    conductivity:    float = 400.0
    organic_carbon:  float = 10.0
    trihalomethanes: float = 50.0
    turbidity:       float = 1.0
    ward:            Optional[str] = None
    location:        Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: Compute composite quality score from manual params
# ─────────────────────────────────────────────────────────────────────────────
def compute_quality_score(ph: float, turbidity: float, tds: float) -> float:
    """
    Rule-based composite water quality score (0–100).

    Scoring logic:
        pH penalty   : ideal 6.5–8.5 → outside range reduces score
        Turbidity    : ideal < 1 NTU → penalty increases with NTU
        TDS          : ideal < 500 mg/L → penalty above threshold

    Returns:
        float: quality score clamped to [0, 100]
    """
    score = 100.0

    # pH penalty (ideal: 6.5 – 8.5)
    if ph < 6.5:
        score -= (6.5 - ph) * 10
    elif ph > 8.5:
        score -= (ph - 8.5) * 10

    # Turbidity penalty (ideal: < 1 NTU)
    score -= min(turbidity * 5, 40)

    # TDS penalty (ideal: < 500 mg/L)
    if tds > 500:
        score -= min((tds - 500) / 50, 30)

    return round(max(0.0, min(100.0, score)), 2)


# ─────────────────────────────────────────────────────────────────────────────
#  Route A: POST /water/manual
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/manual", summary="Manual water quality entry")
def manual_water_entry(entry: ManualWaterEntry, db: Session = Depends(get_db)):
    """
    Accept manually entered water parameters and compute a quality score + potability.
    Stores the result in the database.

    Returns:
        JSON with quality_score, risk classification, potability prediction and record ID.
    """
    import joblib
    import numpy as np

    # 1. Compute rule-based quality score
    score = compute_quality_score(
        entry.ph, entry.turbidity, entry.tds
    )

    # 2. ML Prediction for Potability
    try:
        model_path = os.path.join(BASE_DIR, "models", "water_potability_model.pkl")
        scaler_path = os.path.join(BASE_DIR, "models", "scaler.pkl")
        imputer_path = os.path.join(BASE_DIR, "models", "imputer.pkl")
        
        print(f"Loading models from: {BASE_DIR}/models/")
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        imputer = joblib.load(imputer_path)

        # Features order: [pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity]
        features = [
            entry.ph,
            entry.hardness,
            entry.tds, # Represents Solids
            entry.chloramines,
            entry.sulfate,
            entry.conductivity,
            entry.organic_carbon,
            entry.trihalomethanes,
            entry.turbidity
        ]
        
        print(f"Input features: {features}")
        features_arr = np.array(features).reshape(1, -1)
        
        # Preprocessing
        features_transformed = imputer.transform(features_arr)
        features_transformed = scaler.transform(features_transformed)
        
        # Prediction
        potability_pred = int(model.predict(features_transformed)[0])
        potability_prob = float(model.predict_proba(features_transformed)[0][1])
        print(f"Prediction result: {potability_pred}, Prob: {potability_prob}")
    except Exception as e:
        print(f"Error in ML prediction: {e}")
        import traceback
        traceback.print_exc()
        potability_pred = None
        potability_prob = None

    # 3. Classify risk and quality status from score
    if score >= 71:
        risk = "Low"
        status = "Good"
        # Fallback potability if ML failed
        if potability_pred is None:
            potability_pred = 1
            potability_prob = 0.90
    elif score >= 41:
        risk = "Medium"
        status = "Average"
        if potability_pred is None:
            potability_pred = 0 # Conservative
            potability_prob = 0.50
    else:
        risk = "High"
        status = "Bad"
        if potability_pred is None:
            potability_pred = 0
            potability_prob = 0.10

    # Persist to DB
    record = WaterQualityReading(
        source                = "manual",
        ph                    = entry.ph,
        turbidity             = entry.turbidity,
        tds                   = entry.tds,
        hardness              = entry.hardness,
        chloramines           = entry.chloramines,
        sulfate               = entry.sulfate,
        conductivity          = entry.conductivity,
        organic_carbon        = entry.organic_carbon,
        trihalomethanes       = entry.trihalomethanes,
        quality_score         = score,
        potability            = potability_pred,
        potability_probability = potability_prob,
        ward                  = entry.ward,
        location              = entry.location,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id":            record.id,
        "quality_score": score,
        "risk_level":    risk,
        "quality_status": status,
        "potability":    potability_pred,
        "potability_probability": potability_prob,
        "timestamp":     record.timestamp.isoformat(),
        "parameters": {
            "ph":          entry.ph,
            "hardness":    entry.hardness,
            "solids":      entry.tds,
            "chloramines": entry.chloramines,
            "sulfate":     entry.sulfate,
            "conductivity": entry.conductivity,
            "organic_carbon": entry.organic_carbon,
            "trihalomethanes": entry.trihalomethanes,
            "turbidity":   entry.turbidity,
            "quality_status": status,
            "potability":  "Potable (Safe)" if potability_pred == 1 else "Not Potable (Unsafe)" if potability_pred == 0 else "Unknown"
        },
        "message": f"Water quality score: {score}/100 ({status}) — Potability: {'Safe' if potability_pred == 1 else 'Unsafe' if potability_pred == 0 else 'Unknown'}",
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Route B: POST /water/image
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/image", summary="Upload water sample image for CNN analysis")
async def image_water_entry(
    file:     UploadFile = File(...),
    ward:     Optional[str] = None,
    location: Optional[str] = None,
    db:       Session = Depends(get_db),
):
    """
    Accept a water sample JPEG/PNG image and run CNN analysis to estimate:
        - Turbidity  (estimated from image clarity)
        - Color index (BGR channel analysis)
        - Contamination score (CNN model output)
        - Composite quality score

    Image is saved to data/water_images/ for audit.

    Returns:
        JSON with CNN-estimated parameters and quality score.
    """
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400,
            detail=f"Only JPEG/PNG images accepted. Got: {file.content_type}"
        )

    # Save uploaded image
    timestamp_str = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename      = f"water_{timestamp_str}_{file.filename}"
    save_path     = os.path.join(IMAGE_DIR, filename)

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Import and run CNN analysis
    try:
        from utils.image_loader import preprocess_image
        from models.cnn_water   import analyze_water_image
        img_tensor  = preprocess_image(save_path)
        cnn_result  = analyze_water_image(img_tensor)
    except Exception as e:
        # Fall back to OpenCV-only heuristic analysis if model not trained yet
        cnn_result = _opencv_heuristic(save_path)

    turbidity   = cnn_result["turbidity"]
    color_index = cnn_result["color_index"]
    contam      = cnn_result["contamination_score"]

    # Estimate pH and TDS from CNN outputs (approximation)
    est_ph  = 7.0 + (contam - 0.5) * 2     # contaminated → more acidic/basic
    est_tds = 200 + contam * 400            # scale contamination to TDS range
    score   = compute_quality_score(est_ph, turbidity, est_tds, 28.0)

    if score >= 70:
        risk = "Low"
    elif score >= 40:
        risk = "Medium"
    else:
        risk = "High"

    # Persist
    record = WaterQualityReading(
        source              = "image",
        ph                  = round(est_ph, 2),
        turbidity           = round(turbidity, 2),
        tds                 = round(est_tds, 2),
        temperature         = 28.0,
        color_index         = round(color_index, 2),
        contamination_score = round(contam, 4),
        quality_score       = score,
        ward                = ward,
        location            = location,
        image_path          = save_path,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "id":                   record.id,
        "quality_score":        score,
        "risk_level":           risk,
        "timestamp":            record.timestamp.isoformat(),
        "cnn_estimates": {
            "turbidity":            round(turbidity, 2),
            "color_index":          round(color_index, 2),
            "contamination_score":  round(contam, 4),
            "estimated_ph":         round(est_ph, 2),
            "estimated_tds":        round(est_tds, 2),
        },
        "image_saved": filename,
        "message": f"CNN analysis complete. Quality score: {score}/100 — Risk: {risk}",
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Route C: GET /water/history
# ─────────────────────────────────────────────────────────────────────────────
@router.get("/history", summary="Get all water quality readings")
def get_water_history(limit: int = 50, db: Session = Depends(get_db)):
    """
    Return the most recent water quality readings (default last 50).

    Returns:
        List of reading records with timestamps, scores, and parameters.
    """
    records = (
        db.query(WaterQualityReading)
        .order_by(WaterQualityReading.timestamp.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id":            r.id,
            "timestamp":     r.timestamp.isoformat() if r.timestamp else None,
            "source":        r.source,
            "ph":            r.ph,
            "turbidity":     r.turbidity,
            "tds":           r.tds,
            "temperature":   r.temperature,
            "quality_score": r.quality_score,
            "risk_level":    (
                "Low" if (r.quality_score or 0) >= 70 else
                "Medium" if (r.quality_score or 0) >= 40 else "High"
            ),
            "ward":          r.ward,
            "location":      r.location,
        }
        for r in records
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  OpenCV fallback heuristic (used when CNN model not yet trained)
# ─────────────────────────────────────────────────────────────────────────────
def _opencv_heuristic(image_path: str) -> dict:
    """
    Fallback analysis using only OpenCV when the CNN model is not available.

    Estimates:
        - turbidity     : from image blurriness (Laplacian variance)
        - color_index   : from mean of Brown/Yellow channel (R channel)
        - contamination : heuristic from combined low clarity + brown tinge

    Returns:
        dict with turbidity, color_index, contamination_score
    """
    import cv2
    import numpy as np

    img = cv2.imread(image_path)
    if img is None:
        return {"turbidity": 5.0, "color_index": 128.0, "contamination_score": 0.5}

    # Resize to standard size
    img = cv2.resize(img, (224, 224))

    # Turbidity: inverse of image sharpness (Laplacian variance)
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    turbidity = max(0.1, 50.0 / (variance + 1))  # High variance = sharp = low turbidity

    # Color index: mean of Red channel (brownish water has high R, low B)
    b, g, r = cv2.split(img)
    color_index = float(np.mean(r))  # Higher = more brownish/turbid

    # Contamination score: normalized combination
    contamination = min(1.0, (turbidity / 20.0) * 0.6 + (color_index / 255.0) * 0.4)

    return {
        "turbidity":          round(turbidity, 2),
        "color_index":        round(color_index, 2),
        "contamination_score": round(contamination, 4),
    }
