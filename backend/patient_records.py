"""
patient_records.py – API routes for patient CSV ingestion and analysis.

POST /patients/upload  → accepts CSV, encodes symptoms, stores in DB
GET  /patients/summary → ward-wise case aggregation + time-series data
GET  /patients/list    → raw records with pagination

The system automatically detects these disease keywords:
    diarrhoea, cholera, typhoid, hepatitis (A/E), dysentery, gastroenteritis
"""

import io
import os
from datetime import datetime
from typing import List, Dict, Optional

import pandas as pd
from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from sqlalchemy.orm import Session

from .database import get_db, PatientRecord
from utils.symptom_encoder import encode_symptoms, detect_primary_disease
from utils.geo_utils import resolve_ward

router = APIRouter()

# ── Expected CSV columns (case-insensitive) ───────────────────────────────────
REQUIRED_COLS = {"patient_id", "age", "gender", "location", "date", "symptoms", "diagnosis", "hospital"}


# ─────────────────────────────────────────────────────────────────────────────
#  Route : POST /patients/upload
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/upload", summary="Upload patient records CSV")
async def upload_patients(
    file: UploadFile = File(...),
    db:   Session    = Depends(get_db),
):
    """
    Accept a CSV file with patient records, encode symptoms, detect disease
    keywords, and store each row in the database.

    CSV must have columns:
        patient_id, age, gender, location, date, symptoms, diagnosis, hospital

    Returns:
        Summary of ingested records, disease breakdown, and ward aggregation.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    # Read CSV into DataFrame
    contents = await file.read()
    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {e}")

    # Normalize column names to lowercase
    df.columns = [c.strip().lower() for c in df.columns]

    # Validate required columns
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required columns: {missing}. "
                   f"Found: {list(df.columns)}"
        )

    # Fill NaN with empty strings for text columns
    text_cols = ["symptoms", "diagnosis", "location", "gender", "hospital"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    inserted      = 0
    disease_count = {}  # Track disease type totals for response

    for _, row in df.iterrows():
        symptoms_text = str(row.get("symptoms", ""))
        diagnosis     = str(row.get("diagnosis", ""))

        # Encode symptoms → comma-separated detected disease flags
        flags        = encode_symptoms(symptoms_text + " " + diagnosis)
        disease_type = detect_primary_disease(symptoms_text + " " + diagnosis)

        # Update disease count
        if disease_type:
            disease_count[disease_type] = disease_count.get(disease_type, 0) + 1

        # Resolve ward from location string
        ward = resolve_ward(str(row.get("location", "")))

        record = PatientRecord(
            patient_id    = str(row.get("patient_id", "")),
            age           = int(row["age"]) if str(row.get("age", "")).isdigit() else None,
            gender        = str(row.get("gender", ""))[:10],
            location      = str(row.get("location", ""))[:200],
            date          = str(row.get("date", ""))[:20],
            symptoms      = symptoms_text[:1000],
            diagnosis     = diagnosis[:200],
            hospital      = str(row.get("hospital", ""))[:200],
            symptom_flags = flags,
            ward          = ward,
            disease_type  = disease_type,
        )
        db.add(record)
        inserted += 1

    db.commit()

    return {
        "status":          "success",
        "records_inserted": inserted,
        "disease_breakdown": disease_count,
        "message": f"Ingested {inserted} patient records successfully.",
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Route : GET /patients/summary
# ─────────────────────────────────────────────────────────────────────────────
@router.get("/summary", summary="Ward-wise case counts and time-series")
def get_patient_summary(db: Session = Depends(get_db)):
    """
    Aggregate all patient records into:
        1. ward_summary : { ward_name: total_case_count }
        2. disease_summary : { disease_type: count }
        3. daily_series : [ { date, count } ] sorted chronologically

    Used by the dashboard to render bar charts and trend lines.
    """
    records = db.query(PatientRecord).all()

    if not records:
        return {
            "total_records": 0,
            "ward_summary": {},
            "disease_summary": {},
            "daily_series": []
        }

    # Ward aggregation
    ward_counts: Dict[str, int] = {}
    disease_counts: Dict[str, int] = {}
    date_counts: Dict[str, int] = {}

    for r in records:
        ward = r.ward or "Unknown"
        ward_counts[ward] = ward_counts.get(ward, 0) + 1

        dtype = r.disease_type or "Unspecified"
        disease_counts[dtype] = disease_counts.get(dtype, 0) + 1

        date = r.date or "Unknown"
        date_counts[date] = date_counts.get(date, 0) + 1

    # Sort daily series by date
    daily_series = [
        {"date": d, "count": c}
        for d, c in sorted(date_counts.items())
    ]

    return {
        "total_records":    len(records),
        "ward_summary":     ward_counts,
        "disease_summary":  disease_counts,
        "daily_series":     daily_series,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Route : GET /patients/list
# ─────────────────────────────────────────────────────────────────────────────
@router.get("/list", summary="Paginated list of all patient records")
def list_patients(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    """
    Return a paginated list of all stored patient records.
    Useful for audit and CSV export in the dashboard.
    """
    records = db.query(PatientRecord).offset(skip).limit(limit).all()
    return [
        {
            "id":           r.id,
            "patient_id":   r.patient_id,
            "age":          r.age,
            "gender":       r.gender,
            "location":     r.location,
            "date":         r.date,
            "diagnosis":    r.diagnosis,
            "disease_type": r.disease_type,
            "ward":         r.ward,
            "symptom_flags":r.symptom_flags,
        }
        for r in records
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  Route : DELETE /patients/clear
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/clear", summary="Clear all patient records")
def clear_patients(db: Session = Depends(get_db)):
    """
    Delete all stored patient records from the database.
    """
    try:
        count = db.query(PatientRecord).delete()
        db.commit()
        return {
            "status": "success",
            "records_deleted": count,
            "message": f"Successfully cleared {count} patient records."
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to clear records: {e}")
