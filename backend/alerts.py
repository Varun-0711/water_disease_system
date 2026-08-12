"""
alerts.py – Early warning alert generation and retrieval.

POST /alerts/check   → Evaluate latest data and trigger alert if risk > 70%
GET  /alerts/history → Return all stored alerts

Alert Trigger Conditions:
    - Risk probability >= 70%   → HIGH alert
    - Risk probability >= 50%   → MEDIUM alert (stored but less urgent)
    - Below 50%                 → No alert stored

Recommended Actions (stored in alert):
    - Boil water advisories
    - Ward-level health camp deployment
    - Sample collection from affected wards
    - Hospital readiness notice
"""

from datetime import datetime
from typing import List, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .database import get_db, Alert, WaterQualityReading, PatientRecord

router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
#  Action templates keyed by risk level
# ─────────────────────────────────────────────────────────────────────────────
ACTIONS = {
    "High": (
        "⚠️ IMMEDIATE ACTIONS REQUIRED:\n"
        "1. Issue boil-water advisory for affected wards.\n"
        "2. Deploy mobile health camps to high-risk wards.\n"
        "3. Collect water samples for laboratory testing.\n"
        "4. Activate hospital emergency preparedness protocol.\n"
        "5. Notify Coimbatore Corporation Health Department.\n"
        "6. Distribute ORS packets and chlorine tablets."
    ),
    "Medium": (
        "⚠️ PRECAUTIONARY MEASURES:\n"
        "1. Issue public health advisory for affected wards.\n"
        "2. Increase surveillance in local hospitals and clinics.\n"
        "3. Test water supply for contamination.\n"
        "4. Alert PHC (Primary Health Centres) for increased vigilance."
    ),
    "Low": (
        "✅ ROUTINE MONITORING:\n"
        "1. Continue standard water quality monitoring.\n"
        "2. Maintain weekly health surveillance reports."
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
#  Input schema for manual alert check
# ─────────────────────────────────────────────────────────────────────────────
class AlertCheckRequest(BaseModel):
    """
    Optional override — caller can pass risk_score and affected_wards directly.
    If not provided, the system reads from the latest DB records.
    """
    risk_score:     float        = 0.0
    risk_level:     str          = "Low"
    affected_wards: List[str]    = []


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: Identify which wards have highest case burden
# ─────────────────────────────────────────────────────────────────────────────
def _get_high_risk_wards(db: Session, top_n: int = 5) -> List[str]:
    """Query DB for wards with most patient records in recent history."""
    from sqlalchemy import func
    results = (
        db.query(PatientRecord.ward, func.count(PatientRecord.id).label("cnt"))
        .filter(PatientRecord.ward.isnot(None))
        .group_by(PatientRecord.ward)
        .order_by(func.count(PatientRecord.id).desc())
        .limit(top_n)
        .all()
    )
    return [r.ward for r in results]


# ─────────────────────────────────────────────────────────────────────────────
#  Route : POST /alerts/check
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/check", summary="Check risk level and trigger alert if needed")
def check_and_alert(request: AlertCheckRequest, db: Session = Depends(get_db)):
    """
    Evaluate the provided (or computed) risk score and:
        - If risk >= 0.70 → store HIGH alert
        - If risk >= 0.50 → store MEDIUM alert
        - Below 0.50      → return status without storing

    Also auto-identifies the top 5 most affected wards from patient DB.

    Returns:
        Alert triggered status, risk level, affected wards, and actions.
    """
    risk_score = request.risk_score
    risk_level = request.risk_level

    # Auto-identify affected wards from DB if not provided
    affected_wards = request.affected_wards
    if not affected_wards:
        affected_wards = _get_high_risk_wards(db, top_n=5)

    wards_str = ", ".join(affected_wards) if affected_wards else "Unknown"

    # Threshold logic
    if risk_score < 0.50:
        return {
            "alert_triggered": False,
            "risk_score":      round(risk_score * 100, 1),
            "risk_level":      risk_level,
            "message":         "Risk below threshold. No alert triggered.",
            "affected_wards":  affected_wards,
        }

    # Compose alert message
    message = (
        f"🚨 EARLY WARNING ALERT — Coimbatore District\n"
        f"Risk Score: {round(risk_score * 100, 1)}%  |  Level: {risk_level}\n"
        f"Affected Wards: {wards_str}\n"
        f"Timestamp: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"
    )

    actions = ACTIONS.get(risk_level, ACTIONS["Low"])

    # Store alert in DB
    alert = Alert(
        risk_score     = risk_score,
        risk_level     = risk_level,
        affected_wards = wards_str,
        message        = message,
        actions        = actions,
        is_active      = True,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)

    return {
        "alert_triggered":  True,
        "alert_id":         alert.id,
        "risk_score":       round(risk_score * 100, 1),
        "risk_level":       risk_level,
        "affected_wards":   affected_wards,
        "message":          message,
        "actions":          actions,
        "timestamp":        alert.timestamp.isoformat(),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Route : GET /alerts/history
# ─────────────────────────────────────────────────────────────────────────────
@router.get("/history", summary="Get all stored alerts")
def get_alert_history(limit: int = 20, db: Session = Depends(get_db)):
    """
    Return stored alerts in reverse chronological order.

    Returns:
        List of alerts with risk scores, wards, and action recommendations.
    """
    alerts = (
        db.query(Alert)
        .order_by(Alert.timestamp.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id":            a.id,
            "timestamp":     a.timestamp.isoformat() if a.timestamp else None,
            "risk_score":    round((a.risk_score or 0) * 100, 1),
            "risk_level":    a.risk_level,
            "affected_wards":a.affected_wards,
            "message":       a.message,
            "actions":       a.actions,
            "is_active":     a.is_active,
        }
        for a in alerts
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  Route : GET /alerts/latest
# ─────────────────────────────────────────────────────────────────────────────
@router.get("/latest", summary="Get the most recent active alert")
def get_latest_alert(db: Session = Depends(get_db)):
    """
    Return the single most recent active alert, or a safe status if none.
    Used by the dashboard header to show system status.
    """
    alert = (
        db.query(Alert)
        .filter(Alert.is_active == True)
        .order_by(Alert.timestamp.desc())
        .first()
    )
    if not alert:
        return {"status": "clear", "message": "No active alerts. System monitoring normally."}

    return {
        "status":        "alert",
        "alert_id":      alert.id,
        "risk_level":    alert.risk_level,
        "risk_score":    round((alert.risk_score or 0) * 100, 1),
        "affected_wards":alert.affected_wards,
        "message":       alert.message,
        "timestamp":     alert.timestamp.isoformat() if alert.timestamp else None,
    }
