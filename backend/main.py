"""
main.py – FastAPI application entry point.

Registers all API routers:
    /water   → water quality endpoints
    /patients → patient record endpoints
    /predict  → risk prediction endpoint
    /alerts   → alert check and history
    /gan      → GAN simulation endpoint

Run with:
    uvicorn backend.main:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys, os

# Ensure project root is on sys.path so `utils.*` and `models.*` can be found
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Import all sub-routers ────────────────────────────────────────────────────
from .water_quality    import router as water_router
from .patient_records  import router as patient_router
from .risk_prediction  import router as risk_router
from .alerts           import router as alert_router

# ── Import database setup ─────────────────────────────────────────────────────
from .database import create_tables

# ── Create FastAPI app ────────────────────────────────────────────────────────
app = FastAPI(
    title="Water-Borne Disease Early Warning System",
    description=(
        "GAN-based outbreak prediction system for Coimbatore District. "
        "Integrates water quality analysis, patient records, and risk prediction."
    ),
    version="1.0.0",
    docs_url="/docs",      # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc",    # ReDoc UI at http://localhost:8000/redoc
)

# ── CORS – allow Streamlit frontend (port 8501) to call FastAPI (port 8000) ───
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "http://0.0.0.0:8501", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup event: create DB tables if they don't exist ───────────────────────
@app.on_event("startup")
def startup_event():
    """Called once when the server starts. Ensures DB schema is ready."""
    create_tables()
    print("Database tables created / verified.")


# ── Health check endpoint ─────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health_check():
    """Simple liveness probe — returns server status."""
    return {
        "status": "running",
        "system": "GAN Water-Borne Disease Early Warning System",
        "location": "Coimbatore District, Tamil Nadu",
    }


# ── Register routers ──────────────────────────────────────────────────────────
app.include_router(water_router,   prefix="/water",    tags=["Water Quality"])
app.include_router(patient_router, prefix="/patients", tags=["Patient Records"])
app.include_router(risk_router,    prefix="/predict",  tags=["Risk Prediction"])
app.include_router(alert_router,   prefix="/alerts",   tags=["Alerts"])
