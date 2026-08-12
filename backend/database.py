"""
database.py – SQLAlchemy ORM models and SQLite engine setup.

Tables:
    - WaterQualityReading  : stores image-based and manual water quality data
    - PatientRecord        : stores ingested patient CSV rows
    - Alert                : stores triggered early-warning alerts

The database file is created at the project root as `water.db`.
"""

import os
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, Float, String, DateTime, Text, Boolean
)
from sqlalchemy.orm import declarative_base, sessionmaker

# ── Database file path (sits at project root) ─────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "water.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

# ── Engine & Session ──────────────────────────────────────────────────────────
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},  # Required for SQLite + FastAPI
    echo=False,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ── Base class for all ORM models ─────────────────────────────────────────────
Base = declarative_base()


# ─────────────────────────────────────────────────────────────────────────────
#  Table 1 : Water Quality Reading
# ─────────────────────────────────────────────────────────────────────────────
class WaterQualityReading(Base):
    """
    Stores one water quality measurement (from image OR manual entry).
    
    Fields:
        source      : 'image' or 'manual'
        ph          : pH value (0–14)
        turbidity   : NTU value
        tds         : Total Dissolved Solids (mg/L)
        temperature : Celsius
        color_index : Estimated from image (0–255 scale)
        contamination_score : CNN output (0–1)
        quality_score : Composite score (0–100, higher = cleaner)
        ward        : Coimbatore ward name
        location    : Free-text location tag
        image_path  : File path if image-based
    """
    __tablename__ = "water_quality"

    id                   = Column(Integer, primary_key=True, index=True)
    timestamp            = Column(DateTime, default=datetime.utcnow)
    source               = Column(String(10), default="manual")   # 'image'|'manual'
    ph                   = Column(Float, nullable=True)
    turbidity            = Column(Float, nullable=True)
    tds                  = Column(Float, nullable=True)
    temperature          = Column(Float, nullable=True)
    color_index          = Column(Float, nullable=True)
    contamination_score  = Column(Float, nullable=True)
    quality_score        = Column(Float, nullable=True)
    ward                 = Column(String(100), nullable=True)
    location             = Column(String(200), nullable=True)
    image_path           = Column(String(300), nullable=True)

    # New fields for water potability model
    hardness             = Column(Float, nullable=True)
    solids               = Column(Float, nullable=True)
    chloramines          = Column(Float, nullable=True)
    sulfate              = Column(Float, nullable=True)
    conductivity         = Column(Float, nullable=True)
    organic_carbon       = Column(Float, nullable=True)
    trihalomethanes      = Column(Float, nullable=True)
    potability           = Column(Integer, nullable=True)
    potability_probability = Column(Float, nullable=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Table 2 : Patient Record
# ─────────────────────────────────────────────────────────────────────────────
class PatientRecord(Base):
    """
    Stores one patient record row from an uploaded CSV.

    Fields match the required CSV schema:
        patient_id, age, gender, location, date, symptoms,
        diagnosis, hospital

    Derived fields added during ingestion:
        symptom_flags : comma-separated detected disease keywords
        ward          : resolved from location
        disease_type  : primary detected disease
    """
    __tablename__ = "patient_records"

    id            = Column(Integer, primary_key=True, index=True)
    patient_id    = Column(String(50))
    age           = Column(Integer, nullable=True)
    gender        = Column(String(10), nullable=True)
    location      = Column(String(200), nullable=True)
    date          = Column(String(20), nullable=True)
    symptoms      = Column(Text, nullable=True)
    diagnosis     = Column(String(200), nullable=True)
    hospital      = Column(String(200), nullable=True)
    symptom_flags = Column(String(300), nullable=True)  # 'diarrhoea,typhoid'
    ward          = Column(String(100), nullable=True)
    disease_type  = Column(String(100), nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
#  Table 3 : Alert
# ─────────────────────────────────────────────────────────────────────────────
class Alert(Base):
    """
    Stores a triggered early-warning alert when risk_score > 0.70.

    Fields:
        risk_score    : float 0–1
        risk_level    : 'Low' | 'Medium' | 'High'
        affected_wards: JSON-like comma-separated ward names
        message       : Human-readable alert text
        actions       : Recommended actions text
        is_active     : Whether alert is still active
    """
    __tablename__ = "alerts"

    id             = Column(Integer, primary_key=True, index=True)
    timestamp      = Column(DateTime, default=datetime.utcnow)
    risk_score     = Column(Float)
    risk_level     = Column(String(20))
    affected_wards = Column(Text, nullable=True)
    message        = Column(Text)
    actions        = Column(Text, nullable=True)
    is_active      = Column(Boolean, default=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def create_tables():
    """Create all tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """
    FastAPI dependency — yields a database session and ensures
    it is closed after the request completes.
    
    Usage in routes:
        db: Session = Depends(get_db)
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
