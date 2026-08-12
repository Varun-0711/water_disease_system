"""
symptom_encoder.py – Disease keyword detection and symptom encoding.

Detects the following water-borne disease indicators from free-text:
    - Diarrhoea / Diarrhea
    - Cholera
    - Typhoid / Typhoid Fever
    - Hepatitis A / Hepatitis E
    - Dysentery (Amoebic / Bacillary)
    - Gastroenteritis
    - Jaundice (proxy for Hepatitis E)
    - Vomiting / Nausea (general GI symptoms)

Usage:
    from utils.symptom_encoder import encode_symptoms, detect_primary_disease
    
    flags   = encode_symptoms("patient has diarrhoea and vomiting")
    # → "diarrhoea,gastro_symptom"
    
    primary = detect_primary_disease("diagnosed with typhoid fever")
    # → "Typhoid"
"""

import re
from typing import List, Optional


# ─────────────────────────────────────────────────────────────────────────────
#  Keyword Dictionary
# ─────────────────────────────────────────────────────────────────────────────
DISEASE_KEYWORDS = {
    "diarrhoea": [
        "diarrhoea", "diarrhea", "loose stools", "loose motion",
        "watery stool", "frequent stools", "bloody diarrhoea",
    ],
    "cholera": [
        "cholera", "vibrio", "rice water stool", "severe dehydration",
        "acute dehydrating diarrhoea",
    ],
    "typhoid": [
        "typhoid", "enteric fever", "salmonella typhi", "typhoid fever",
        "prolonged fever", "rose spots", "bradycardia",
    ],
    "hepatitis": [
        "hepatitis", "hepatitis a", "hepatitis e", "jaundice",
        "liver inflammation", "icteric", "yellow eyes", "dark urine",
        "hav", "hev",
    ],
    "dysentery": [
        "dysentery", "amoebic dysentery", "bacillary dysentery",
        "bloody stool", "mucus in stool", "shigella", "entamoeba",
    ],
    "gastroenteritis": [
        "gastroenteritis", "gastro", "stomach flu", "food poisoning",
        "nausea", "vomiting", "abdominal cramp", "abdominal pain",
        "stomach ache", "bowel infection",
    ],
}

# Priority order for primary disease determination (most specific first)
DISEASE_PRIORITY = ["cholera", "typhoid", "hepatitis", "dysentery", "diarrhoea", "gastroenteritis"]


# ─────────────────────────────────────────────────────────────────────────────
#  Core Functions
# ─────────────────────────────────────────────────────────────────────────────
def _normalize(text: str) -> str:
    """Lowercase and strip punctuation for robust keyword matching."""
    return re.sub(r"[^\w\s]", " ", text.lower())


def encode_symptoms(text: str) -> str:
    """
    Scan free-text symptoms/diagnosis for disease keywords.

    Args:
        text : Combined symptoms + diagnosis text string

    Returns:
        Comma-separated string of detected disease categories.
        Returns "unspecified" if no keywords found.

    Example:
        encode_symptoms("patient has severe diarrhoea and dehydration")
        → "diarrhoea"
    """
    if not text or not text.strip():
        return "unspecified"

    normalized = _normalize(text)
    detected   = []

    for disease, keywords in DISEASE_KEYWORDS.items():
        for kw in keywords:
            if kw in normalized:
                if disease not in detected:
                    detected.append(disease)
                break  # Found one keyword for this disease — move on

    return ",".join(detected) if detected else "unspecified"


def detect_primary_disease(text: str) -> Optional[str]:
    """
    Determine the most likely primary disease from text.

    Uses priority order: cholera > typhoid > hepatitis > dysentery > diarrhoea > gastroenteritis

    Args:
        text : Combined symptoms + diagnosis string

    Returns:
        Primary disease name (capitalised) or None if undetectable.

    Example:
        detect_primary_disease("acute cholera with rice water stool")
        → "Cholera"
    """
    if not text or not text.strip():
        return None

    flags = encode_symptoms(text)
    if flags == "unspecified":
        return None

    detected_set = set(flags.split(","))

    for disease in DISEASE_PRIORITY:
        if disease in detected_set:
            return disease.title()  # e.g. "cholera" → "Cholera"

    return None


def get_disease_risk_weight(disease: Optional[str]) -> float:
    """
    Return a risk weight for each disease type (used in composite risk scoring).

    Weights reflect:
        - Severity of disease
        - Ease of waterborne transmission
        - Historical outbreak potential in South India

    Returns:
        Float 0–1 risk weight
    """
    WEIGHTS = {
        "Cholera":        1.0,
        "Typhoid":        0.85,
        "Hepatitis":      0.75,
        "Dysentery":      0.70,
        "Diarrhoea":      0.60,
        "Gastroenteritis":0.45,
        None:             0.30,
    }
    return WEIGHTS.get(disease, 0.30)
