"""
geo_utils.py – Ward resolution and GeoJSON utilities for Coimbatore District.

Coimbatore Municipal Corporation has 100 wards. This module provides:
    - resolve_ward()     : Map a location string to a known ward name
    - get_ward_geojson() : Load the dummy GeoJSON for map rendering

Ward name resolution is fuzzy-matched against a known ward list.
"""

import os
import json
import re
from typing import Optional, Dict, List


# ─────────────────────────────────────────────────────────────────────────────
#  Known Coimbatore Wards (Major areas used in sample data)
# ─────────────────────────────────────────────────────────────────────────────
KNOWN_WARDS: Dict[str, List[str]] = {
    # Ward name → list of location aliases / keywords
    "RS Puram":        ["rs puram", "rspuram", "r.s.puram"],
    "Gandhipuram":     ["gandhipuram", "gandhi puram", "gandhi"],
    "Peelamedu":       ["peelamedu", "peelamedu area", "airport road"],
    "Saibaba Colony":  ["saibaba", "saibaba colony", "sabari"],
    "Singanallur":     ["singanallur", "singa nallur"],
    "Vadavalli":       ["vadavalli", "vadaval li"],
    "Kuniyamuthur":    ["kuniyamuthur", "kuniyam", "kuyam"],
    "Podanur":         ["podanur", "podanur area"],
    "Ukkadam":         ["ukkadam", "big bazaar area", "ukada"],
    "Thudiyalur":      ["thudiyalur", "thudiyalur road"],
    "Kavundampalayam": ["kavundampalayam", "kavundampalayam area"],
    "Neelambur":       ["neelambur", "nil ambur"],
    "Ondipudur":       ["ondipudur", "ondi pudur"],
    "Rathinapuri":     ["rathinapuri", "rathina puri"],
    "Ganapathy":       ["ganapathy", "gana pathy"],
    "Sulur":           ["sulur", "defence area"],
    "Kovaipudur":      ["kovaipudur", "kovai pudur"],
    "Saravanampatti":  ["saravanampatti", "saravana m", "saravanam"],
    "Narasimhanaickenpalayam": ["narasimha", "narasimhanaicken"],
    "Othakalmandapam": ["othakalmandapam", "othakalmandapam area"],
}

# Flat reverse lookup: alias → canonical ward name
_ALIAS_MAP: Dict[str, str] = {}
for ward, aliases in KNOWN_WARDS.items():
    _ALIAS_MAP[ward.lower()] = ward
    for alias in aliases:
        _ALIAS_MAP[alias.lower()] = ward


# ─────────────────────────────────────────────────────────────────────────────
#  Ward Resolver
# ─────────────────────────────────────────────────────────────────────────────
def resolve_ward(location_text: str, default: str = "Coimbatore Central") -> str:
    """
    Resolve a free-text location string to a canonical Coimbatore ward name.

    Strategy:
        1. Exact alias lookup (case-insensitive)
        2. Substring scan of all aliases against the normalised input
        3. If no match → return default

    Args:
        location_text : Raw location string from patient record
        default       : Fallback ward if unresolvable

    Returns:
        Canonical ward name string

    Example:
        resolve_ward("Near Peelamedu hospital, CBE") → "Peelamedu"
        resolve_ward("Unknown village")              → "Coimbatore Central"
    """
    if not location_text:
        return default

    # Normalise: lowercase, strip punctuation
    norm = re.sub(r"[^\w\s]", " ", location_text.lower()).strip()

    # Exact match
    if norm in _ALIAS_MAP:
        return _ALIAS_MAP[norm]

    # Substring scan
    for alias, ward in _ALIAS_MAP.items():
        if alias in norm:
            return ward

    return default


# ─────────────────────────────────────────────────────────────────────────────
#  GeoJSON Loader
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEOJSON_PATH = os.path.join(BASE_DIR, "dashboard", "coimbatore_wards.geojson")


def get_ward_geojson() -> dict:
    """
    Load the Coimbatore ward GeoJSON file.

    Returns:
        Parsed GeoJSON dict, or an empty FeatureCollection on failure.
    """
    if not os.path.exists(GEOJSON_PATH):
        return {"type": "FeatureCollection", "features": []}
    try:
        with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️  Could not load GeoJSON: {e}")
        return {"type": "FeatureCollection", "features": []}


def get_all_ward_names() -> List[str]:
    """Return list of all known canonical ward names."""
    return sorted(KNOWN_WARDS.keys())
