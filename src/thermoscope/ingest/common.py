"""Shared normalization helpers for all ingestion adapters."""

from __future__ import annotations

import math
from typing import Any


def parse_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def parse_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def normalize_confidence(raw: Any) -> str:
    """Normalize VIIRS ('l'/'n'/'h') and MODIS (0-100) confidence values."""
    if raw is None or str(raw).strip() == "":
        return "nominal"
    text = str(raw).strip().lower()
    if text in ("h", "high"):
        return "high"
    if text in ("n", "nominal", "med", "medium"):
        return "nominal"
    if text in ("l", "low"):
        return "low"
    score = parse_float(text)
    if score is not None:
        if score >= 80.0:
            return "high"
        if score >= 30.0:
            return "nominal"
        return "low"
    return "nominal"


def normalize_daynight(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if text in ("D", "DAY"):
        return "D"
    if text in ("N", "NIGHT"):
        return "N"
    return None


def normalize_acq_time(raw: Any) -> str:
    """Normalize FIRMS HHMM acquisition time to zero-padded 4-char string."""
    if raw is None or str(raw).strip() == "":
        return "0000"
    digits = "".join(ch for ch in str(raw).split(".")[0] if ch.isdigit())
    if not digits:
        return "0000"
    return digits.zfill(4)[:4]


def detection_dedupe_key(
    latitude: float,
    longitude: float,
    acq_date: str,
    acq_time: str,
    satellite: str,
) -> str:
    """Unique pass key — preserves repeat detections on different dates/times/satellites."""
    return f"{latitude:.5f}|{longitude:.5f}|{acq_date.strip()}|{acq_time.strip()}|{satellite.strip().upper()}"


def classify_osm_tags(tags: dict[str, Any]) -> tuple[str | None, str | None]:
    """Map raw OSM tags to ``(category, site_type)`` in the canonical 7-category taxonomy."""
    if tags.get("natural") == "volcano":
        return None, "volcano"
    if tags.get("power") == "plant":
        return "power_plant", "power_plant"
    if tags.get("industrial") == "refinery":
        return "refinery", "refinery"
    if tags.get("industrial") in ("oil", "gas") or tags.get("resource") in ("oil", "gas"):
        return "oil_gas", "oil_gas"
    if (
        tags.get("landuse") == "quarry"
        or tags.get("resource") in ("coal", "iron", "bauxite", "limestone", "granite", "mica", "copper")
        or tags.get("industrial") in ("mine", "mining", "quarry")
        or "mining" in tags
        or tags.get("man_made") in ("mineshaft", "mine_shaft")
        or tags.get("historic") == "mine"
    ):
        return "mining", "mining"
    ind = tags.get("industrial", "")
    if ind in ("factory", "manufacturing", "works", "chemical") or tags.get("man_made") == "works":
        return "industry", "factory"
    if tags.get("landuse") == "industrial":
        return "industry", "industrial_zone"
    if (
        tags.get("landuse") in ("forest", "wood")
        or tags.get("natural") in ("wood", "tree_row", "scrub", "heath")
        or tags.get("boundary") == "forest"
    ):
        return "forest", "forest"
    if tags.get("landuse") in (
        "farmland",
        "farm",
        "orchard",
        "meadow",
        "vineyard",
        "crop",
        "greenhouse",
        "allotments",
        "paddy",
    ):
        return "agriculture", "agriculture"
    return None, None


def site_type_to_category(site_type: str | None) -> str | None:
    """Fallback mapper for legacy cached records missing explicit category."""
    if not site_type:
        return None
    mapping = {
        "refinery": "refinery",
        "oil_gas": "oil_gas",
        "mining": "mining",
        "power_plant": "power_plant",
        "power_infrastructure": "power_plant",
        "factory": "industry",
        "industrial_zone": "industry",
        "other_industrial": "industry",
        "forest": "forest",
        "agriculture": "agriculture",
        "cropland": "agriculture",
    }
    return mapping.get(site_type.strip().lower())


def is_synthetic_proxy_record(raw: dict[str, Any]) -> bool:
    """Detect legacy hardcoded mining proxy coordinates so they stay quarantined."""
    raw_id = str(raw.get("id", ""))
    tags = raw.get("tags") or {}
    desc = str(tags.get("description", "")).lower()
    return (
        bool(raw.get("is_synthetic"))
        or bool(raw.get("is_demo"))
        or raw_id.startswith("synth_")
        or "synthetic proxy" in desc
    )


def geojson_geometry_centroid(geometry: dict[str, Any] | None) -> tuple[float, float] | None:
    """Compute a lightweight WGS84 representative ``(lat, lon)`` for Point/Polygon/MultiPolygon."""
    if not geometry or "type" not in geometry:
        return None
    gtype = geometry["type"]
    coords = geometry.get("coordinates")
    if not coords:
        return None

    if gtype == "Point":
        lon, lat = coords[0], coords[1]
        return float(lat), float(lon)

    ring: list[list[float]] = []
    if gtype == "Polygon" and coords[0]:
        ring = coords[0]
    elif gtype == "MultiPolygon" and coords[0] and coords[0][0]:
        ring = coords[0][0]
    elif gtype == "LineString":
        ring = coords
    else:
        return None

    lons = [float(pt[0]) for pt in ring if len(pt) >= 2]
    lats = [float(pt[1]) for pt in ring if len(pt) >= 2]
    if not lats or not lons:
        return None
    return sum(lats) / len(lats), sum(lons) / len(lons)
