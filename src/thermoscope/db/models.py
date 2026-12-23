"""Domain record dataclasses shared by db, ingest, geo, and API layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DetectionRecord:
    """Normalized satellite thermal detection (FIRMS VIIRS/MODIS)."""

    dedupe_key: str
    latitude: float
    longitude: float
    acq_date: str
    acq_time: str
    satellite: str
    confidence: str
    source_dataset: str
    frp: float | None = None
    bright_ti4: float | None = None
    bright_ti5: float | None = None
    scan: float | None = None
    track: float | None = None
    instrument: str | None = None
    confidence_raw: str | None = None
    daynight: str | None = None
    firms_type: int | None = None
    version: str | None = None


@dataclass(frozen=True)
class SiteRecord:
    """Normalized spatial reference site (OSM, mining, gas flaring, etc.)."""

    external_id: str
    source: str
    category: str
    latitude: float
    longitude: float
    site_type: str | None = None
    name: str | None = None
    state: str | None = None
    is_synthetic: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LandcoverTileRecord:
    """Registered landcover raster tile metadata."""

    source: str
    tile_name: str
    path: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    resolution_m: float | None = None
    year: int | None = None


@dataclass(frozen=True)
class AnalystReviewRecord:
    """Human analyst label submitted for a detection."""

    detection_id: int
    reviewer: str
    label: str
    confidence_note: str | None = None
    notes: str | None = None
