"""Strict Pydantic v2 request/response schemas for the FastAPI v2 API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CanonicalLabel = Literal[
    "industrial_fire",
    "gas_flare",
    "mining_activity",
    "agricultural_burn",
    "forest_natural_fire",
    "industrial_process_heat",
    "unclassified",
]


class DetectionInput(BaseModel):
    """Validated satellite thermal detection input for on-demand analysis."""

    latitude: float = Field(..., ge=-90.0, le=90.0, description="WGS84 latitude.")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="WGS84 longitude.")
    frp: float = Field(..., ge=0.0, description="Fire Radiative Power in MW (>= 0).")
    bright_ti4: float = Field(..., gt=0.0, lt=1000.0, description="I4 brightness temp (K).")
    bright_ti5: float | None = Field(None, gt=0.0, lt=1000.0, description="I5 brightness temp (K).")
    acq_date: str = Field(..., min_length=10, max_length=10, pattern=r"^\d{4}-\d{2}-\d{2}$")
    acq_time: str = Field("0000", max_length=8)
    satellite: str = Field("UNKNOWN", max_length=32)
    daynight: Literal["D", "N"] | None = None
    confidence: Literal["high", "nominal", "low"] = "nominal"
    firms_type: int | None = None


class BatchAnalysisRequest(BaseModel):
    """Request envelope for ``POST /api/v1/analysis/batch``."""

    detections: list[DetectionInput] = Field(..., min_length=1, max_length=500)


class ReviewCreateRequest(BaseModel):
    """Request body for submitting a human gold-label review."""

    detection_id: int = Field(..., gt=0)
    reviewer: str = Field(..., min_length=1, max_length=120)
    label: CanonicalLabel
    confidence_note: str | None = Field(None, max_length=200)
    notes: str | None = Field(None, max_length=2000)


class FirmsIngestRequest(BaseModel):
    """Admin request to trigger an on-demand NASA FIRMS NRT poll."""

    days: int = Field(5, ge=1, le=10)
    datasets: list[str] | None = None
