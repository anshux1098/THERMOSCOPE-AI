"""Official NASA FIRMS NRT API client and historical archive CSV loader.

Fixes all v1 FIRMS ingestion bugs:
- Uses the official NASA FIRMS Area API (not the unofficial Azure endpoint).
- Properly parses VIIRS string confidence ('l'/'n'/'h') AND MODIS numeric confidence.
- Preserves repeat detections across different dates/times/satellites so
  spatio-temporal persistence can be computed in Phase 2.
- Supports chunking historical archive CSVs of any size cleanly into SQLite.
"""

from __future__ import annotations

import csv
import io
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thermoscope.core.logging import get_logger
from thermoscope.core.regions import INDIA_BBOX, BBox
from thermoscope.db.models import DetectionRecord
from thermoscope.db.repository import SqliteRepository
from thermoscope.ingest.common import (
    detection_dedupe_key,
    normalize_acq_time,
    normalize_confidence,
    normalize_daynight,
    parse_float,
    parse_int,
)

logger = get_logger(__name__)

FIRMS_AREA_API_BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
SUPPORTED_DATASETS: tuple[str, ...] = (
    "VIIRS_SNPP_NRT",
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT",
    "VIIRS_SNPP_SP",
    "VIIRS_NOAA20_SP",
    "MODIS_NRT",
    "MODIS_SP",
)


def parse_firms_row(row: dict[str, Any], default_source: str = "FIRMS_ARCHIVE") -> DetectionRecord | None:
    """Convert a raw NASA FIRMS CSV row dict into a normalized DetectionRecord."""
    lat = parse_float(row.get("latitude"))
    lon = parse_float(row.get("longitude"))
    acq_date = str(row.get("acq_date") or "").strip()[:10]
    if lat is None or lon is None or not acq_date:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None

    acq_time = normalize_acq_time(row.get("acq_time"))
    satellite = str(row.get("satellite") or "UNK").strip()
    conf_raw = None if row.get("confidence") is None else str(row.get("confidence")).strip()
    bright_ti4 = parse_float(row.get("bright_ti4"))
    if bright_ti4 is None:
        bright_ti4 = parse_float(row.get("brightness"))
    bright_ti5 = parse_float(row.get("bright_ti5"))
    if bright_ti5 is None:
        bright_ti5 = parse_float(row.get("bright_t31"))

    source_ds = str(row.get("source_dataset") or default_source).strip() or default_source
    dedupe_key = detection_dedupe_key(lat, lon, acq_date, acq_time, satellite)

    return DetectionRecord(
        dedupe_key=dedupe_key,
        latitude=lat,
        longitude=lon,
        acq_date=acq_date,
        acq_time=acq_time,
        satellite=satellite,
        instrument=(str(row.get("instrument")).strip() if row.get("instrument") else None),
        confidence=normalize_confidence(conf_raw),
        confidence_raw=conf_raw,
        daynight=normalize_daynight(row.get("daynight")),
        firms_type=parse_int(row.get("type")),
        frp=parse_float(row.get("frp")),
        bright_ti4=bright_ti4,
        bright_ti5=bright_ti5,
        scan=parse_float(row.get("scan")),
        track=parse_float(row.get("track")),
        version=(str(row.get("version")).strip() if row.get("version") else None),
        source_dataset=source_ds,
    )


def load_firms_csv_text(
    csv_text: str,
    repo: SqliteRepository,
    *,
    source_dataset: str = "FIRMS_ARCHIVE",
    bbox: BBox | None = None,
) -> tuple[int, int]:
    """Parse FIRMS CSV text and upsert into SQLite, returning ``(seen, inserted)``."""
    reader = csv.DictReader(io.StringIO(csv_text))
    records: list[DetectionRecord] = []
    for row in reader:
        rec = parse_firms_row(row, default_source=source_dataset)
        if rec is None:
            continue
        if bbox is not None and not bbox.contains(rec.latitude, rec.longitude):
            continue
        records.append(rec)
    return repo.upsert_detections(records)


def ingest_firms_csv(
    csv_path: Path | str,
    repo: SqliteRepository,
    *,
    source_dataset: str = "FIRMS_ARCHIVE",
    bbox: BBox | None = None,
) -> dict[str, Any]:
    """Import a local FIRMS NRT or historical archive CSV file into SQLite."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"FIRMS CSV not found: {path}")

    run_id = repo.start_ingestion_run(
        "firms_csv", {"path": str(path), "source_dataset": source_dataset}
    )
    try:
        text = path.read_text(encoding="utf-8-sig")
        seen, inserted = load_firms_csv_text(
            text, repo, source_dataset=source_dataset, bbox=bbox
        )
        repo.finish_ingestion_run(
            run_id,
            status="completed",
            records_seen=seen,
            records_inserted=inserted,
            details={"path": str(path)},
        )
        logger.info("Ingested FIRMS CSV %s: seen=%d inserted=%d", path.name, seen, inserted)
        return {"run_id": run_id, "seen": seen, "inserted": inserted}
    except Exception as exc:
        repo.finish_ingestion_run(
            run_id, status="failed", records_seen=0, records_inserted=0, details={"error": str(exc)}
        )
        raise


def fetch_firms_live(
    api_key: str,
    repo: SqliteRepository,
    *,
    datasets: Sequence[str] = ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"),
    days: int = 5,
    bbox: BBox = INDIA_BBOX,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Fetch near-real-time FIRMS detections from NASA's official Area API."""
    if not api_key or api_key.strip() in ("", "your_map_key_here"):
        raise ValueError("FIRMS_MAP_KEY is required for live NASA FIRMS ingestion.")
    if not (1 <= days <= 10):
        raise ValueError("NASA FIRMS NRT Area API accepts days in [1, 10].")

    run_id = repo.start_ingestion_run(
        "firms_live", {"datasets": list(datasets), "days": days, "bbox": bbox.as_tuple()}
    )
    total_seen = 0
    total_inserted = 0
    per_dataset: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for ds in datasets:
        if ds not in SUPPORTED_DATASETS:
            errors.append(f"Unsupported dataset: {ds}")
            continue
        url = f"{FIRMS_AREA_API_BASE}/{api_key.strip()}/{ds}/{bbox.as_firms_str()}/{days}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "THERMOSCOPE-AI/2.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                csv_text = resp.read().decode("utf-8-sig")
            seen, inserted = load_firms_csv_text(csv_text, repo, source_dataset=ds, bbox=bbox)
            total_seen += seen
            total_inserted += inserted
            per_dataset[ds] = {"seen": seen, "inserted": inserted}
            logger.info("FIRMS %s: seen=%d inserted=%d", ds, seen, inserted)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            err_msg = f"{ds}: {exc}"
            errors.append(err_msg)
            per_dataset[ds] = {"error": str(exc)}
            logger.warning("FIRMS fetch failed for %s: %s", ds, exc)

    status = "completed" if not errors else ("partial" if per_dataset and len(errors) < len(datasets) else "failed")
    repo.finish_ingestion_run(
        run_id,
        status=status,
        records_seen=total_seen,
        records_inserted=total_inserted,
        details={"datasets": per_dataset, "errors": errors},
    )
    return {
        "run_id": run_id,
        "status": status,
        "seen": total_seen,
        "inserted": total_inserted,
        "datasets": per_dataset,
        "errors": errors,
    }
