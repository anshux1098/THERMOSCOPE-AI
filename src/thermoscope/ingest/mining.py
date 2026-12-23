"""Loader for real open mining polygon/point datasets (CSV or GeoJSON).

Designed for datasets such as Maus et al. Global Mining Areas polygons,
government mineral-lease registries, or verified OSM mining exports.
Synthetic proxy records are rejected or quarantined by default.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from thermoscope.core.logging import get_logger
from thermoscope.core.regions import INDIA_BBOX, BBox
from thermoscope.db.models import SiteRecord
from thermoscope.db.repository import SqliteRepository
from thermoscope.ingest.common import (
    geojson_geometry_centroid,
    is_synthetic_proxy_record,
    parse_float,
)

logger = get_logger(__name__)


def ingest_mining_file(
    file_path: Path | str,
    repo: SqliteRepository,
    *,
    source: str = "mining_catalog",
    bbox: BBox | None = INDIA_BBOX,
) -> dict[str, Any]:
    """Import real mining polygons/points from a ``.geojson`` / ``.json`` / ``.csv`` file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Mining dataset not found: {path}")

    run_id = repo.start_ingestion_run("mining", {"path": str(path), "source": source})
    records: list[SiteRecord] = []
    skipped_synthetic = 0
    suffix = path.suffix.lower()

    try:
        if suffix in (".geojson", ".json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            features = payload.get("features", []) if isinstance(payload, dict) else []
            for idx, feat in enumerate(features):
                props = feat.get("properties") or {}
                if is_synthetic_proxy_record({"id": props.get("id", ""), "tags": props}):
                    skipped_synthetic += 1
                    continue
                centroid = geojson_geometry_centroid(feat.get("geometry"))
                if centroid is None:
                    continue
                lat, lon = centroid
                if bbox is not None and not bbox.contains(lat, lon):
                    continue
                ext_id = str(props.get("id") or props.get("MINE_ID") or f"{idx}_{lat:.5f}_{lon:.5f}")
                records.append(
                    SiteRecord(
                        external_id=ext_id,
                        source=source,
                        category="mining",
                        site_type=str(props.get("mineral") or props.get("type") or "mine"),
                        name=(str(props.get("name") or props.get("MINE_NAME") or "").strip() or None),
                        state=(str(props.get("state") or props.get("STATE") or "").strip() or None),
                        latitude=lat,
                        longitude=lon,
                        is_synthetic=False,
                        metadata={
                            k: v
                            for k, v in props.items()
                            if k in ("area_km2", "AREA", "mineral", "commodity", "operator", "status")
                        },
                    )
                )
        elif suffix == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as f:
                for idx, row in enumerate(csv.DictReader(f)):
                    if is_synthetic_proxy_record({"id": row.get("id", ""), "tags": row}):
                        skipped_synthetic += 1
                        continue
                    lat = parse_float(row.get("latitude") or row.get("lat"))
                    lon = parse_float(row.get("longitude") or row.get("lon"))
                    if lat is None or lon is None:
                        continue
                    if bbox is not None and not bbox.contains(lat, lon):
                        continue
                    ext_id = str(row.get("id") or row.get("mine_id") or f"{idx}_{lat:.5f}_{lon:.5f}")
                    records.append(
                        SiteRecord(
                            external_id=ext_id,
                            source=source,
                            category="mining",
                            site_type=str(row.get("mineral") or row.get("type") or "mine"),
                            name=(str(row.get("name") or row.get("mine_name") or "").strip() or None),
                            state=(str(row.get("state") or "").strip() or None),
                            latitude=lat,
                            longitude=lon,
                            is_synthetic=False,
                            metadata={
                                k: row[k]
                                for k in ("mineral", "commodity", "operator", "area_km2", "status")
                                if row.get(k) not in (None, "")
                            },
                        )
                    )
        else:
            raise ValueError(f"Unsupported mining dataset extension: {suffix} (expected .geojson/.json/.csv)")

        seen, affected = repo.upsert_sites(records)
        repo.finish_ingestion_run(
            run_id,
            status="completed",
            records_seen=seen,
            records_inserted=affected,
            details={"path": str(path), "skipped_synthetic": skipped_synthetic},
        )
        logger.info("Ingested mining dataset %s: seen=%d affected=%d skipped_synthetic=%d", path.name, seen, affected, skipped_synthetic)
        return {"run_id": run_id, "seen": seen, "affected": affected, "skipped_synthetic": skipped_synthetic}
    except Exception as exc:
        repo.finish_ingestion_run(
            run_id, status="failed", records_seen=0, records_inserted=0, details={"error": str(exc)}
        )
        raise
