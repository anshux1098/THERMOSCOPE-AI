"""Loader for gas flaring catalogs (World Bank Global Gas Flaring / VIIRS Nightfire)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from thermoscope.core.logging import get_logger
from thermoscope.core.regions import INDIA_BBOX, BBox
from thermoscope.db.models import SiteRecord
from thermoscope.db.repository import SqliteRepository
from thermoscope.ingest.common import geojson_geometry_centroid, parse_float

logger = get_logger(__name__)


def _pick(d: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in d and d[key] not in (None, ""):
            return d[key]
    lower_map = {k.lower(): v for k, v in d.items()}
    for key in keys:
        val = lower_map.get(key.lower())
        if val not in (None, ""):
            return val
    return None


def ingest_flaring_file(
    file_path: Path | str,
    repo: SqliteRepository,
    *,
    source: str = "gas_flaring_catalog",
    bbox: BBox | None = INDIA_BBOX,
) -> dict[str, Any]:
    """Import flare sites from World Bank / EOG VIIRS Nightfire CSV or GeoJSON."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Gas flaring catalog not found: {path}")

    run_id = repo.start_ingestion_run("flaring", {"path": str(path), "source": source})
    records: list[SiteRecord] = []
    suffix = path.suffix.lower()

    try:
        items: list[tuple[dict[str, Any], float | None, float | None]] = []
        if suffix == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    lat = parse_float(_pick(row, "latitude", "lat", "Lat_DD"))
                    lon = parse_float(_pick(row, "longitude", "lon", "Lon_DD"))
                    items.append((row, lat, lon))
        elif suffix in (".geojson", ".json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for feat in payload.get("features", []) if isinstance(payload, dict) else []:
                props = feat.get("properties") or {}
                centroid = geojson_geometry_centroid(feat.get("geometry"))
                lat, lon = centroid if centroid else (None, None)
                items.append((props, lat, lon))
        else:
            raise ValueError(f"Unsupported flaring catalog extension: {suffix}")

        for idx, (props, lat, lon) in enumerate(items):
            if lat is None or lon is None:
                continue
            if bbox is not None and not bbox.contains(lat, lon):
                continue
            ext_id = str(_pick(props, "id", "flare_id", "catalog_id", "ISO_Code") or f"flare_{idx}_{lat:.5f}_{lon:.5f}")
            name = _pick(props, "name", "facility", "field_name", "site_name")
            state = _pick(props, "state", "region", "country", "Country Name")
            metadata: dict[str, Any] = {}
            for meta_key, aliases in (
                ("flare_volume_bcm", ("bcm", "BCM", "avg_flaring_bcm")),
                ("temp_k", ("temp_k", "Temp_BB", "avg_temp_k")),
                ("year", ("year", "Year")),
                ("detection_count", ("detection_count", "n_obs", "Clear_Obs")),
                ("flare_type", ("type", "flare_type", "Type")),
            ):
                val = _pick(props, *aliases)
                if val is not None:
                    metadata[meta_key] = val

            records.append(
                SiteRecord(
                    external_id=ext_id,
                    source=source,
                    category="oil_gas",
                    site_type="gas_flare",
                    name=str(name).strip() if name else None,
                    state=str(state).strip() if state else None,
                    latitude=lat,
                    longitude=lon,
                    is_synthetic=False,
                    metadata=metadata,
                )
            )

        seen, affected = repo.upsert_sites(records)
        repo.finish_ingestion_run(
            run_id, status="completed", records_seen=seen, records_inserted=affected, details={"path": str(path)}
        )
        logger.info("Ingested gas flaring catalog %s: seen=%d affected=%d", path.name, seen, affected)
        return {"run_id": run_id, "seen": seen, "affected": affected}
    except Exception as exc:
        repo.finish_ingestion_run(
            run_id, status="failed", records_seen=0, records_inserted=0, details={"error": str(exc)}
        )
        raise
