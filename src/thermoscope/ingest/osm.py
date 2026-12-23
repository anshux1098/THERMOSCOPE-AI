"""OpenStreetMap Overpass fetcher and legacy/versioned cache importer.

Fixes all v1 OSM bugs:
- Uses ``core.regions.INDIA_STATES`` (no swapped/degenerate/Europe bboxes).
- Auto-tiles large states to avoid Overpass timeouts.
- Handles both legacy bare-list JSON caches and versioned ``{"sites": [...]}`` caches.
- Automatically tags legacy ``synth_*`` mining proxies with ``is_synthetic=True``.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from thermoscope.core.logging import get_logger
from thermoscope.core.regions import INDIA_STATES, BBox, tile_bbox
from thermoscope.db.models import SiteRecord
from thermoscope.db.repository import SqliteRepository
from thermoscope.ingest.common import (
    classify_osm_tags,
    is_synthetic_proxy_record,
    parse_float,
    site_type_to_category,
)

logger = get_logger(__name__)

OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)


def _normalize_osm_dict(raw: dict[str, Any], *, default_source: str = "osm") -> SiteRecord | None:
    lat = parse_float(raw.get("lat") if "lat" in raw else raw.get("latitude"))
    lon = parse_float(raw.get("lon") if "lon" in raw else raw.get("longitude"))
    if lat is None or lon is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None

    tags = raw.get("tags") or {}
    category, inferred_type = classify_osm_tags(tags)
    if category is None:
        raw_cat = raw.get("category")
        if raw_cat in (
            "industry",
            "refinery",
            "oil_gas",
            "mining",
            "forest",
            "agriculture",
            "power_plant",
        ):
            category = str(raw_cat)
    if category is None:
        category = site_type_to_category(raw.get("site_type"))
    if category is None:
        return None

    site_type = raw.get("site_type") or inferred_type or category
    is_synth = is_synthetic_proxy_record(raw)
    osm_type = str(raw.get("osm_type") or "node")
    ext_id = f"{osm_type}/{raw.get('id', f'{lat:.5f}_{lon:.5f}')}"
    source = "legacy_synthetic_proxy" if is_synth else default_source

    return SiteRecord(
        external_id=ext_id,
        source=source,
        category=category,
        site_type=str(site_type) if site_type else None,
        name=(str(raw.get("name") or tags.get("name") or "").strip() or None),
        state=(str(raw.get("state") or "").strip() or None),
        latitude=lat,
        longitude=lon,
        is_synthetic=is_synth,
        metadata={"tags": tags} if tags else {},
    )


def ingest_osm_json(
    json_path: Path | str,
    repo: SqliteRepository,
    *,
    source: str = "osm_cache",
) -> dict[str, Any]:
    """Load a legacy bare-list or versioned ``{"sites": [...]}`` OSM JSON file."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"OSM JSON cache not found: {path}")

    run_id = repo.start_ingestion_run("osm_json", {"path": str(path), "source": source})
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_sites = payload["sites"] if isinstance(payload, dict) and "sites" in payload else payload
        if not isinstance(raw_sites, list):
            raise ValueError(f"Unexpected OSM JSON structure in {path}")

        records: list[SiteRecord] = []
        synthetic_count = 0
        for raw in raw_sites:
            if not isinstance(raw, dict):
                continue
            rec = _normalize_osm_dict(raw, default_source=source)
            if rec is None:
                continue
            if rec.is_synthetic:
                synthetic_count += 1
            records.append(rec)

        seen, affected = repo.upsert_sites(records)
        repo.finish_ingestion_run(
            run_id,
            status="completed",
            records_seen=seen,
            records_inserted=affected,
            details={"path": str(path), "synthetic_quarantined": synthetic_count},
        )
        logger.info(
            "Ingested OSM JSON %s: valid=%d upserted=%d synthetic_quarantined=%d",
            path.name,
            seen,
            affected,
            synthetic_count,
        )
        return {
            "run_id": run_id,
            "seen": seen,
            "affected": affected,
            "synthetic_quarantined": synthetic_count,
        }
    except Exception as exc:
        repo.finish_ingestion_run(
            run_id, status="failed", records_seen=0, records_inserted=0, details={"error": str(exc)}
        )
        raise


def _overpass_query_for_bbox(bbox: BBox, timeout_s: int = 60) -> str:
    b = bbox.as_overpass_str()
    return (
        f"[out:json][timeout:{timeout_s}];\n"
        "(\n"
        f'  nwr["power"="plant"]({b});\n'
        f'  nwr["industrial"="refinery"]({b});\n'
        f'  nwr["industrial"~"^(oil|gas|factory|manufacturing|works|chemical|mine|mining|quarry)$"]({b});\n'
        f'  nwr["man_made"~"^(works|mineshaft|mine_shaft)$"]({b});\n'
        f'  nwr["landuse"~"^(industrial|quarry|forest|wood|farmland|farm|orchard|meadow)$"]({b});\n'
        f'  nwr["resource"~"^(coal|iron|bauxite|limestone|granite|oil|gas)$"]({b});\n'
        f'  nwr["historic"="mine"]({b});\n'
        ");\n"
        "out center;\n"
    )


def _post_overpass(query: str, timeout_s: int = 60) -> dict[str, Any]:
    encoded = urllib.parse.urlencode({"data": query}).encode("utf-8")
    last_err: Exception | None = None
    for url in OVERPASS_MIRRORS:
        try:
            req = urllib.request.Request(
                url,
                data=encoded,
                headers={
                    "User-Agent": "THERMOSCOPE-AI/2.0 (research/operational thermal monitoring)",
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout_s + 10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            logger.warning("Overpass mirror failed (%s): %s", url, exc)
            time.sleep(1.0)
    raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def fetch_osm_state(
    state_name: str,
    repo: SqliteRepository,
    *,
    tile_rows: int = 2,
    tile_cols: int = 2,
    polite_delay_s: float = 1.5,
) -> dict[str, Any]:
    """Fetch OSM industrial, mining, power, forest, and agriculture sites for an Indian state."""
    key = state_name.strip().lower()
    if key not in INDIA_STATES:
        raise ValueError(f"Unknown state '{state_name}'. Valid: {sorted(INDIA_STATES)}")

    bbox = INDIA_STATES[key]
    tiles = tile_bbox(bbox, rows=tile_rows, cols=tile_cols)
    run_id = repo.start_ingestion_run(
        "osm_overpass", {"state": key, "tiles": len(tiles)}
    )
    records: list[SiteRecord] = []
    errors: list[str] = []

    for idx, tile in enumerate(tiles, 1):
        try:
            data = _post_overpass(_overpass_query_for_bbox(tile))
            for elem in data.get("elements", []):
                tags = elem.get("tags") or {}
                if elem.get("type") == "node":
                    lat, lon = elem.get("lat"), elem.get("lon")
                elif "center" in elem:
                    lat, lon = elem["center"].get("lat"), elem["center"].get("lon")
                else:
                    continue
                rec = _normalize_osm_dict(
                    {
                        "id": elem.get("id"),
                        "osm_type": elem.get("type", "node"),
                        "lat": lat,
                        "lon": lon,
                        "tags": tags,
                        "state": key,
                    },
                    default_source="osm_overpass",
                )
                if rec is not None:
                    records.append(rec)
        except Exception as exc:
            errors.append(f"tile {idx}/{len(tiles)}: {exc}")
        if idx < len(tiles) and polite_delay_s > 0:
            time.sleep(polite_delay_s)

    seen, affected = repo.upsert_sites(records)
    status = "completed" if not errors else ("partial" if records else "failed")
    repo.finish_ingestion_run(
        run_id,
        status=status,
        records_seen=seen,
        records_inserted=affected,
        details={"state": key, "errors": errors},
    )
    return {"run_id": run_id, "state": key, "status": status, "seen": seen, "affected": affected, "errors": errors}
