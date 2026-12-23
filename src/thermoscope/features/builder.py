"""Spatio-temporal feature builder reading from SQLite + SpatialIndex + WorldCover.

Computes per-detection persistence strictly using CAUSAL history (detections
occurring on or before the target detection's date within the lookback window)
so there is zero future-to-past temporal leakage!
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from thermoscope.core.logging import get_logger
from thermoscope.core.taxonomy import OSM_CATEGORIES, SENTINEL_DISTANCE_M
from thermoscope.db.repository import SqliteRepository
from thermoscope.features.schema import META_COLUMNS, NUMERIC_FEATURES
from thermoscope.geo.spatial_index import SpatialIndex, haversine_m
from thermoscope.ingest.worldcover import WorldCoverLookupService

logger = get_logger(__name__)

CONFIDENCE_MAP: dict[str, float] = {"low": 0.0, "nominal": 0.5, "high": 1.0}
DEFAULT_FEATURE_RADII_M: tuple[int, ...] = (1_000, 2_000, 5_000, 10_000)


def _parse_date(date_str: str) -> date | None:
    try:
        return datetime.strptime(date_str.strip()[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _parse_hour(acq_time: str | None) -> float:
    if not acq_time:
        return -1.0
    digits = "".join(ch for ch in str(acq_time) if ch.isdigit()).zfill(4)[:4]
    hh = int(digits[:2])
    mm = int(digits[2:4])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return -1.0
    return round(hh + mm / 60.0, 2)


def _build_detection_grid(
    detections: Sequence[dict[str, Any]],
    cell_deg: float = 0.05,
) -> dict[tuple[int, int], list[dict[str, Any]]]:
    """Bucket detections by ~5.5 km grid cell for fast causal persistence lookups."""
    grid: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for det in detections:
        lat = float(det["latitude"])
        lon = float(det["longitude"])
        key = (int(math.floor(lat / cell_deg)), int(math.floor(lon / cell_deg)))
        parsed_date = _parse_date(str(det.get("acq_date") or ""))
        grid[key].append(
            {
                "id": det.get("id"),
                "lat": lat,
                "lon": lon,
                "date": parsed_date,
                "frp": det.get("frp"),
                "is_night": det.get("daynight") == "N",
            }
        )
    return grid


def _compute_persistence_features(
    target: dict[str, Any],
    grid: dict[tuple[int, int], list[dict[str, Any]]],
    *,
    cell_deg: float = 0.05,
    persist_radius_m: float = 1_000.0,
    cluster_radius_m: float = 2_000.0,
) -> dict[str, float]:
    """Causal spatio-temporal persistence & same-day cluster density features."""
    lat = float(target["latitude"])
    lon = float(target["longitude"])
    t_date = _parse_date(str(target.get("acq_date") or ""))
    if t_date is None:
        return {
            "persist_count_7d": 0.0,
            "persist_count_30d": 0.0,
            "persist_active_days_30d": 0.0,
            "persist_night_ratio_30d": 0.0,
            "persist_frp_mean_30d": float(target["frp"]) if target.get("frp") is not None else 0.0,
            "persist_frp_max_30d": float(target["frp"]) if target.get("frp") is not None else 0.0,
            "persist_frp_std_30d": 0.0,
            "cluster_count_2km_1d": 0.0,
        }

    r_idx = int(math.floor(lat / cell_deg))
    c_idx = int(math.floor(lon / cell_deg))

    count_7d = 0
    count_30d = 0
    active_days_30d: set[date] = set()
    night_30d = 0
    frps_30d: list[float] = []
    cluster_2km_1d = 0

    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            for other in grid.get((r_idx + dr, c_idx + dc), ()):
                o_date = other["date"]
                if o_date is None:
                    continue
                delta_days = (t_date - o_date).days
                # Causal guard: NEVER peek into future detections!
                if delta_days < 0 or delta_days > 30:
                    continue
                d = haversine_m(lat, lon, other["lat"], other["lon"])
                if delta_days <= 1 and d <= cluster_radius_m and other["id"] != target.get("id"):
                    cluster_2km_1d += 1
                if d <= persist_radius_m:
                    count_30d += 1
                    active_days_30d.add(o_date)
                    if other["is_night"]:
                        night_30d += 1
                    if other["frp"] is not None:
                        frps_30d.append(float(other["frp"]))
                    if delta_days <= 7:
                        count_7d += 1

    if frps_30d:
        mean_frp = sum(frps_30d) / len(frps_30d)
        max_frp = max(frps_30d)
        if len(frps_30d) > 1:
            var = sum((x - mean_frp) ** 2 for x in frps_30d) / len(frps_30d)
            std_frp = math.sqrt(var)
        else:
            std_frp = 0.0
    else:
        mean_frp = 0.0
        max_frp = 0.0
        std_frp = 0.0

    return {
        "persist_count_7d": float(count_7d),
        "persist_count_30d": float(count_30d),
        "persist_active_days_30d": float(len(active_days_30d)),
        "persist_night_ratio_30d": round(night_30d / count_30d, 4) if count_30d else 0.0,
        "persist_frp_mean_30d": round(mean_frp, 3),
        "persist_frp_max_30d": round(max_frp, 3),
        "persist_frp_std_30d": round(std_frp, 3),
        "cluster_count_2km_1d": float(cluster_2km_1d),
    }


def build_feature_rows(
    detections: Sequence[dict[str, Any]],
    spatial_index: SpatialIndex,
    *,
    worldcover: WorldCoverLookupService | None = None,
    max_radius_m: float = 20_000.0,
    radii_m: tuple[int, ...] = DEFAULT_FEATURE_RADII_M,
) -> list[dict[str, Any]]:
    """Build enriched spatio-temporal feature dicts for a sequence of detections."""
    det_grid = _build_detection_grid(detections)
    rows: list[dict[str, Any]] = []

    for det in detections:
        lat = float(det["latitude"])
        lon = float(det["longitude"])
        frp = float(det["frp"]) if det.get("frp") is not None else None
        t4 = float(det["bright_ti4"]) if det.get("bright_ti4") is not None else None
        t5 = float(det["bright_ti5"]) if det.get("bright_ti5") is not None else None
        delta_t = round(t4 - t5, 3) if (t4 is not None and t5 is not None) else None

        daynight = det.get("daynight")
        is_night = 1.0 if daynight == "N" else (0.0 if daynight == "D" else -1.0)
        conf_str = str(det.get("confidence") or "nominal").lower()
        conf_num = CONFIDENCE_MAP.get(conf_str, 0.5)

        t_date = _parse_date(str(det.get("acq_date") or ""))
        if t_date is not None:
            month_angle = 2.0 * math.pi * (t_date.month - 1) / 12.0
            doy_angle = 2.0 * math.pi * (t_date.timetuple().tm_yday - 1) / 365.25
            month_sin, month_cos = round(math.sin(month_angle), 5), round(math.cos(month_angle), 5)
            doy_sin, doy_cos = round(math.sin(doy_angle), 5), round(math.cos(doy_angle), 5)
        else:
            month_sin = month_cos = doy_sin = doy_cos = 0.0

        matches = spatial_index.query_point(lat, lon, max_radius_m=max_radius_m, radii_m=radii_m)
        spatial_feats: dict[str, Any] = {}
        for cat in OSM_CATEGORIES:
            m = matches[cat]
            spatial_feats[f"dist_{cat}_m"] = m.distance_m
            spatial_feats[f"dist_{cat}_km"] = (
                999.0 if (not m.found or m.distance_m >= SENTINEL_DISTANCE_M) else round(m.distance_m / 1000.0, 3)
            )
            for r in (1_000, 2_000, 5_000):
                if r in m.counts_within_m:
                    spatial_feats[f"count_{cat}_{r // 1000}km"] = int(m.counts_within_m[r])
            spatial_feats[f"nearest_{cat}_source"] = m.source or "none"

        persist_feats = _compute_persistence_features(det, det_grid)
        wc_label = worldcover.lookup(lat, lon).label if worldcover else "unavailable"

        row: dict[str, Any] = {
            "detection_id": det.get("id"),
            "latitude": lat,
            "longitude": lon,
            "acq_date": str(det.get("acq_date") or ""),
            "acq_time": str(det.get("acq_time") or ""),
            "satellite": str(det.get("satellite") or ""),
            "daynight": daynight,
            "confidence": conf_str,
            "firms_type": det.get("firms_type"),
            "frp": frp,
            "bright_ti4": t4,
            "bright_ti5": t5,
            "delta_t": delta_t,
            "confidence_num": conf_num,
            "is_night": is_night,
            "hour_utc": _parse_hour(det.get("acq_time")),
            "month_sin": month_sin,
            "month_cos": month_cos,
            "doy_sin": doy_sin,
            "doy_cos": doy_cos,
            "worldcover_label": wc_label,
            **spatial_feats,
            **persist_feats,
        }
        rows.append(row)

    return rows


def export_feature_table(rows: Sequence[dict[str, Any]], output_path: Path | str) -> Path:
    """Write feature rows to Parquet (preferred) or CSV cleanly."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        try:
            import pandas as pd

            df = pd.DataFrame(rows)
            df.to_parquet(path, index=False)
            logger.info("Wrote %d feature rows -> %s (Parquet)", len(rows), path)
            return path
        except ImportError:
            # Graceful fallback for lightweight environments without pyarrow/pandas
            path = path.with_suffix(".csv")
            logger.warning("pandas/pyarrow unavailable; falling back to CSV output -> %s", path)

    if rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = list(META_COLUMNS) + list(NUMERIC_FEATURES) + ["worldcover_label"]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d feature rows -> %s (CSV)", len(rows), path)
    return path


def build_features_from_repo(
    repo: SqliteRepository,
    *,
    output_path: Path | str | None = None,
    include_synthetic: bool = False,
    max_radius_m: float = 20_000.0,
) -> tuple[list[dict[str, Any]], Path | None]:
    """Load detections + sites from SQLite and compute the full v2 feature table."""
    detections = repo.fetch_detections()
    sites = repo.fetch_sites(include_synthetic=include_synthetic)
    spatial_index = SpatialIndex(sites, include_synthetic=include_synthetic)
    wc = WorldCoverLookupService(repo.list_landcover_tiles())
    rows = build_feature_rows(detections, spatial_index, worldcover=wc, max_radius_m=max_radius_m)

    written: Path | None = None
    if output_path is not None:
        written = export_feature_table(rows, output_path)
    return rows, written
