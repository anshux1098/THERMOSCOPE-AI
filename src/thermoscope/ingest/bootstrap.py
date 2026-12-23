"""One-command bootstrap importing existing local v1 snapshot files into SQLite v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from thermoscope.db.repository import SqliteRepository
from thermoscope.ingest.firms import ingest_firms_csv
from thermoscope.ingest.osm import ingest_osm_json

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def bootstrap_from_local_snapshot(
    repo: SqliteRepository,
    *,
    root: Path = DEFAULT_PROJECT_ROOT,
) -> dict[str, Any]:
    """Load local FIRMS CSV and OSM JSON caches into SQLite (quarantining legacy proxies)."""
    results: dict[str, Any] = {}

    firms_path = root / "data" / "raw" / "firms_recent.csv"
    if firms_path.exists():
        results["firms"] = ingest_firms_csv(firms_path, repo, source_dataset="FIRMS_LOCAL_SNAPSHOT")

    osm_ind = root / "data" / "raw" / "osm" / "osm_industrial_sites.json"
    if osm_ind.exists():
        results["osm_industrial"] = ingest_osm_json(osm_ind, repo, source="osm_industrial_cache")

    osm_fa = root / "data" / "raw" / "osm" / "osm_forest_agriculture.json"
    if osm_fa.exists():
        results["osm_forest_agriculture"] = ingest_osm_json(
            osm_fa, repo, source="osm_forest_agri_cache"
        )

    results["summary"] = repo.summary_stats()
    return results
