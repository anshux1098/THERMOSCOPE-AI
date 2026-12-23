"""SQLite WAL-mode schema and idempotent migrations for THERMOSCOPE-AI v2."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Satellite thermal detections.
-- Unique key preserves REPEAT detections at the same location across different
-- dates/times/satellites (critical for flare and process-heat persistence!).
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedupe_key TEXT NOT NULL UNIQUE,
    latitude REAL NOT NULL CHECK (latitude >= -90.0 AND latitude <= 90.0),
    longitude REAL NOT NULL CHECK (longitude >= -180.0 AND longitude <= 180.0),
    frp REAL,
    bright_ti4 REAL,
    bright_ti5 REAL,
    scan REAL,
    track REAL,
    acq_date TEXT NOT NULL,
    acq_time TEXT NOT NULL,
    satellite TEXT NOT NULL,
    instrument TEXT,
    confidence TEXT NOT NULL CHECK (confidence IN ('high', 'nominal', 'low')),
    confidence_raw TEXT,
    daynight TEXT CHECK (daynight IN ('D', 'N') OR daynight IS NULL),
    firms_type INTEGER,
    version TEXT,
    source_dataset TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_detections_date ON detections(acq_date);
CREATE INDEX IF NOT EXISTS idx_detections_lat_lon ON detections(latitude, longitude);
CREATE INDEX IF NOT EXISTS idx_detections_sat_date ON detections(satellite, acq_date);

-- Spatial reference sites (OSM, real mining polygons/points, flare catalogs, etc.).
-- is_synthetic explicitly quarantines legacy proxy coordinates from real queries/training.
CREATE TABLE IF NOT EXISTS sites (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT NOT NULL,
    source TEXT NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN ('industry', 'refinery', 'oil_gas', 'mining', 'forest', 'agriculture', 'power_plant')
    ),
    site_type TEXT,
    name TEXT,
    state TEXT,
    latitude REAL NOT NULL CHECK (latitude >= -90.0 AND latitude <= 90.0),
    longitude REAL NOT NULL CHECK (longitude >= -180.0 AND longitude <= 180.0),
    is_synthetic INTEGER NOT NULL DEFAULT 0 CHECK (is_synthetic IN (0, 1)),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE (source, external_id, category)
);

CREATE INDEX IF NOT EXISTS idx_sites_category_synth ON sites(category, is_synthetic);
CREATE INDEX IF NOT EXISTS idx_sites_lat_lon ON sites(latitude, longitude);
CREATE INDEX IF NOT EXISTS idx_sites_source ON sites(source);

-- Registered landcover raster tiles (e.g., ESA WorldCover 10m GeoTIFFs).
CREATE TABLE IF NOT EXISTS landcover_tiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    tile_name TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL,
    min_lon REAL NOT NULL,
    min_lat REAL NOT NULL,
    max_lon REAL NOT NULL,
    max_lat REAL NOT NULL,
    resolution_m REAL,
    year INTEGER,
    registered_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- Audit log for every ingestion job.
CREATE TABLE IF NOT EXISTS ingestion_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    records_seen INTEGER NOT NULL DEFAULT 0,
    records_inserted INTEGER NOT NULL DEFAULT 0,
    records_updated INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}'
);

-- Human analyst feedback / gold labels (powers Phase 2 active learning + Phase 3 API).
CREATE TABLE IF NOT EXISTS analyst_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id INTEGER NOT NULL REFERENCES detections(id) ON DELETE CASCADE,
    reviewer TEXT NOT NULL,
    label TEXT NOT NULL CHECK (
        label IN (
            'industrial_fire',
            'gas_flare',
            'mining_activity',
            'agricultural_burn',
            'forest_natural_fire',
            'industrial_process_heat',
            'unclassified'
        )
    ),
    confidence_note TEXT,
    notes TEXT,
    reviewed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_reviews_detection ON analyst_reviews(detection_id);
CREATE INDEX IF NOT EXISTS idx_reviews_label ON analyst_reviews(label);

-- Server-side geocode cache (avoids hammering Nominatim).
CREATE TABLE IF NOT EXISTS geocode_cache (
    query_key TEXT PRIMARY KEY,
    response_json TEXT NOT NULL,
    cached_at INTEGER NOT NULL
);
"""


def connect_sqlite(db_path: Path | str) -> sqlite3.Connection:
    """Open a SQLite connection configured for WAL mode and foreign keys."""
    if str(db_path) != ":memory:":
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30.0)
    else:
        conn = sqlite3.connect(":memory:", timeout=30.0)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if str(db_path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Apply schema idempotently and record the current schema version."""
    conn.executescript(SCHEMA_SQL)
    conn.execute(
        "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()
