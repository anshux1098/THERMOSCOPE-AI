"""Repository interface and SQLite implementation (swappable to PostGIS later)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from thermoscope.db.models import (
    AnalystReviewRecord,
    DetectionRecord,
    LandcoverTileRecord,
    SiteRecord,
)
from thermoscope.db.schema import connect_sqlite, init_schema


class ThermalRepository(Protocol):
    """Storage contract decoupleable from SQLite (e.g., future PostgreSQL/PostGIS)."""

    def upsert_detections(self, records: Iterable[DetectionRecord]) -> tuple[int, int]: ...
    def upsert_sites(self, records: Iterable[SiteRecord]) -> tuple[int, int]: ...
    def fetch_sites(
        self,
        *,
        categories: Sequence[str] | None = None,
        include_synthetic: bool = False,
    ) -> list[dict[str, Any]]: ...
    def fetch_detections(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]: ...
    def start_ingestion_run(self, source: str, details: dict[str, Any] | None = None) -> int: ...
    def finish_ingestion_run(
        self,
        run_id: int,
        *,
        status: str,
        records_seen: int,
        records_inserted: int,
        records_updated: int = 0,
        details: dict[str, Any] | None = None,
    ) -> None: ...
    def register_landcover_tile(self, tile: LandcoverTileRecord) -> None: ...
    def list_landcover_tiles(self) -> list[dict[str, Any]]: ...
    def add_analyst_review(self, review: AnalystReviewRecord) -> int: ...
    def summary_stats(self) -> dict[str, Any]: ...


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class SqliteRepository:
    """SQLite WAL-mode implementation of :class:`ThermalRepository`."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        self.conn: sqlite3.Connection = connect_sqlite(db_path)
        init_schema(self.conn)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> SqliteRepository:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Detections
    # ------------------------------------------------------------------
    def upsert_detections(self, records: Iterable[DetectionRecord]) -> tuple[int, int]:
        """Insert detections idempotently, preserving repeat passes on different dates/times.

        Returns ``(seen_count, inserted_count)``.
        """
        sql = """
        INSERT OR IGNORE INTO detections (
            dedupe_key, latitude, longitude, frp, bright_ti4, bright_ti5,
            scan, track, acq_date, acq_time, satellite, instrument,
            confidence, confidence_raw, daynight, firms_type, version, source_dataset
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        seen = 0
        before_changes = self.conn.total_changes
        batch: list[tuple[Any, ...]] = []
        for rec in records:
            seen += 1
            batch.append(
                (
                    rec.dedupe_key,
                    rec.latitude,
                    rec.longitude,
                    rec.frp,
                    rec.bright_ti4,
                    rec.bright_ti5,
                    rec.scan,
                    rec.track,
                    rec.acq_date,
                    rec.acq_time,
                    rec.satellite,
                    rec.instrument,
                    rec.confidence,
                    rec.confidence_raw,
                    rec.daynight,
                    rec.firms_type,
                    rec.version,
                    rec.source_dataset,
                )
            )
            if len(batch) >= 1000:
                self.conn.executemany(sql, batch)
                batch.clear()
        if batch:
            self.conn.executemany(sql, batch)
        self.conn.commit()
        inserted = self.conn.total_changes - before_changes
        return seen, inserted

    def fetch_detections(
        self,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if date_from:
            clauses.append("acq_date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("acq_date <= ?")
            params.append(date_to)
        if bbox is not None:
            min_lon, min_lat, max_lon, max_lat = bbox
            clauses.append("latitude >= ? AND latitude <= ? AND longitude >= ? AND longitude <= ?")
            params.extend([min_lat, max_lat, min_lon, max_lon])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM detections {where} ORDER BY acq_date DESC, acq_time DESC, id ASC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([int(limit), max(0, int(offset))])

        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Spatial reference sites
    # ------------------------------------------------------------------
    def upsert_sites(self, records: Iterable[SiteRecord]) -> tuple[int, int]:
        """Upsert spatial reference sites keyed by ``(source, external_id, category)``.

        Returns ``(seen_count, affected_count)``.
        """
        sql = """
        INSERT INTO sites (
            external_id, source, category, site_type, name, state,
            latitude, longitude, is_synthetic, metadata_json, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source, external_id, category) DO UPDATE SET
            site_type = excluded.site_type,
            name = excluded.name,
            state = excluded.state,
            latitude = excluded.latitude,
            longitude = excluded.longitude,
            is_synthetic = excluded.is_synthetic,
            metadata_json = excluded.metadata_json,
            updated_at = excluded.updated_at
        """
        now = _utc_now_iso()
        seen = 0
        before_changes = self.conn.total_changes
        batch: list[tuple[Any, ...]] = []
        for rec in records:
            seen += 1
            batch.append(
                (
                    rec.external_id,
                    rec.source,
                    rec.category,
                    rec.site_type,
                    rec.name,
                    rec.state,
                    rec.latitude,
                    rec.longitude,
                    1 if rec.is_synthetic else 0,
                    json.dumps(rec.metadata, ensure_ascii=False),
                    now,
                )
            )
            if len(batch) >= 1000:
                self.conn.executemany(sql, batch)
                batch.clear()
        if batch:
            self.conn.executemany(sql, batch)
        self.conn.commit()
        affected = self.conn.total_changes - before_changes
        return seen, affected

    def fetch_sites(
        self,
        *,
        categories: Sequence[str] | None = None,
        include_synthetic: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_synthetic:
            clauses.append("is_synthetic = 0")
        if categories:
            placeholders = ",".join("?" for _ in categories)
            clauses.append(f"category IN ({placeholders})")
            params.extend(categories)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(f"SELECT * FROM sites {where}", params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_synthetic"] = bool(item["is_synthetic"])
            try:
                item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Landcover tiles
    # ------------------------------------------------------------------
    def register_landcover_tile(self, tile: LandcoverTileRecord) -> None:
        self.conn.execute(
            """
            INSERT INTO landcover_tiles (
                source, tile_name, path, min_lon, min_lat, max_lon, max_lat, resolution_m, year
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tile_name) DO UPDATE SET
                path = excluded.path,
                min_lon = excluded.min_lon,
                min_lat = excluded.min_lat,
                max_lon = excluded.max_lon,
                max_lat = excluded.max_lat,
                resolution_m = excluded.resolution_m,
                year = excluded.year
            """,
            (
                tile.source,
                tile.tile_name,
                tile.path,
                tile.min_lon,
                tile.min_lat,
                tile.max_lon,
                tile.max_lat,
                tile.resolution_m,
                tile.year,
            ),
        )
        self.conn.commit()

    def list_landcover_tiles(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM landcover_tiles ORDER BY source, tile_name"
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Ingestion run audit log
    # ------------------------------------------------------------------
    def start_ingestion_run(self, source: str, details: dict[str, Any] | None = None) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO ingestion_runs (source, status, started_at, details_json)
            VALUES (?, 'running', ?, ?)
            """,
            (source, _utc_now_iso(), json.dumps(details or {}, ensure_ascii=False)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_ingestion_run(
        self,
        run_id: int,
        *,
        status: str,
        records_seen: int,
        records_inserted: int,
        records_updated: int = 0,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.conn.execute(
            """
            UPDATE ingestion_runs
            SET status = ?,
                finished_at = ?,
                records_seen = ?,
                records_inserted = ?,
                records_updated = ?,
                details_json = ?
            WHERE id = ?
            """,
            (
                status,
                _utc_now_iso(),
                records_seen,
                records_inserted,
                records_updated,
                json.dumps(details or {}, ensure_ascii=False),
                run_id,
            ),
        )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Analyst reviews (gold labels)
    # ------------------------------------------------------------------
    def add_analyst_review(self, review: AnalystReviewRecord) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO analyst_reviews (detection_id, reviewer, label, confidence_note, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                review.detection_id,
                review.reviewer,
                review.label,
                review.confidence_note,
                review.notes,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    # ------------------------------------------------------------------
    # Summary diagnostics
    # ------------------------------------------------------------------
    def summary_stats(self) -> dict[str, Any]:
        det_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                MIN(acq_date) AS min_date,
                MAX(acq_date) AS max_date,
                COUNT(DISTINCT acq_date) AS unique_days,
                COUNT(DISTINCT satellite) AS unique_satellites
            FROM detections
            """
        ).fetchone()

        site_rows = self.conn.execute(
            """
            SELECT category, source, is_synthetic, COUNT(*) AS cnt
            FROM sites
            GROUP BY category, source, is_synthetic
            ORDER BY category, source, is_synthetic
            """
        ).fetchall()

        review_count = self.conn.execute("SELECT COUNT(*) FROM analyst_reviews").fetchone()[0]
        tile_count = self.conn.execute("SELECT COUNT(*) FROM landcover_tiles").fetchone()[0]
        recent_runs = self.conn.execute(
            """
            SELECT id, source, status, started_at, finished_at, records_seen, records_inserted
            FROM ingestion_runs
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()

        by_category: dict[str, dict[str, int]] = {}
        real_total = 0
        synthetic_total = 0
        for row in site_rows:
            cat = row["category"]
            cnt = int(row["cnt"])
            bucket = by_category.setdefault(cat, {"real": 0, "synthetic": 0})
            if row["is_synthetic"]:
                bucket["synthetic"] += cnt
                synthetic_total += cnt
            else:
                bucket["real"] += cnt
                real_total += cnt

        return {
            "db_path": self.db_path,
            "detections": {
                "total": int(det_row["total"] or 0),
                "min_date": det_row["min_date"],
                "max_date": det_row["max_date"],
                "unique_days": int(det_row["unique_days"] or 0),
                "unique_satellites": int(det_row["unique_satellites"] or 0),
            },
            "sites": {
                "real_total": real_total,
                "synthetic_total": synthetic_total,
                "by_category": by_category,
            },
            "landcover_tiles": int(tile_count),
            "analyst_reviews": int(review_count),
            "recent_runs": [dict(r) for r in recent_runs],
        }
