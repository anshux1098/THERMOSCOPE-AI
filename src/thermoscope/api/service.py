"""Framework-agnostic application service powering the THERMOSCOPE-AI v2 API.

Loads SQLite repository, in-memory ``SpatialIndex``, and optional trained ML
artifact ONCE at startup — zero per-request JSON disk re-parsing!
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thermoscope.core.logging import get_logger
from thermoscope.core.taxonomy import (
    CLASS_SPEC_MAP,
    OSM_CATEGORIES,
    HotspotClass,
    ReviewPriority,
    taxonomy_payload,
)
from thermoscope.db.models import AnalystReviewRecord
from thermoscope.db.repository import SqliteRepository
from thermoscope.features.builder import build_feature_rows
from thermoscope.features.schema import default_impute_value
from thermoscope.geo.spatial_index import SpatialIndex
from thermoscope.ingest.firms import fetch_firms_live
from thermoscope.ingest.worldcover import WorldCoverLookupService
from thermoscope.intelligence.fusion import ModelPrediction, fuse_decision

logger = get_logger(__name__)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
PRIORITY_ORDER: dict[str, int] = {
    ReviewPriority.P1_URGENT.value: 0,
    ReviewPriority.P2_HIGH.value: 1,
    ReviewPriority.P3_NORMAL.value: 2,
    ReviewPriority.P4_LOW.value: 3,
}


def _color_for(label: str) -> str:
    try:
        return CLASS_SPEC_MAP[HotspotClass(label)].color_hex
    except ValueError:
        return "#64748B"


def _display_for(label: str) -> str:
    try:
        return CLASS_SPEC_MAP[HotspotClass(label)].display_name
    except ValueError:
        return label


class ThermoscopeService:
    """In-memory orchestrator backed by SQLite + SpatialIndex + optional ML bundle."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        artifacts_dir: Path | str = "artifacts",
        geocode_cache_ttl_s: int = 86400 * 7,
        include_synthetic: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.geocode_cache_ttl_s = geocode_cache_ttl_s
        self.include_synthetic = include_synthetic

        self.repo = SqliteRepository(self.db_path)
        self.spatial_index: SpatialIndex = SpatialIndex([], include_synthetic=include_synthetic)
        self.worldcover: WorldCoverLookupService = WorldCoverLookupService([])
        self.model_bundle: dict[str, Any] | None = None
        self._enriched_cache: list[dict[str, Any]] = []
        self._by_id: dict[int, dict[str, Any]] = {}
        self.reload()

    def close(self) -> None:
        self.repo.close()

    def _load_model_bundle(self) -> None:
        model_path = self.artifacts_dir / "best_model.joblib"
        if not model_path.exists():
            self.model_bundle = None
            return
        try:
            import joblib

            self.model_bundle = joblib.load(model_path)
            logger.info(
                "Loaded model artifact %s (model=%s, gold=%s)",
                model_path.name,
                self.model_bundle.get("model_name"),
                self.model_bundle.get("trained_on_gold"),
            )
        except Exception as exc:
            logger.warning("Failed to load model artifact %s: %s", model_path, exc)
            self.model_bundle = None

    def _predict_with_bundle(self, feature_row: dict[str, Any]) -> ModelPrediction | None:
        if not self.model_bundle:
            return None
        try:
            import numpy as np

            feats: list[str] = self.model_bundle["features"]
            classes: list[str] = self.model_bundle["classes"]
            est = self.model_bundle["estimator"]
            vec = []
            for f in feats:
                raw = feature_row.get(f)
                if raw is None or raw == "":
                    vec.append(default_impute_value(f))
                else:
                    try:
                        val = float(raw)
                        vec.append(default_impute_value(f) if np.isnan(val) else val)
                    except (TypeError, ValueError):
                        vec.append(default_impute_value(f))
            X = np.array([vec], dtype=np.float32)
            probs_arr = est.predict_proba(X)[0]
            probs = {str(c): round(float(p), 5) for c, p in zip(classes, probs_arr, strict=True)}
            best_idx = int(np.argmax(probs_arr))
            return ModelPrediction(
                label=str(classes[best_idx]),
                probability=float(probs_arr[best_idx]),
                probabilities=probs,
                trained_on_gold=bool(self.model_bundle.get("trained_on_gold", False)),
            )
        except Exception as exc:
            logger.warning("ML inference failed; falling back to rules: %s", exc)
            return None

    def _latest_gold_labels(self) -> dict[int, str]:
        rows = self.repo.conn.execute(
            """
            SELECT r.detection_id, r.label
            FROM analyst_reviews r
            INNER JOIN (
                SELECT detection_id, MAX(id) AS max_id
                FROM analyst_reviews
                GROUP BY detection_id
            ) latest ON r.id = latest.max_id
            """
        ).fetchall()
        return {int(r["detection_id"]): str(r["label"]) for r in rows}

    def reload(self) -> None:
        """Rebuild spatial index, load latest model, and refresh enriched cache."""
        sites = self.repo.fetch_sites(include_synthetic=self.include_synthetic)
        self.spatial_index = SpatialIndex(sites, include_synthetic=self.include_synthetic)
        self.worldcover = WorldCoverLookupService(self.repo.list_landcover_tiles())
        self._load_model_bundle()

        detections = self.repo.fetch_detections()
        gold_map = self._latest_gold_labels()
        feature_rows = build_feature_rows(detections, self.spatial_index, worldcover=self.worldcover)

        enriched: list[dict[str, Any]] = []
        by_id: dict[int, dict[str, Any]] = {}
        for feat in feature_rows:
            did = feat.get("detection_id")
            ml_pred = self._predict_with_bundle(feat)
            analyst_label = gold_map.get(int(did)) if did is not None else None
            decision = fuse_decision(feat, model_prediction=ml_pred, analyst_label=analyst_label)
            item = self._serialize_item(feat, decision.to_dict())
            enriched.append(item)
            if did is not None:
                by_id[int(did)] = item

        self._enriched_cache = enriched
        self._by_id = by_id
        logger.info(
            "Service ready: %d detections, %d sites (%s backend), model=%s",
            len(enriched),
            sum(self.spatial_index.site_counts.values()),
            self.spatial_index.backend_name,
            self.model_bundle.get("model_name") if self.model_bundle else "none",
        )

    def _serialize_item(self, feat: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
        label = decision["final_label"]
        spatial = {
            cat: {
                "distance_m": None
                if float(feat.get(f"dist_{cat}_m", 999_000.0)) >= 999_000.0
                else feat.get(f"dist_{cat}_m"),
                "count_2km": feat.get(f"count_{cat}_2km", 0),
                "count_5km": feat.get(f"count_{cat}_5km", 0),
                "source": feat.get(f"nearest_{cat}_source", "none"),
            }
            for cat in OSM_CATEGORIES
        }
        return {
            "id": feat.get("detection_id"),
            "latitude": feat["latitude"],
            "longitude": feat["longitude"],
            "acq_date": feat["acq_date"],
            "acq_time": feat["acq_time"],
            "satellite": feat["satellite"],
            "daynight": feat.get("daynight"),
            "confidence": feat.get("confidence"),
            "frp": feat.get("frp"),
            "bright_ti4": feat.get("bright_ti4"),
            "bright_ti5": feat.get("bright_ti5"),
            "delta_t": feat.get("delta_t"),
            "worldcover_label": feat.get("worldcover_label", "unavailable"),
            "persistence": {
                "count_7d": feat.get("persist_count_7d", 0.0),
                "count_30d": feat.get("persist_count_30d", 0.0),
                "active_days_30d": feat.get("persist_active_days_30d", 0.0),
                "night_ratio_30d": feat.get("persist_night_ratio_30d", 0.0),
                "frp_mean_30d": feat.get("persist_frp_mean_30d", 0.0),
                "frp_max_30d": feat.get("persist_frp_max_30d", 0.0),
                "cluster_count_2km_1d": feat.get("cluster_count_2km_1d", 0.0),
            },
            "spatial_context": spatial,
            "classification": {
                **decision,
                "display_name": _display_for(label),
                "color_hex": _color_for(label),
            },
        }

    # ------------------------------------------------------------------
    # Public read APIs
    # ------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "thermoscope-ai-v2",
            "spatial_backend": self.spatial_index.backend_name,
            "detections_loaded": len(self._enriched_cache),
            "sites_loaded": sum(self.spatial_index.site_counts.values()),
            "model_loaded": self.model_bundle.get("model_name") if self.model_bundle else None,
        }

    def get_taxonomy(self) -> dict[str, Any]:
        return taxonomy_payload()

    def get_benchmarks(self) -> dict[str, Any]:
        manifest_path = self.artifacts_dir / "benchmark_manifest.json"
        if not manifest_path.exists():
            return {
                "status": "not_trained",
                "message": "No benchmark manifest found yet. Run `thermoscope train` first.",
                "manifest": None,
            }
        return {
            "status": "ok",
            "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
        }

    def list_hotspots(
        self,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        labels: Sequence[str] | None = None,
        severities: Sequence[str] | None = None,
        priorities: Sequence[str] | None = None,
        provenances: Sequence[str] | None = None,
        requires_review: bool | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        label_set = set(labels) if labels else None
        sev_set = set(severities) if severities else None
        pri_set = set(priorities) if priorities else None
        prov_set = set(provenances) if provenances else None

        filtered: list[dict[str, Any]] = []
        for item in self._enriched_cache:
            if bbox is not None:
                min_lon, min_lat, max_lon, max_lat = bbox
                if not (
                    min_lat <= item["latitude"] <= max_lat
                    and min_lon <= item["longitude"] <= max_lon
                ):
                    continue
            if date_from and item["acq_date"] < date_from:
                continue
            if date_to and item["acq_date"] > date_to:
                continue
            cls = item["classification"]
            if label_set and cls["final_label"] not in label_set:
                continue
            if sev_set and cls["risk"]["severity"] not in sev_set:
                continue
            if pri_set and cls["risk"]["review_priority"] not in pri_set:
                continue
            if prov_set and cls["label_provenance"] not in prov_set:
                continue
            if requires_review is not None and cls["requires_human_review"] != requires_review:
                continue
            filtered.append(item)

        total = len(filtered)
        page = filtered[max(0, offset) : max(0, offset) + max(1, min(limit, 5000))]
        return {"total": total, "limit": limit, "offset": offset, "items": page}

    def hotspots_geojson(self, **filters: Any) -> dict[str, Any]:
        res = self.list_hotspots(limit=5000, offset=0, **filters)
        features = []
        for item in res["items"]:
            cls = item["classification"]
            features.append(
                {
                    "type": "Feature",
                    "id": item["id"],
                    "geometry": {
                        "type": "Point",
                        "coordinates": [item["longitude"], item["latitude"]],
                    },
                    "properties": {
                        "id": item["id"],
                        "label": cls["final_label"],
                        "display_name": cls["display_name"],
                        "color_hex": cls["color_hex"],
                        "decision_status": cls["decision_status"],
                        "label_provenance": cls["label_provenance"],
                        "confidence": cls["classification_confidence"],
                        "severity": cls["risk"]["severity"],
                        "hazard_score": cls["risk"]["hazard_score"],
                        "review_priority": cls["risk"]["review_priority"],
                        "requires_human_review": cls["requires_human_review"],
                        "conflict": cls["conflict"],
                        "frp": item["frp"],
                        "bright_ti4": item["bright_ti4"],
                        "acq_date": item["acq_date"],
                        "acq_time": item["acq_time"],
                        "daynight": item["daynight"],
                        "satellite": item["satellite"],
                    },
                }
            )
        return {"type": "FeatureCollection", "total": res["total"], "features": features}

    def get_hotspot(self, detection_id: int) -> dict[str, Any] | None:
        item = self._by_id.get(detection_id)
        if item is None:
            return None
        reviews = [
            dict(r)
            for r in self.repo.conn.execute(
                "SELECT * FROM analyst_reviews WHERE detection_id = ? ORDER BY id DESC",
                (detection_id,),
            ).fetchall()
        ]
        return {**item, "reviews": reviews}

    def get_stats(self) -> dict[str, Any]:
        by_label: Counter[str] = Counter()
        by_severity: Counter[str] = Counter()
        by_priority: Counter[str] = Counter()
        by_provenance: Counter[str] = Counter()
        by_date: Counter[str] = Counter()
        needs_review = 0
        conflicts = 0

        for item in self._enriched_cache:
            cls = item["classification"]
            by_label[cls["final_label"]] += 1
            by_severity[cls["risk"]["severity"]] += 1
            by_priority[cls["risk"]["review_priority"]] += 1
            by_provenance[cls["label_provenance"]] += 1
            by_date[item["acq_date"]] += 1
            if cls["requires_human_review"]:
                needs_review += 1
            if cls["conflict"]:
                conflicts += 1

        return {
            "total_detections": len(self._enriched_cache),
            "needs_review": needs_review,
            "conflicts": conflicts,
            "by_label": dict(by_label.most_common()),
            "by_severity": dict(by_severity.most_common()),
            "by_priority": dict(by_priority.most_common()),
            "by_provenance": dict(by_provenance.most_common()),
            "by_date": dict(sorted(by_date.items())),
            "db_summary": self.repo.summary_stats(),
        }

    # ------------------------------------------------------------------
    # On-demand single & batch analysis
    # ------------------------------------------------------------------
    def analyze_batch(self, detections: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        feature_rows = build_feature_rows(detections, self.spatial_index, worldcover=self.worldcover)
        out: list[dict[str, Any]] = []
        for feat in feature_rows:
            ml_pred = self._predict_with_bundle(feat)
            decision = fuse_decision(feat, model_prediction=ml_pred)
            out.append(self._serialize_item(feat, decision.to_dict()))
        return out

    # ------------------------------------------------------------------
    # Cached server-side Nominatim geocode proxy
    # ------------------------------------------------------------------
    def geocode(self, query: str, *, limit: int = 5) -> dict[str, Any]:
        q = query.strip()
        if not q:
            return {"query": "", "cached": False, "results": []}
        cache_key = f"{q.lower()}|{limit}"
        now = int(time.time())
        row = self.repo.conn.execute(
            "SELECT response_json, cached_at FROM geocode_cache WHERE query_key = ?",
            (cache_key,),
        ).fetchone()
        if row and (now - int(row["cached_at"])) < self.geocode_cache_ttl_s:
            return {"query": q, "cached": True, "results": json.loads(row["response_json"])}

        url = f"{NOMINATIM_URL}?format=json&q={urllib.parse.quote(q)}&limit={limit}&addressdetails=0"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "THERMOSCOPE-AI/2.0 (operational thermal monitoring)"},
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            results = json.loads(resp.read().decode("utf-8"))

        self.repo.conn.execute(
            "INSERT OR REPLACE INTO geocode_cache (query_key, response_json, cached_at) VALUES (?, ?, ?)",
            (cache_key, json.dumps(results, ensure_ascii=False), now),
        )
        self.repo.conn.commit()
        return {"query": q, "cached": False, "results": results}

    # ------------------------------------------------------------------
    # Analyst review queue & gold-label loop
    # ------------------------------------------------------------------
    def review_queue(self, *, limit: int = 50, include_reviewed: bool = False) -> list[dict[str, Any]]:
        candidates = [
            item
            for item in self._enriched_cache
            if include_reviewed or item["classification"]["label_provenance"] != "gold_analyst"
        ]
        candidates.sort(
            key=lambda it: (
                PRIORITY_ORDER.get(it["classification"]["risk"]["review_priority"], 9),
                0 if it["classification"]["conflict"] else 1,
                -float(it["classification"]["risk"]["hazard_score"]),
            )
        )
        return candidates[: max(1, min(limit, 500))]

    def submit_review(
        self,
        *,
        detection_id: int,
        reviewer: str,
        label: str,
        confidence_note: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        if detection_id not in self._by_id:
            raise KeyError(f"Detection id={detection_id} not found")
        review_id = self.repo.add_analyst_review(
            AnalystReviewRecord(
                detection_id=detection_id,
                reviewer=reviewer,
                label=label,
                confidence_note=confidence_note,
                notes=notes,
            )
        )
        # Refresh affected item immediately in memory (fast O(1) update!)
        item = self._by_id[detection_id]
        item["classification"]["final_label"] = label
        item["classification"]["display_name"] = _display_for(label)
        item["classification"]["color_hex"] = _color_for(label)
        item["classification"]["decision_status"] = "confirmed"
        item["classification"]["label_provenance"] = "gold_analyst"
        item["classification"]["classification_confidence"] = 1.0
        item["classification"]["requires_human_review"] = False
        item["classification"]["conflict"] = False
        item["classification"]["review_reason"] = None
        return {"review_id": review_id, "detection_id": detection_id, "label": label, "item": item}

    def export_gold_reviews(self) -> list[dict[str, Any]]:
        rows = self.repo.conn.execute(
            """
            SELECT r.id AS review_id, r.detection_id, r.reviewer, r.label,
                   r.confidence_note, r.notes, r.reviewed_at,
                   d.latitude, d.longitude, d.acq_date, d.acq_time, d.frp
            FROM analyst_reviews r
            INNER JOIN detections d ON d.id = r.detection_id
            ORDER BY r.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Admin ingestion triggers
    # ------------------------------------------------------------------
    def list_ingestion_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        rows = self.repo.conn.execute(
            "SELECT * FROM ingestion_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def trigger_firms_ingest(self, api_key: str, *, datasets: Sequence[str], days: int) -> dict[str, Any]:
        result = fetch_firms_live(api_key, self.repo, datasets=datasets, days=days)
        if result.get("inserted", 0) > 0:
            self.reload()
        return result
