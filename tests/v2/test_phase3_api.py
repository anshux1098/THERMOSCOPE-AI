"""Phase 3 tests: ThermoscopeService, role-aware auth, scheduler, GeoJSON, review loop, geocode cache."""

from __future__ import annotations

import json
import py_compile
import time
from pathlib import Path

import pytest

from thermoscope.api.auth import verify_role_key
from thermoscope.api.scheduler import PollingScheduler
from thermoscope.api.service import ThermoscopeService
from thermoscope.ingest.firms import ingest_firms_csv
from thermoscope.ingest.osm import ingest_osm_json

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def _build_temp_service(tmp_path: Path) -> ThermoscopeService:
    db_file = tmp_path / "api_test.db"
    svc = ThermoscopeService(db_file, artifacts_dir=tmp_path / "artifacts")
    ingest_firms_csv(FIXTURES_DIR / "firms_sample.csv", svc.repo)
    ingest_osm_json(FIXTURES_DIR / "osm_sample.json", svc.repo, source="osm_fixture")
    svc.reload()
    return svc


def test_fastapi_modules_compile_cleanly() -> None:
    py_compile.compile(str(REPO_ROOT / "src/thermoscope/api/schemas.py"), doraise=True)
    py_compile.compile(str(REPO_ROOT / "src/thermoscope/api/main.py"), doraise=True)


def test_auth_role_hierarchy_and_fail_closed() -> None:
    # Development with blank keys allows local dev bypass
    dev = verify_role_key(None, required_role="analyst", analyst_key="", admin_key="", environment="development")
    assert dev.allowed is True
    assert dev.principal is not None and dev.principal.role == "dev-local"

    # Production with blank keys MUST fail closed (503)
    prod_unconf = verify_role_key(None, required_role="admin", analyst_key="", admin_key="", environment="production")
    assert prod_unconf.allowed is False
    assert prod_unconf.status_code == 503

    # Wrong key -> 401
    bad = verify_role_key("wrong", required_role="analyst", analyst_key="a-key", admin_key="s-key", environment="production")
    assert bad.allowed is False
    assert bad.status_code == 401

    # Analyst key works on analyst, denied on admin
    assert verify_role_key("a-key", required_role="analyst", analyst_key="a-key", admin_key="s-key", environment="production").allowed is True
    assert verify_role_key("a-key", required_role="admin", analyst_key="a-key", admin_key="s-key", environment="production").allowed is False

    # Admin key satisfies BOTH analyst and admin
    assert verify_role_key("s-key", required_role="analyst", analyst_key="a-key", admin_key="s-key", environment="production").allowed is True
    assert verify_role_key("s-key", required_role="admin", analyst_key="a-key", admin_key="s-key", environment="production").allowed is True


def test_scheduler_disabled_noop() -> None:
    sched = PollingScheduler()
    started = sched.start(enabled=False, cron_expression="0 */6 * * *", job_fn=lambda: None)
    assert started is False
    assert sched.running is False
    sched.stop()


def test_service_health_taxonomy_stats_and_filtering(tmp_path: Path) -> None:
    svc = _build_temp_service(tmp_path)
    try:
        h = svc.health()
        assert h["status"] == "ok"
        assert h["detections_loaded"] == 25
        assert h["sites_loaded"] == 30

        tax = svc.get_taxonomy()
        assert len(tax["classes"]) == 7

        bm = svc.get_benchmarks()
        assert bm["status"] == "not_trained"

        stats = svc.get_stats()
        assert stats["total_detections"] == 25

        # Pagination
        page = svc.list_hotspots(limit=5, offset=2)
        assert page["total"] == 25
        assert len(page["items"]) == 5

        # GeoJSON structure
        gj = svc.hotspots_geojson()
        assert gj["type"] == "FeatureCollection"
        assert len(gj["features"]) == 25
        feat = gj["features"][0]
        assert feat["geometry"]["type"] == "Point"
        assert "color_hex" in feat["properties"]
        assert "hazard_score" in feat["properties"]
        assert "label_provenance" in feat["properties"]
    finally:
        svc.close()


def test_service_review_override_and_export(tmp_path: Path) -> None:
    svc = _build_temp_service(tmp_path)
    try:
        queue = svc.review_queue(limit=5)
        assert len(queue) == 5
        target_id = queue[0]["id"]

        res = svc.submit_review(
            detection_id=target_id,
            reviewer="analyst_test",
            label="gas_flare",
            notes="Verified against VIIRS Nightfire",
        )
        assert res["label"] == "gas_flare"

        detail = svc.get_hotspot(target_id)
        assert detail is not None
        assert detail["classification"]["label_provenance"] == "gold_analyst"
        assert detail["classification"]["decision_status"] == "confirmed"
        assert detail["classification"]["requires_human_review"] is False
        assert len(detail["reviews"]) == 1

        exported = svc.export_gold_reviews()
        assert len(exported) == 1
        assert exported[0]["label"] == "gas_flare"

        # Reviewed item disappears from unreviewed queue
        new_queue_ids = {item["id"] for item in svc.review_queue(limit=25, include_reviewed=False)}
        assert target_id not in new_queue_ids

        # Missing detection raises KeyError -> mapped to HTTP 404 by FastAPI
        with pytest.raises(KeyError):
            svc.submit_review(detection_id=999999, reviewer="a", label="gas_flare")
    finally:
        svc.close()


def test_service_batch_analysis_and_geocode_cache(tmp_path: Path) -> None:
    svc = _build_temp_service(tmp_path)
    try:
        results = svc.analyze_batch(
            [
                {
                    "latitude": 21.1,
                    "longitude": 72.6,
                    "frp": 55.0,
                    "bright_ti4": 360.0,
                    "acq_date": "2026-09-05",
                    "acq_time": "1400",
                    "satellite": "N20",
                    "daynight": "D",
                    "confidence": "high",
                }
            ]
        )
        assert len(results) == 1
        assert "risk" in results[0]["classification"]

        # Seed geocode cache directly and assert cached hit without network call
        now = int(time.time())
        svc.repo.conn.execute(
            "INSERT INTO geocode_cache (query_key, response_json, cached_at) VALUES (?, ?, ?)",
            ("mumbai|5", json.dumps([{"display_name": "Mumbai", "lat": "19.07", "lon": "72.87"}]), now),
        )
        svc.repo.conn.commit()
        geo = svc.geocode("Mumbai", limit=5)
        assert geo["cached"] is True
        assert geo["results"][0]["display_name"] == "Mumbai"
    finally:
        svc.close()
