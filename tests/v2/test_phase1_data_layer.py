"""Phase 1 tests: SQLite WAL store, spatial index, and 5 ingestion adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thermoscope.cli import main as cli_main
from thermoscope.core.taxonomy import SENTINEL_DISTANCE_M
from thermoscope.db.models import AnalystReviewRecord
from thermoscope.db.repository import SqliteRepository
from thermoscope.geo.spatial_index import SpatialIndex, haversine_m
from thermoscope.ingest.firms import ingest_firms_csv, load_firms_csv_text
from thermoscope.ingest.flaring import ingest_flaring_file
from thermoscope.ingest.mining import ingest_mining_file
from thermoscope.ingest.osm import ingest_osm_json
from thermoscope.ingest.worldcover import (
    WorldCoverLookupService,
    map_worldcover_code,
    register_worldcover_tile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def test_detections_preserve_multiday_persistence_and_dedupe_identical_pass() -> None:
    csv_text = "\n".join(
        [
            "latitude,longitude,bright_ti4,bright_ti5,frp,acq_date,acq_time,satellite,confidence,daynight",
            "21.10000,72.60000,340.0,300.0,12.5,2026-09-01,0815,N,h,D",
            # Exact duplicate pass -> ignored
            "21.10000,72.60000,340.0,300.0,12.5,2026-09-01,0815,N,h,D",
            # Same coordinate on a DIFFERENT day -> MUST be preserved for persistence!
            "21.10000,72.60000,338.0,299.0,11.2,2026-09-02,0815,N,n,D",
            # Same coordinate at NIGHT with MODIS numeric confidence -> preserved!
            "21.10000,72.60000,335.0,295.0,9.8,2026-09-02,2045,N20,85,N",
        ]
    )
    with SqliteRepository(":memory:") as repo:
        seen, inserted = load_firms_csv_text(csv_text, repo)
        assert seen == 4
        assert inserted == 3
        rows = repo.fetch_detections()
        assert len(rows) == 3
        confs = {r["confidence"] for r in rows}
        assert confs == {"high", "nominal"}
        assert any(r["daynight"] == "N" for r in rows)


def test_ingest_firms_fixture_csv() -> None:
    with SqliteRepository(":memory:") as repo:
        res = ingest_firms_csv(FIXTURES_DIR / "firms_sample.csv", repo)
        assert res["seen"] == 25
        assert res["inserted"] == 25
        # Re-importing the exact same file is idempotent
        res2 = ingest_firms_csv(FIXTURES_DIR / "firms_sample.csv", repo)
        assert res2["inserted"] == 0


def test_osm_json_supports_legacy_and_versioned_and_quarantines_synthetic(tmp_path: Path) -> None:
    # Versioned format with one real site and one legacy synthetic proxy
    versioned = tmp_path / "osm_v3.json"
    versioned.write_text(
        json.dumps(
            {
                "schema_version": "v3",
                "sites": [
                    {
                        "id": 1001,
                        "osm_type": "way",
                        "lat": 22.3,
                        "lon": 73.1,
                        "tags": {"industrial": "refinery", "name": "Gujarat Refinery"},
                    },
                    {
                        "id": "synth_Jharia coalfield",
                        "osm_type": "node",
                        "lat": 23.7,
                        "lon": 86.45,
                        "site_type": "mining",
                        "category": "mining",
                        "tags": {"landuse": "quarry", "description": "Known mining region (synthetic proxy)"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    with SqliteRepository(":memory:") as repo:
        r1 = ingest_osm_json(FIXTURES_DIR / "osm_sample.json", repo, source="osm_fixture")
        assert r1["seen"] == 30
        r2 = ingest_osm_json(versioned, repo, source="osm_v3")
        assert r2["synthetic_quarantined"] == 1

        real_mining = repo.fetch_sites(categories=["mining"], include_synthetic=False)
        all_mining = repo.fetch_sites(categories=["mining"], include_synthetic=True)
        assert len(real_mining) == 0
        assert len(all_mining) == 1
        assert all_mining[0]["is_synthetic"] is True


def test_mining_geojson_polygon_centroid_and_csv(tmp_path: Path) -> None:
    gj = tmp_path / "mines.geojson"
    gj.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"id": "M1", "name": "Talcher Mine", "mineral": "coal", "state": "Odisha"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[85.0, 20.9], [85.2, 20.9], [85.2, 21.1], [85.0, 21.1], [85.0, 20.9]]],
                        },
                    },
                    {
                        "type": "Feature",
                        "properties": {"id": "synth_fake", "name": "Fake"},
                        "geometry": {"type": "Point", "coordinates": [86.0, 23.0]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    csv_file = tmp_path / "mines.csv"
    csv_file.write_text(
        "id,name,mineral,state,latitude,longitude\nM2,Bailadila,iron,Chhattisgarh,18.72,81.23\n",
        encoding="utf-8",
    )

    with SqliteRepository(":memory:") as repo:
        res_gj = ingest_mining_file(gj, repo)
        assert res_gj["seen"] == 1
        assert res_gj["skipped_synthetic"] == 1
        res_csv = ingest_mining_file(csv_file, repo)
        assert res_csv["seen"] == 1
        mines = repo.fetch_sites(categories=["mining"])
        assert len(mines) == 2
        assert {m["name"] for m in mines} == {"Talcher Mine", "Bailadila"}


def test_flaring_catalog_ingestion(tmp_path: Path) -> None:
    flare_csv = tmp_path / "flares.csv"
    flare_csv.write_text(
        "id,facility,Lat_DD,Lon_DD,BCM,Temp_BB,Year\nF1,Jamnagar Flare,22.34,69.85,0.42,1750,2025\n",
        encoding="utf-8",
    )
    with SqliteRepository(":memory:") as repo:
        res = ingest_flaring_file(flare_csv, repo)
        assert res["seen"] == 1
        sites = repo.fetch_sites(categories=["oil_gas"])
        assert len(sites) == 1
        assert sites[0]["site_type"] == "gas_flare"
        assert sites[0]["metadata"]["flare_volume_bcm"] == "0.42"


def test_worldcover_mapping_and_graceful_unavailable(tmp_path: Path) -> None:
    assert map_worldcover_code(10) == "forest"
    assert map_worldcover_code(40) == "agriculture"
    assert map_worldcover_code(50) == "built_up"
    assert map_worldcover_code(999) == "unknown"

    fake_tif = tmp_path / "ESA_WorldCover_N21E072.tif"
    fake_tif.write_bytes(b"placeholder")
    with SqliteRepository(":memory:") as repo:
        register_worldcover_tile(fake_tif, repo, bounds=(72.0, 21.0, 75.0, 24.0))
        svc = WorldCoverLookupService(repo.list_landcover_tiles())
        outside = svc.lookup(10.0, 77.0)
        assert outside.label == "unavailable"
        assert outside.source == "none"


def test_spatial_index_exact_distance_counts_and_synthetic_filter() -> None:
    sites = [
        {"category": "industry", "latitude": 21.1000, "longitude": 72.6000, "name": "Plant A", "site_type": "factory", "source": "osm", "is_synthetic": False},
        {"category": "industry", "latitude": 21.1200, "longitude": 72.6000, "name": "Plant B", "site_type": "factory", "source": "osm", "is_synthetic": False},
        {"category": "mining", "latitude": 21.1005, "longitude": 72.6005, "name": "Fake Mine", "site_type": "mining", "source": "proxy", "is_synthetic": True},
    ]
    idx = SpatialIndex(sites, include_synthetic=False, force_backend="grid")
    matches = idx.query_point(21.1000, 72.6000, max_radius_m=10_000.0)
    assert matches["industry"].found is True
    assert matches["industry"].distance_m == 0.0
    assert matches["industry"].counts_within_m[1000] == 1
    assert matches["industry"].counts_within_m[5000] == 2
    assert matches["mining"].found is False
    assert matches["mining"].distance_m == SENTINEL_DISTANCE_M

    expected = haversine_m(21.1000, 72.6000, 21.1200, 72.6000)
    assert 2200.0 < expected < 2250.0


def test_analyst_review_fk_and_cli_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_file = tmp_path / "test.db"
    with SqliteRepository(db_file) as repo:
        ingest_firms_csv(FIXTURES_DIR / "firms_sample.csv", repo)
        det = repo.fetch_detections(limit=1)[0]
        review_id = repo.add_analyst_review(
            AnalystReviewRecord(
                detection_id=det["id"],
                reviewer="analyst_1",
                label="gas_flare",
                notes="Confirmed against Nightfire catalog",
            )
        )
        assert review_id > 0

    rc = cli_main(["ingest", "status", "--db", str(db_file)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["detections"]["total"] == 25
    assert payload["analyst_reviews"] == 1
