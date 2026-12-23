"""Phase 0 foundation smoke tests for THERMOSCOPE-AI v2."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from thermoscope import __version__
from thermoscope.cli import main as cli_main
from thermoscope.core.logging import JsonFormatter, configure_logging, get_logger
from thermoscope.core.regions import INDIA_BBOX, INDIA_STATES, BBox, tile_bbox
from thermoscope.core.taxonomy import (
    CLASS_LABELS,
    CLASS_SPECS,
    OSM_CATEGORIES,
    HotspotClass,
    LabelProvenance,
    ReviewPriority,
    RiskSeverity,
    taxonomy_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def test_version_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == f"thermoscope-ai {__version__}"


def test_cli_placeholder_subcommand_returns_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["features"])
    assert rc == 2
    assert "features" in capsys.readouterr().err


def test_taxonomy_integrity() -> None:
    assert len(CLASS_SPECS) == 7
    assert len(set(CLASS_LABELS)) == 7
    assert HotspotClass.UNCLASSIFIED.value in CLASS_LABELS
    hex_re = re.compile(r"^#[0-9A-Fa-f]{6}$")
    for spec in CLASS_SPECS:
        assert hex_re.match(spec.color_hex), f"Invalid hex color for {spec.key}: {spec.color_hex}"
        assert spec.display_name.strip()
        assert spec.description.strip()

    payload = taxonomy_payload()
    assert len(payload["classes"]) == 7
    assert payload["osm_categories"] == list(OSM_CATEGORIES)
    assert LabelProvenance.GOLD_ANALYST.value in payload["provenance_values"]
    assert RiskSeverity.CRITICAL.value in payload["severity_values"]
    assert ReviewPriority.P1_URGENT.value in payload["review_priority_values"]


def test_regions_are_valid_and_within_india() -> None:
    assert INDIA_BBOX.min_lon < INDIA_BBOX.max_lon
    assert INDIA_BBOX.min_lat < INDIA_BBOX.max_lat
    # Verify previously broken madhya_pradesh coordinates are fixed
    mp = INDIA_STATES["madhya_pradesh"]
    assert mp.contains(23.2599, 77.4126)  # Bhopal

    for name, bbox in INDIA_STATES.items():
        assert bbox.min_lon < bbox.max_lon, f"{name} has invalid lon bounds"
        assert bbox.min_lat < bbox.max_lat, f"{name} has invalid lat bounds"
        assert bbox.min_lon >= INDIA_BBOX.min_lon - 0.1, f"{name} west of India"
        assert bbox.max_lon <= INDIA_BBOX.max_lon + 0.1, f"{name} east of India"
        assert bbox.min_lat >= INDIA_BBOX.min_lat - 0.1, f"{name} south of India"
        assert bbox.max_lat <= INDIA_BBOX.max_lat + 0.1, f"{name} north of India"

    tiles = tile_bbox(mp, rows=2, cols=2)
    assert len(tiles) == 4
    assert all(isinstance(t, BBox) for t in tiles)


def test_bbox_rejects_degenerate_and_swapped() -> None:
    with pytest.raises(ValueError):
        BBox(80.0, 20.0, 75.0, 25.0)
    with pytest.raises(ValueError):
        BBox(75.0, 25.0, 80.0, 25.0)


def test_bbox_format_orders() -> None:
    b = BBox(74.0, 21.0, 82.0, 27.0)
    assert b.as_firms_str() == "74.0,21.0,82.0,27.0"
    assert b.as_overpass_str() == "21.0,74.0,27.0,82.0"


def test_logging_json_formatter() -> None:
    configure_logging(level="INFO", fmt="json")
    logger = get_logger("thermoscope.test")
    record = logger.makeRecord(
        logger.name, 20, __file__, 1, "hello world", (), None
    )
    parsed = json.loads(JsonFormatter().format(record))
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "thermoscope.test"
    assert parsed["message"] == "hello world"
    assert "timestamp" in parsed


def test_config_does_not_mutate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pydantic_settings")
    from thermoscope.core.config import get_settings, reset_settings_cache

    monkeypatch.setenv("INDIA_BBOX", "70,10,90,30")
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com,https://admin.example.com")
    monkeypatch.setenv("ENABLE_SCHEDULER", "true")
    reset_settings_cache()
    try:
        settings = get_settings()
        assert os.environ["INDIA_BBOX"] == "70,10,90,30"
        assert settings.india_bbox == (70.0, 10.0, 90.0, 30.0)
        assert settings.cors_origins == ["https://app.example.com", "https://admin.example.com"]
        assert settings.enable_scheduler is True
    finally:
        reset_settings_cache()


def test_fixtures_present() -> None:
    assert (FIXTURES_DIR / "firms_sample.csv").exists()
    assert (FIXTURES_DIR / "osm_sample.json").exists()
