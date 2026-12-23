"""ESA WorldCover 10m / Copernicus landcover tile registration & lookup.

Uses ``rasterio`` when installed with local GeoTIFF tiles registered in SQLite.
When offline or without ``rasterio``, lookups return ``landcover_class="unavailable"``
so downstream code never crashes or fabricates landcover labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thermoscope.db.models import LandcoverTileRecord
from thermoscope.db.repository import SqliteRepository

# Official ESA WorldCover v200 class codes
WORLDCOVER_CLASSES: dict[int, str] = {
    10: "forest",            # Tree cover
    20: "shrubland",         # Shrubland
    30: "grassland",         # Grassland
    40: "agriculture",       # Cropland
    50: "built_up",          # Built-up / urban / industrial footprint
    60: "bare_sparse",       # Bare / sparse vegetation
    70: "snow_ice",          # Snow and ice
    80: "water",             # Permanent water bodies
    90: "wetland",           # Herbaceous wetland
    95: "mangroves",         # Mangroves
    100: "moss_lichen",      # Moss and lichen
}

try:  # Optional geo extra (`pip install -e ".[geo]"`)
    import rasterio as _rasterio

    _HAS_RASTERIO = True
except ImportError:  # pragma: no cover
    _rasterio = None  # type: ignore[assignment]
    _HAS_RASTERIO = False


@dataclass(frozen=True)
class LandcoverLookup:
    """Result of querying landcover class at a ``(lat, lon)`` coordinate."""

    code: int | None
    label: str
    source: str
    tile_name: str | None = None


def map_worldcover_code(code: int | None) -> str:
    if code is None:
        return "unknown"
    return WORLDCOVER_CLASSES.get(int(code), "unknown")


def register_worldcover_tile(
    tile_path: Path | str,
    repo: SqliteRepository,
    *,
    source: str = "esa_worldcover",
    year: int | None = 2021,
    bounds: tuple[float, float, float, float] | None = None,
    resolution_m: float = 10.0,
) -> LandcoverTileRecord:
    """Register a local GeoTIFF landcover tile in SQLite metadata."""
    path = Path(tile_path)
    if not path.exists():
        raise FileNotFoundError(f"Landcover tile not found: {path}")

    if bounds is None:
        if not _HAS_RASTERIO:
            raise RuntimeError(
                "rasterio is not installed; install with `pip install -e \".[geo]\"` "
                "or pass explicit bounds=(min_lon, min_lat, max_lon, max_lat)."
            )
        with _rasterio.open(path) as ds:
            b = ds.bounds
            bounds = (float(b.left), float(b.bottom), float(b.right), float(b.top))

    tile = LandcoverTileRecord(
        source=source,
        tile_name=path.name,
        path=str(path.resolve()),
        min_lon=bounds[0],
        min_lat=bounds[1],
        max_lon=bounds[2],
        max_lat=bounds[3],
        resolution_m=resolution_m,
        year=year,
    )
    repo.register_landcover_tile(tile)
    return tile


class WorldCoverLookupService:
    """Read-only point lookup over registered ESA WorldCover GeoTIFF tiles."""

    def __init__(self, tiles: list[dict[str, Any]]) -> None:
        self.tiles = tiles

    def lookup(self, lat: float, lon: float) -> LandcoverLookup:
        matching = [
            t
            for t in self.tiles
            if t["min_lat"] <= lat <= t["max_lat"] and t["min_lon"] <= lon <= t["max_lon"]
        ]
        if not matching:
            return LandcoverLookup(code=None, label="unavailable", source="none")
        if not _HAS_RASTERIO:
            return LandcoverLookup(
                code=None,
                label="unavailable",
                source=matching[0]["source"],
                tile_name=matching[0]["tile_name"],
            )

        tile = matching[0]
        tile_path = Path(tile["path"])
        if not tile_path.exists():
            return LandcoverLookup(
                code=None,
                label="unavailable",
                source=tile["source"],
                tile_name=tile["tile_name"],
            )

        with _rasterio.open(tile_path) as ds:
            val = next(ds.sample([(lon, lat)]))[0]
            code = int(val)
            if code == 0:
                return LandcoverLookup(
                    code=None,
                    label="unknown",
                    source=tile["source"],
                    tile_name=tile["tile_name"],
                )
            return LandcoverLookup(
                code=code,
                label=map_worldcover_code(code),
                source=tile["source"],
                tile_name=tile["tile_name"],
            )
