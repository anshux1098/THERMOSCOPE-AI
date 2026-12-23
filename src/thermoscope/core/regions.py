"""Canonical India bounding-box registry (single source of truth).

Fixes all v1 bbox bugs:
- ``fetch_mining.py`` queried Europe/North Africa ``(20, -10, 40, 40)``.
- ``fetch_osm_daily.py`` swapped lat/lon for ``madhya_pradesh``.
- ``fetch_state.py`` had zero-height bboxes for ``up_central``, ``bihar_north``,
  and ``bihar_south``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BBox:
    """Geographic bounding box in WGS84 degrees (lon/lat order)."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def __post_init__(self) -> None:
        if not (-180.0 <= self.min_lon < self.max_lon <= 180.0):
            raise ValueError(f"Invalid longitude bounds: ({self.min_lon}, {self.max_lon})")
        if not (-90.0 <= self.min_lat < self.max_lat <= 90.0):
            raise ValueError(f"Invalid latitude bounds: ({self.min_lat}, {self.max_lat})")

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    def as_firms_str(self) -> str:
        """NASA FIRMS Area API order: west,south,east,north."""
        return f"{self.min_lon},{self.min_lat},{self.max_lon},{self.max_lat}"

    def as_overpass_str(self) -> str:
        """Overpass QL order: south,west,north,east."""
        return f"{self.min_lat},{self.min_lon},{self.max_lat},{self.max_lon}"

    def contains(self, lat: float, lon: float) -> bool:
        return self.min_lat <= lat <= self.max_lat and self.min_lon <= lon <= self.max_lon


INDIA_BBOX = BBox(min_lon=68.0, min_lat=6.0, max_lon=97.5, max_lat=37.5)

INDIA_STATES: dict[str, BBox] = {
    "andaman_nicobar": BBox(92.15, 6.70, 94.00, 13.70),
    "andhra_pradesh": BBox(76.75, 12.60, 84.80, 19.20),
    "arunachal_pradesh": BBox(91.55, 26.65, 97.45, 29.50),
    "assam": BBox(89.65, 24.10, 96.05, 28.00),
    "bihar": BBox(83.30, 24.25, 88.35, 27.90),
    "chhattisgarh": BBox(80.20, 17.75, 84.45, 24.15),
    "delhi": BBox(76.80, 28.40, 77.40, 28.90),
    "goa": BBox(73.65, 14.85, 74.35, 15.85),
    "gujarat": BBox(68.10, 20.05, 74.50, 24.75),
    "haryana": BBox(74.40, 27.60, 77.65, 31.00),
    "himachal_pradesh": BBox(75.55, 30.35, 79.05, 33.25),
    "jammu_kashmir": BBox(73.70, 32.25, 80.35, 35.60),
    "jharkhand": BBox(83.30, 21.95, 87.95, 25.35),
    "karnataka": BBox(74.05, 11.55, 78.60, 18.50),
    "kerala": BBox(74.85, 8.15, 77.45, 12.85),
    "ladakh": BBox(75.45, 32.20, 79.60, 36.90),
    "madhya_pradesh": BBox(74.00, 21.05, 82.85, 26.95),
    "maharashtra": BBox(72.60, 15.60, 80.95, 22.05),
    "manipur": BBox(92.95, 23.80, 94.80, 25.70),
    "meghalaya": BBox(89.80, 25.00, 92.85, 26.15),
    "mizoram": BBox(92.25, 21.95, 93.45, 24.55),
    "nagaland": BBox(93.30, 25.15, 95.30, 27.10),
    "odisha": BBox(81.35, 17.75, 87.50, 22.60),
    "punjab": BBox(73.85, 29.50, 76.95, 32.60),
    "rajasthan": BBox(69.45, 23.05, 78.30, 30.25),
    "sikkim": BBox(88.00, 27.05, 88.95, 28.15),
    "tamil_nadu": BBox(76.20, 8.05, 80.40, 13.60),
    "telangana": BBox(77.20, 15.80, 81.90, 20.00),
    "tripura": BBox(91.15, 22.90, 92.40, 24.55),
    "uttar_pradesh": BBox(77.05, 23.85, 84.70, 30.45),
    "uttarakhand": BBox(77.55, 28.70, 81.05, 31.50),
    "west_bengal": BBox(85.80, 21.50, 89.95, 27.30),
}


def tile_bbox(bbox: BBox, rows: int = 2, cols: int = 2) -> list[BBox]:
    """Split a large state bounding box into non-overlapping valid tiles for Overpass."""
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    lon_step = (bbox.max_lon - bbox.min_lon) / cols
    lat_step = (bbox.max_lat - bbox.min_lat) / rows
    tiles: list[BBox] = []
    for r in range(rows):
        for c in range(cols):
            tiles.append(
                BBox(
                    min_lon=round(bbox.min_lon + c * lon_step, 4),
                    min_lat=round(bbox.min_lat + r * lat_step, 4),
                    max_lon=round(bbox.min_lon + (c + 1) * lon_step, 4),
                    max_lat=round(bbox.min_lat + (r + 1) * lat_step, 4),
                )
            )
    return tiles
