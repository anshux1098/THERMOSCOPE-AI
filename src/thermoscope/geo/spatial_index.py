"""Per-category Haversine spatial index for fast nearest-site & radius queries.

Uses vectorized ``scikit-learn`` ``BallTree(metric="haversine")`` when
``numpy`` + ``scikit-learn`` are installed, and falls back to an exact
pure-Python grid-bucketed Haversine index otherwise. Both backends return
identical semantics and respect the canonical sentinel distance (999,000 m).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from thermoscope.core.taxonomy import OSM_CATEGORIES, SENTINEL_DISTANCE_M

EARTH_RADIUS_M = 6_371_000.0
DEFAULT_RADII_M: tuple[int, ...] = (1_000, 2_000, 5_000, 10_000)

try:  # Optional acceleration for production / ML environments
    import numpy as _np
    from sklearn.neighbors import BallTree as _BallTree

    _HAS_BALLTREE = True
except ImportError:  # pragma: no cover - tested via fallback path
    _np = None  # type: ignore[assignment]
    _BallTree = None  # type: ignore[assignment]
    _HAS_BALLTREE = False


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam * 0.5) ** 2
    )
    a = min(1.0, max(0.0, a))
    return EARTH_RADIUS_M * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


@dataclass(frozen=True)
class NearestSiteMatch:
    """Nearest spatial reference feature for a single category."""

    category: str
    distance_m: float
    found: bool
    site_name: str | None
    site_type: str | None
    source: str | None
    counts_within_m: dict[int, int]


class _GridCategoryIndex:
    """Pure-Python cell-grid Haversine index (exact fallback when sklearn is absent)."""

    def __init__(self, sites: list[dict[str, Any]], cell_deg: float = 0.25) -> None:
        self.sites = sites
        self.cell_deg = cell_deg
        self.cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, s in enumerate(sites):
            key = self._cell_key(float(s["latitude"]), float(s["longitude"]))
            self.cells[key].append(idx)

    def _cell_key(self, lat: float, lon: float) -> tuple[int, int]:
        return (int(math.floor(lat / self.cell_deg)), int(math.floor(lon / self.cell_deg)))

    def query(
        self,
        lat: float,
        lon: float,
        *,
        max_radius_m: float,
        radii_m: tuple[int, ...],
    ) -> tuple[float, dict[str, Any] | None, dict[int, int]]:
        if not self.sites:
            return SENTINEL_DISTANCE_M, None, {r: 0 for r in radii_m}

        cos_lat = max(0.05, math.cos(math.radians(lat)))
        dlat_deg = max_radius_m / 111_000.0
        dlon_deg = max_radius_m / (111_000.0 * cos_lat)
        min_r = int(math.floor((lat - dlat_deg) / self.cell_deg))
        max_r = int(math.floor((lat + dlat_deg) / self.cell_deg))
        min_c = int(math.floor((lon - dlon_deg) / self.cell_deg))
        max_c = int(math.floor((lon + dlon_deg) / self.cell_deg))

        nearest_d = float("inf")
        nearest_site: dict[str, Any] | None = None
        counts = {r: 0 for r in radii_m}

        for r_idx in range(min_r, max_r + 1):
            for c_idx in range(min_c, max_c + 1):
                for s_idx in self.cells.get((r_idx, c_idx), ()):
                    site = self.sites[s_idx]
                    d = haversine_m(lat, lon, float(site["latitude"]), float(site["longitude"]))
                    if d > max_radius_m:
                        continue
                    if d < nearest_d:
                        nearest_d = d
                        nearest_site = site
                    for radius in radii_m:
                        if d <= radius:
                            counts[radius] += 1

        if nearest_site is None:
            return SENTINEL_DISTANCE_M, None, counts
        return round(nearest_d, 1), nearest_site, counts


class _BallTreeCategoryIndex:
    """Vectorized sklearn BallTree Haversine index."""

    def __init__(self, sites: list[dict[str, Any]]) -> None:
        self.sites = sites
        if sites:
            coords = _np.radians(
                _np.array([[float(s["latitude"]), float(s["longitude"])] for s in sites], dtype=_np.float64)
            )
            self.tree = _BallTree(coords, metric="haversine")
        else:
            self.tree = None

    def query(
        self,
        lat: float,
        lon: float,
        *,
        max_radius_m: float,
        radii_m: tuple[int, ...],
    ) -> tuple[float, dict[str, Any] | None, dict[int, int]]:
        if self.tree is None:
            return SENTINEL_DISTANCE_M, None, {r: 0 for r in radii_m}

        pt = _np.radians(_np.array([[lat, lon]], dtype=_np.float64))
        max_rad = max_radius_m / EARTH_RADIUS_M
        idxs, dists = self.tree.query_radius(pt, r=max_rad, return_distance=True, sort_results=True)
        hit_idxs = idxs[0]
        hit_dists_m = dists[0] * EARTH_RADIUS_M

        counts = {r: int(_np.sum(hit_dists_m <= r)) for r in radii_m}
        if len(hit_idxs) == 0:
            return SENTINEL_DISTANCE_M, None, counts

        nearest_site = self.sites[int(hit_idxs[0])]
        return round(float(hit_dists_m[0]), 1), nearest_site, counts


class SpatialIndex:
    """Multi-category spatial index built once and reused across requests/batches."""

    def __init__(
        self,
        sites: Iterable[dict[str, Any]],
        *,
        categories: Sequence[str] = OSM_CATEGORIES,
        include_synthetic: bool = False,
        force_backend: str | None = None,
    ) -> None:
        self.categories = tuple(categories)
        grouped: dict[str, list[dict[str, Any]]] = {c: [] for c in self.categories}
        for site in sites:
            if not include_synthetic and site.get("is_synthetic"):
                continue
            cat = site.get("category")
            if cat in grouped:
                grouped[cat].append(site)

        use_balltree = _HAS_BALLTREE if force_backend is None else (force_backend == "balltree")
        if force_backend == "balltree" and not _HAS_BALLTREE:
            raise RuntimeError("BallTree backend requested but numpy/scikit-learn are not installed.")

        self.backend_name = "balltree" if use_balltree else "grid"
        self._indices: dict[str, _BallTreeCategoryIndex | _GridCategoryIndex] = {
            cat: (_BallTreeCategoryIndex(items) if use_balltree else _GridCategoryIndex(items))
            for cat, items in grouped.items()
        }
        self._counts = {cat: len(items) for cat, items in grouped.items()}

    @property
    def site_counts(self) -> dict[str, int]:
        return dict(self._counts)

    def query_point(
        self,
        lat: float,
        lon: float,
        *,
        max_radius_m: float = 20_000.0,
        radii_m: tuple[int, ...] = DEFAULT_RADII_M,
    ) -> dict[str, NearestSiteMatch]:
        """Query nearest distance and radius counts for all categories."""
        results: dict[str, NearestSiteMatch] = {}
        for cat in self.categories:
            dist_m, site, counts = self._indices[cat].query(
                lat, lon, max_radius_m=max_radius_m, radii_m=radii_m
            )
            results[cat] = NearestSiteMatch(
                category=cat,
                distance_m=dist_m,
                found=site is not None,
                site_name=(site.get("name") or None) if site else None,
                site_type=(site.get("site_type") or None) if site else None,
                source=(site.get("source") or None) if site else None,
                counts_within_m=counts,
            )
        return results

    def feature_dict(
        self,
        lat: float,
        lon: float,
        *,
        max_radius_m: float = 20_000.0,
        radii_m: tuple[int, ...] = DEFAULT_RADII_M,
    ) -> dict[str, Any]:
        """Return a flat, sentinel-safe spatial feature dictionary for a point."""
        matches = self.query_point(lat, lon, max_radius_m=max_radius_m, radii_m=radii_m)
        feats: dict[str, Any] = {}
        for cat, match in matches.items():
            feats[f"dist_{cat}_m"] = match.distance_m
            feats[f"dist_{cat}_km"] = (
                999.0 if not match.found else round(match.distance_m / 1000.0, 3)
            )
            for radius in radii_m:
                label = f"{radius // 1000}km" if radius % 1000 == 0 else f"{radius}m"
                feats[f"count_{cat}_{label}"] = match.counts_within_m[radius]
        return feats
