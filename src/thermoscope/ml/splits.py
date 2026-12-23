"""Leakage-free validation splits for geospatial time-series detections.

Why random K-fold lies on satellite fire data:
Adjacent pixels from the same fire cluster or same refinery flare share
identical coordinates and distances. Random splitting puts one pixel in train
and its neighbor 200 m away in test — inflating accuracy unrealistically!

This module provides two honest splits:
  1. ``spatial_block_folds``   — groups rows by geographic grid cell (e.g. 0.5 deg).
  2. ``temporal_forward_split`` — trains strictly on earlier dates, tests on later dates.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any


def spatial_block_id(lat: float, lon: float, block_deg: float = 0.5) -> str:
    """Deterministic spatial grid cell ID (0.5 deg ~ 55 km at the equator)."""
    r = int(math.floor(lat / block_deg))
    c = int(math.floor(lon / block_deg))
    return f"blk_{r}_{c}"


def spatial_block_folds(
    rows: Sequence[dict[str, Any]],
    *,
    n_folds: int = 5,
    block_deg: float = 0.5,
) -> list[tuple[list[int], list[int]]]:
    """Return ``[(train_idx, val_idx), ...]`` grouped strictly by spatial block."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    blocks: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        bid = spatial_block_id(float(row["latitude"]), float(row["longitude"]), block_deg=block_deg)
        blocks[bid].append(idx)

    if len(blocks) < n_folds:
        raise ValueError(
            f"Only {len(blocks)} unique spatial block(s) found for n_folds={n_folds}; "
            "reduce block_deg or n_folds."
        )

    # Deterministic assignment balanced by block hash
    fold_buckets: list[list[int]] = [[] for _ in range(n_folds)]
    for bid in sorted(blocks.keys()):
        h = int(hashlib.blake2b(bid.encode("utf-8"), digest_size=4).hexdigest(), 16)
        fold_buckets[h % n_folds].extend(blocks[bid])

    # Ensure no empty fold if hash collisions occurred on small datasets
    if any(not b for b in fold_buckets):
        fold_buckets = [[] for _ in range(n_folds)]
        for i, bid in enumerate(sorted(blocks.keys())):
            fold_buckets[i % n_folds].extend(blocks[bid])

    all_folds: list[tuple[list[int], list[int]]] = []
    for k in range(n_folds):
        val_set = set(fold_buckets[k])
        val_idx = sorted(val_set)
        train_idx = [i for i in range(len(rows)) if i not in val_set]
        all_folds.append((train_idx, val_idx))
    return all_folds


def temporal_forward_split(
    rows: Sequence[dict[str, Any]],
    *,
    test_fraction: float = 0.2,
) -> tuple[list[int], list[int], str]:
    """Train strictly on earlier ``acq_date`` values, test on later dates.

    Returns ``(train_idx, test_idx, cutoff_date)``.
    """
    if not (0.0 < test_fraction < 1.0):
        raise ValueError("test_fraction must be in (0, 1)")
    unique_dates = sorted({str(r.get("acq_date") or "")[:10] for r in rows if r.get("acq_date")})
    if len(unique_dates) < 2:
        raise ValueError("Need at least 2 unique acq_date values for a temporal forward split.")

    n_test_dates = max(1, int(round(len(unique_dates) * test_fraction)))
    if n_test_dates >= len(unique_dates):
        n_test_dates = 1
    cutoff_date = unique_dates[-n_test_dates]

    train_idx: list[int] = []
    test_idx: list[int] = []
    for i, r in enumerate(rows):
        d = str(r.get("acq_date") or "")[:10]
        if d >= cutoff_date:
            test_idx.append(i)
        else:
            train_idx.append(i)
    return train_idx, test_idx, cutoff_date
