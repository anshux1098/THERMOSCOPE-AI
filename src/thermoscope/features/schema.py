"""Single authoritative v2 ML feature schema and ablation groups.

Eliminates all 7 dead/duplicate features from v1 (``dist_industrial_zone``,
redundant binary flags, and bucket-encoded ``count_*_5km``), and adds the
missing physical discriminators: ``delta_t``, ``is_night``, temporal/seasonal
cycles, spatio-temporal persistence, and local cluster density.
"""

from __future__ import annotations

from thermoscope.core.taxonomy import OSM_CATEGORIES, SENTINEL_DISTANCE_KM

MISSING_DISTANCE_KM: float = SENTINEL_DISTANCE_KM

THERMAL_FEATURES: tuple[str, ...] = (
    "frp",
    "bright_ti4",
    "bright_ti5",
    "delta_t",
    "confidence_num",
    "is_night",
)

SPATIAL_DISTANCE_FEATURES: tuple[str, ...] = tuple(f"dist_{cat}_km" for cat in OSM_CATEGORIES)

SPATIAL_COUNT_FEATURES: tuple[str, ...] = (
    "count_industry_1km",
    "count_industry_2km",
    "count_industry_5km",
    "count_refinery_2km",
    "count_refinery_5km",
    "count_oil_gas_2km",
    "count_oil_gas_5km",
    "count_mining_2km",
    "count_mining_5km",
    "count_power_plant_2km",
    "count_power_plant_5km",
    "count_forest_2km",
    "count_forest_5km",
    "count_agriculture_2km",
    "count_agriculture_5km",
)

PERSISTENCE_FEATURES: tuple[str, ...] = (
    "persist_count_7d",
    "persist_count_30d",
    "persist_active_days_30d",
    "persist_night_ratio_30d",
    "persist_frp_mean_30d",
    "persist_frp_max_30d",
    "persist_frp_std_30d",
    "cluster_count_2km_1d",
)

TEMPORAL_FEATURES: tuple[str, ...] = (
    "hour_utc",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    THERMAL_FEATURES
    + SPATIAL_DISTANCE_FEATURES
    + SPATIAL_COUNT_FEATURES
    + PERSISTENCE_FEATURES
    + TEMPORAL_FEATURES
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("worldcover_label",)

# Clean ablation suites so ML engineers can measure the real value of each feature group
ABLATION_GROUPS: dict[str, tuple[str, ...]] = {
    "thermal_only": THERMAL_FEATURES,
    "thermal_spatial": THERMAL_FEATURES + SPATIAL_DISTANCE_FEATURES + SPATIAL_COUNT_FEATURES,
    "thermal_spatial_persistence": (
        THERMAL_FEATURES
        + SPATIAL_DISTANCE_FEATURES
        + SPATIAL_COUNT_FEATURES
        + PERSISTENCE_FEATURES
        + TEMPORAL_FEATURES
    ),
}

META_COLUMNS: tuple[str, ...] = (
    "detection_id",
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "daynight",
    "confidence",
    "firms_type",
)

DISTANCE_FEATURE_SET: frozenset[str] = frozenset(SPATIAL_DISTANCE_FEATURES)
COUNT_FEATURE_SET: frozenset[str] = frozenset(SPATIAL_COUNT_FEATURES)


def default_impute_value(feature_name: str) -> float:
    """Honest default imputation when a feature is missing.

    CRITICAL v2 FIX: missing distances MUST default to ``999.0`` km (far away /
    unknown), NEVER ``0.0`` km (which falsely places detections inside a factory!).
    """
    if feature_name in DISTANCE_FEATURE_SET:
        return MISSING_DISTANCE_KM
    if feature_name in COUNT_FEATURE_SET:
        return 0.0
    if feature_name == "is_night":
        return -1.0  # unknown tri-state
    return float("nan")
