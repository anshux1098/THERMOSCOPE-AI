"""Single authoritative classification taxonomy, colors, and policy enums.

Served directly to the frontend via ``GET /api/v1/metadata/taxonomy`` (Phase 3)
so backend and UI can never drift on labels, descriptions, or GIS colors again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class HotspotClass(StrEnum):
    """Canonical 7-class thermal source taxonomy."""

    INDUSTRIAL_FIRE = "industrial_fire"
    GAS_FLARE = "gas_flare"
    MINING_ACTIVITY = "mining_activity"
    AGRICULTURAL_BURN = "agricultural_burn"
    FOREST_NATURAL_FIRE = "forest_natural_fire"
    INDUSTRIAL_PROCESS_HEAT = "industrial_process_heat"
    UNCLASSIFIED = "unclassified"


class LabelProvenance(StrEnum):
    """Origin of a label — prevents conflating weak labels with gold truth."""

    GOLD_ANALYST = "gold_analyst"
    GOLD_CATALOG = "gold_catalog"
    WEAK_SUPERVISION = "weak_supervision"
    RULE_BASELINE = "rule_baseline"
    MODEL_PREDICTION = "model_prediction"
    ABSTAINED = "abstained"


class RiskSeverity(StrEnum):
    """Physical hazard severity — intentionally separate from confidence."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


class ReviewPriority(StrEnum):
    """Analyst triage queue urgency (combines severity, uncertainty, conflict)."""

    P1_URGENT = "p1_urgent"
    P2_HIGH = "p2_high"
    P3_NORMAL = "p3_normal"
    P4_LOW = "p4_low"


class DecisionStatus(StrEnum):
    """Decision state exposed to operators."""

    CONFIRMED = "confirmed"
    PROBABLE = "probable"
    NEEDS_REVIEW = "needs_review"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class ClassSpec:
    """Metadata describing a canonical thermal source class."""

    key: HotspotClass
    display_name: str
    short_label: str
    color_hex: str
    description: str
    is_persistent_candidate: bool
    default_severity: RiskSeverity


TAXONOMY_VERSION = "2.0.0"

CLASS_SPECS: tuple[ClassSpec, ...] = (
    ClassSpec(
        key=HotspotClass.INDUSTRIAL_FIRE,
        display_name="Industrial Fire",
        short_label="Ind. Fire",
        color_hex="#EF4444",
        description="Transient or escalating high-intensity fire inside or adjacent to industrial facilities.",
        is_persistent_candidate=False,
        default_severity=RiskSeverity.HIGH,
    ),
    ClassSpec(
        key=HotspotClass.GAS_FLARE,
        display_name="Gas Flare / Persistent Thermal Source",
        short_label="Gas Flare",
        color_hex="#F97316",
        description="Persistent thermal emission linked to oil/gas, petrochemical, or refinery flaring.",
        is_persistent_candidate=True,
        default_severity=RiskSeverity.MEDIUM,
    ),
    ClassSpec(
        key=HotspotClass.MINING_ACTIVITY,
        display_name="Mining Activity",
        short_label="Mining",
        color_hex="#A16207",
        description="Thermal signature associated with active mining, coal seams, quarries, or extraction.",
        is_persistent_candidate=True,
        default_severity=RiskSeverity.MEDIUM,
    ),
    ClassSpec(
        key=HotspotClass.AGRICULTURAL_BURN,
        display_name="Agricultural Burn",
        short_label="Agri. Burn",
        color_hex="#EAB308",
        description="Seasonal crop-residue or stubble burning occurring on agricultural landcover.",
        is_persistent_candidate=False,
        default_severity=RiskSeverity.LOW,
    ),
    ClassSpec(
        key=HotspotClass.FOREST_NATURAL_FIRE,
        display_name="Forest / Natural Fire",
        short_label="Forest Fire",
        color_hex="#16A34A",
        description="Wildfire or vegetation fire occurring in forest/woodland away from industrial zones.",
        is_persistent_candidate=False,
        default_severity=RiskSeverity.HIGH,
    ),
    ClassSpec(
        key=HotspotClass.INDUSTRIAL_PROCESS_HEAT,
        display_name="Industrial Process Heat",
        short_label="Process Heat",
        color_hex="#9333EA",
        description="Steady, expected operational heat from kilns, smelters, boilers, or power plants.",
        is_persistent_candidate=True,
        default_severity=RiskSeverity.LOW,
    ),
    ClassSpec(
        key=HotspotClass.UNCLASSIFIED,
        display_name="Unclassified / Needs Verification",
        short_label="Unclassified",
        color_hex="#64748B",
        description="Insufficient or conflicting evidence — abstained rather than guessed.",
        is_persistent_candidate=False,
        default_severity=RiskSeverity.UNKNOWN,
    ),
)

CLASS_SPEC_MAP: dict[HotspotClass, ClassSpec] = {spec.key: spec for spec in CLASS_SPECS}
CLASS_LABELS: tuple[str, ...] = tuple(spec.key.value for spec in CLASS_SPECS)

OSM_CATEGORIES: tuple[str, ...] = (
    "industry",
    "refinery",
    "oil_gas",
    "mining",
    "forest",
    "agriculture",
    "power_plant",
)

SENTINEL_DISTANCE_M: float = 999_000.0
SENTINEL_DISTANCE_KM: float = 999.0


def taxonomy_payload() -> dict[str, Any]:
    """Serializable taxonomy contract for API consumers and the frontend."""
    return {
        "version": TAXONOMY_VERSION,
        "classes": [
            {
                **asdict(spec),
                "key": spec.key.value,
                "default_severity": spec.default_severity.value,
            }
            for spec in CLASS_SPECS
        ],
        "osm_categories": list(OSM_CATEGORIES),
        "provenance_values": [p.value for p in LabelProvenance],
        "severity_values": [s.value for s in RiskSeverity],
        "review_priority_values": [r.value for r in ReviewPriority],
        "decision_status_values": [d.value for d in DecisionStatus],
        "sentinel_distance_m": SENTINEL_DISTANCE_M,
        "sentinel_distance_km": SENTINEL_DISTANCE_KM,
    }
