"""Tightened, physically grounded domain labeling rules (v2).

Key fixes over v1:
- Eliminates the over-widened 20-40 km proximity gates that labeled random
  rural fires as "industrial_fire".
- Separates steady low-FRP industrial heat (``industrial_process_heat``) from
  high-energy active fires (``industrial_fire``).
- Uses real spatio-temporal persistence (``persist_active_days_30d``,
  ``persist_night_ratio_30d``) and WorldCover containment when available.
- True tie detection: any unresolved tie between classes returns
  ``unclassified`` instead of silently picking the first-inserted vote.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from thermoscope.core.taxonomy import HotspotClass

ABSTAIN: str | None = None

# Physically defensible proximity thresholds (meters)
INDUSTRY_FIRE_MAX_M = 1_500.0
INDUSTRY_PROCESS_MAX_M = 2_000.0
REFINERY_FLARE_MAX_M = 2_000.0
OIL_GAS_FLARE_MAX_M = 2_500.0
MINING_MAX_M = 3_000.0
POWER_PLANT_MAX_M = 2_500.0
FOREST_MAX_M = 3_000.0
AGRICULTURE_MAX_M = 3_000.0
ISOLATION_FROM_INDUSTRY_M = 2_500.0

# Thermal thresholds (MW / Kelvin)
FRP_INDUSTRIAL_FIRE_MIN_MW = 15.0
FRP_PROCESS_HEAT_MAX_MW = 15.0
FRP_FOREST_MIN_MW = 3.0
FRP_FOREST_HIGH_MW = 15.0
FRP_AGRI_MIN_MW = 2.0
FRP_AGRI_MAX_MW = 40.0
BRIGHT_ELEVATED_K = 330.0
BRIGHT_MODERATE_K = 315.0


def _num(rec: dict[str, Any], key: str) -> float | None:
    val = rec.get(key)
    if val is None or val == "":
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    if out != out:  # NaN
        return None
    return out


def _dist_m(rec: dict[str, Any], category: str) -> float | None:
    d = _num(rec, f"dist_{category}_m")
    if d is not None:
        return None if d >= 999_000.0 else d
    dk = _num(rec, f"dist_{category}_km")
    if dk is not None:
        return None if dk >= 999.0 else dk * 1000.0
    return None


def _is_night(rec: dict[str, Any]) -> bool | None:
    v = rec.get("is_night")
    if v in (1, 1.0, True):
        return True
    if v in (0, 0.0, False):
        return False
    dn = rec.get("daynight")
    if dn == "N":
        return True
    if dn == "D":
        return False
    return None


def _firms_type(rec: dict[str, Any]) -> int | None:
    v = _num(rec, "firms_type")
    return None if v is None else int(v)


def _worldcover(rec: dict[str, Any]) -> str:
    return str(rec.get("worldcover_label") or "unavailable").strip().lower()


# ---------------------------------------------------------------------------
# Labeling Functions
# ---------------------------------------------------------------------------
def rule_industrial_active_fire(rec: dict[str, Any]) -> str | None:
    """High-energy fire (FRP >= 15 MW) inside/adjacent (<= 1.5 km) to industry."""
    d_ind = _dist_m(rec, "industry")
    frp = _num(rec, "frp")
    bright = _num(rec, "bright_ti4")
    if d_ind is None or d_ind > INDUSTRY_FIRE_MAX_M:
        return ABSTAIN
    if frp is not None and frp >= FRP_INDUSTRIAL_FIRE_MIN_MW:
        return HotspotClass.INDUSTRIAL_FIRE.value
    if bright is not None and bright >= 355.0 and rec.get("confidence") == "high":
        return HotspotClass.INDUSTRIAL_FIRE.value
    return ABSTAIN


def rule_industrial_escalating_cluster(rec: dict[str, Any]) -> str | None:
    """Elevated heat near dense industrial zone (>= 3 sites in 2 km) with high confidence."""
    d_ind = _dist_m(rec, "industry")
    frp = _num(rec, "frp")
    bright = _num(rec, "bright_ti4")
    dense = (_num(rec, "count_industry_2km") or 0.0) >= 3.0
    if d_ind is not None and d_ind <= INDUSTRY_FIRE_MAX_M and dense:
        if (
            rec.get("confidence") == "high"
            and frp is not None
            and frp >= 12.0
            and bright is not None
            and bright >= BRIGHT_ELEVATED_K
        ):
            return HotspotClass.INDUSTRIAL_FIRE.value
    return ABSTAIN


def rule_catalog_gas_flare(rec: dict[str, Any]) -> str | None:
    """Known gas-flaring catalog or refinery/oil-gas site with flare/persistence signal."""
    d_ref = _dist_m(rec, "refinery")
    d_og = _dist_m(rec, "oil_gas")
    near_ref = d_ref is not None and d_ref <= REFINERY_FLARE_MAX_M
    near_og = d_og is not None and d_og <= OIL_GAS_FLARE_MAX_M
    if not (near_ref or near_og):
        return ABSTAIN

    night = _is_night(rec)
    active_days = _num(rec, "persist_active_days_30d") or 0.0
    night_ratio = _num(rec, "persist_night_ratio_30d") or 0.0
    ft = _firms_type(rec)
    if (
        night is True
        or ft == 3
        or active_days >= 2.0
        or night_ratio >= 0.4
        or rec.get("nearest_oil_gas_source") == "gas_flaring_catalog"
    ):
        return HotspotClass.GAS_FLARE.value
    return ABSTAIN


def rule_mining_thermal(rec: dict[str, Any]) -> str | None:
    """Active detection within 3 km of a verified REAL mining site."""
    d_min = _dist_m(rec, "mining")
    if d_min is None or d_min > MINING_MAX_M:
        return ABSTAIN
    frp = _num(rec, "frp")
    bright = _num(rec, "bright_ti4")
    if rec.get("confidence") == "low":
        return ABSTAIN
    if (frp is not None and frp >= 3.0) or (bright is not None and bright >= BRIGHT_MODERATE_K):
        return HotspotClass.MINING_ACTIVITY.value
    return ABSTAIN


def rule_agricultural_burn(rec: dict[str, Any]) -> str | None:
    """Moderate burn on cropland landcover or within 3 km of farmland, isolated from industry."""
    wc = _worldcover(rec)
    d_agri = _dist_m(rec, "agriculture")
    d_ind = _dist_m(rec, "industry")
    ft = _firms_type(rec)
    if ft is not None and ft not in (-1, 0):
        return ABSTAIN

    on_crop = (wc == "agriculture") or (d_agri is not None and d_agri <= AGRICULTURE_MAX_M)
    if not on_crop:
        return ABSTAIN
    isolated = d_ind is None or d_ind >= ISOLATION_FROM_INDUSTRY_M
    frp = _num(rec, "frp")
    if isolated and frp is not None and FRP_AGRI_MIN_MW <= frp <= FRP_AGRI_MAX_MW:
        return HotspotClass.AGRICULTURAL_BURN.value
    return ABSTAIN


def rule_forest_wildfire(rec: dict[str, Any]) -> str | None:
    """Vegetation fire on forest landcover or within 3 km of forest, away from industry."""
    wc = _worldcover(rec)
    d_for = _dist_m(rec, "forest")
    d_ind = _dist_m(rec, "industry")
    ft = _firms_type(rec)
    if ft is not None and ft not in (-1, 0):
        return ABSTAIN

    in_forest = (wc == "forest") or (d_for is not None and d_for <= FOREST_MAX_M)
    if not in_forest:
        return ABSTAIN
    isolated = d_ind is None or d_ind >= ISOLATION_FROM_INDUSTRY_M
    frp = _num(rec, "frp")
    if isolated and frp is not None and frp >= FRP_FOREST_MIN_MW:
        return HotspotClass.FOREST_NATURAL_FIRE.value
    return ABSTAIN


def rule_forest_high_intensity(rec: dict[str, Any]) -> str | None:
    """High-energy wildfire (>= 15 MW) on/near forest and closer to forest than agriculture."""
    d_for = _dist_m(rec, "forest")
    d_agri = _dist_m(rec, "agriculture")
    frp = _num(rec, "frp")
    if d_for is None or d_for > FOREST_MAX_M or frp is None or frp < FRP_FOREST_HIGH_MW:
        return ABSTAIN
    if d_agri is None or d_for < d_agri:
        return HotspotClass.FOREST_NATURAL_FIRE.value
    return ABSTAIN


def rule_industrial_process_heat(rec: dict[str, Any]) -> str | None:
    """Steady, low-to-moderate heat (FRP <= 15 MW) at industry or power plant."""
    d_ind = _dist_m(rec, "industry")
    d_pp = _dist_m(rec, "power_plant")
    near_ind = d_ind is not None and d_ind <= INDUSTRY_PROCESS_MAX_M
    near_pp = d_pp is not None and d_pp <= POWER_PLANT_MAX_M
    if not (near_ind or near_pp):
        return ABSTAIN

    frp = _num(rec, "frp")
    if frp is None or frp > FRP_PROCESS_HEAT_MAX_MW:
        return ABSTAIN

    ft = _firms_type(rec)
    night = _is_night(rec)
    active_days = _num(rec, "persist_active_days_30d") or 0.0
    if ft == 3 or active_days >= 2.0 or (night is True and frp <= 10.0) or (near_pp and frp >= 1.5):
        return HotspotClass.INDUSTRIAL_PROCESS_HEAT.value
    return ABSTAIN


RULE_FUNCTIONS: tuple[Callable[[dict[str, Any]], str | None], ...] = (
    rule_industrial_active_fire,
    rule_industrial_escalating_cluster,
    rule_catalog_gas_flare,
    rule_mining_thermal,
    rule_agricultural_burn,
    rule_forest_wildfire,
    rule_forest_high_intensity,
    rule_industrial_process_heat,
)


@dataclass(frozen=True)
class RuleConsensus:
    """Aggregated result from all physical domain rules with true tie detection."""

    label: str
    active_votes: int
    total_rules: int
    tie_detected: bool
    active_rules: dict[str, str]
    vote_counts: dict[str, int]


def evaluate_rules(record: dict[str, Any]) -> RuleConsensus:
    """Run all v2 physical rules and aggregate votes (ties -> ``unclassified``)."""
    active: dict[str, str] = {}
    for fn in RULE_FUNCTIONS:
        vote = fn(record)
        if vote is not None:
            active[fn.__name__] = vote

    if not active:
        return RuleConsensus(
            label=HotspotClass.UNCLASSIFIED.value,
            active_votes=0,
            total_rules=len(RULE_FUNCTIONS),
            tie_detected=False,
            active_rules={},
            vote_counts={},
        )

    counts = Counter(active.values())
    ranked = counts.most_common()
    top_label, top_count = ranked[0]
    tie = len(ranked) > 1 and ranked[1][1] == top_count

    return RuleConsensus(
        label=HotspotClass.UNCLASSIFIED.value if tie else top_label,
        active_votes=len(active),
        total_rules=len(RULE_FUNCTIONS),
        tie_detected=tie,
        active_rules=active,
        vote_counts=dict(counts),
    )
