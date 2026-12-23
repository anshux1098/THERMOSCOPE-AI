"""Decoupled physical Risk Severity scoring and Analyst Review Priority ranking.

v1 defect fixed: ``risk_score`` used to equal ``hybrid_confidence * 100``,
turning a steady 2.5 MW kiln or unknown pixel into a "99.0 critical fire alert".
v2 keeps three orthogonal axes completely separate:
  1. ``classification_confidence`` — certainty about the label.
  2. ``risk_severity`` / ``hazard_score`` — physical danger to assets/people.
  3. ``review_priority`` — urgency for human analyst triage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from thermoscope.core.taxonomy import (
    HotspotClass,
    ReviewPriority,
    RiskSeverity,
)


@dataclass(frozen=True)
class RiskAssessment:
    """Orthogonal hazard and triage-priority assessment."""

    hazard_score: float  # 0..100 physical hazard score
    severity: RiskSeverity
    review_priority: ReviewPriority
    factors: tuple[str, ...]


def _f(rec: dict[str, Any], key: str, default: float | None = None) -> float | None:
    val = rec.get(key)
    if val is None or val == "":
        return default
    try:
        out = float(val)
        return default if out != out else out
    except (TypeError, ValueError):
        return default


def assess_risk(
    record: dict[str, Any],
    *,
    final_label: str,
    conflict: bool = False,
    requires_human_review: bool = False,
) -> RiskAssessment:
    """Compute physical hazard severity and analyst review priority independently of confidence."""
    frp = _f(record, "frp", 0.0) or 0.0
    bright = _f(record, "bright_ti4", 300.0) or 300.0
    d_ind_m = _f(record, "dist_industry_m", 999_000.0) or 999_000.0
    d_ref_m = _f(record, "dist_refinery_m", 999_000.0) or 999_000.0
    d_for_m = _f(record, "dist_forest_m", 999_000.0) or 999_000.0
    cluster = _f(record, "cluster_count_2km_1d", 0.0) or 0.0
    persist_days = _f(record, "persist_active_days_30d", 0.0) or 0.0

    score = 0.0
    factors: list[str] = []

    # 1. Thermal energy component (0..45 pts)
    if frp >= 50.0:
        score += 45.0
        factors.append(f"Extreme FRP ({frp:.1f} MW)")
    elif frp >= 20.0:
        score += 32.0
        factors.append(f"High FRP ({frp:.1f} MW)")
    elif frp >= 10.0:
        score += 20.0
        factors.append(f"Moderate FRP ({frp:.1f} MW)")
    elif frp >= 4.0:
        score += 10.0
    else:
        score += 4.0

    # 2. Brightness component (0..15 pts)
    if bright >= 360.0:
        score += 15.0
        factors.append(f"Very high brightness ({bright:.0f} K)")
    elif bright >= 340.0:
        score += 10.0
    elif bright >= 325.0:
        score += 5.0

    # 3. Asset / vulnerability exposure (0..25 pts)
    if d_ref_m <= 2_000.0:
        score += 25.0
        factors.append("Adjacent to refinery (<= 2 km)")
    elif d_ind_m <= 1_500.0:
        score += 20.0
        factors.append("Adjacent to industrial facility (<= 1.5 km)")
    elif d_for_m <= 2_000.0:
        score += 16.0
        factors.append("Within/near forest cover (<= 2 km)")

    # 4. Spread / cluster escalation (0..15 pts)
    if cluster >= 5:
        score += 15.0
        factors.append(f"Large active cluster ({int(cluster)} nearby detections)")
    elif cluster >= 2:
        score += 8.0
        factors.append(f"Active cluster ({int(cluster)} nearby detections)")

    # Expected persistent operational heat (process heat / routine flare) gets damped
    if final_label == HotspotClass.INDUSTRIAL_PROCESS_HEAT.value and frp < 15.0 and persist_days >= 2:
        score *= 0.45
        factors.append("Expected steady operational heat (damped)")
    elif final_label == HotspotClass.GAS_FLARE.value and frp < 20.0 and persist_days >= 2:
        score *= 0.65
        factors.append("Persistent flare signature (damped)")

    score = round(max(0.0, min(100.0, score)), 1)

    if final_label == HotspotClass.UNCLASSIFIED.value and frp < 10.0:
        severity = RiskSeverity.UNKNOWN
    elif score >= 75.0:
        severity = RiskSeverity.CRITICAL
    elif score >= 50.0:
        severity = RiskSeverity.HIGH
    elif score >= 25.0:
        severity = RiskSeverity.MEDIUM
    else:
        severity = RiskSeverity.LOW

    # Analyst Review Priority: urgency depends on BOTH hazard and disagreement
    if severity == RiskSeverity.CRITICAL or (conflict and frp >= 15.0):
        priority = ReviewPriority.P1_URGENT
    elif conflict or (severity == RiskSeverity.HIGH and requires_human_review):
        priority = ReviewPriority.P2_HIGH
    elif requires_human_review or severity == RiskSeverity.MEDIUM:
        priority = ReviewPriority.P3_NORMAL
    else:
        priority = ReviewPriority.P4_LOW

    return RiskAssessment(
        hazard_score=score,
        severity=severity,
        review_priority=priority,
        factors=tuple(factors),
    )
