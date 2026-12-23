"""Phase 2 tests: causal features, tightened rules, risk separation, fusion, CV, calibration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thermoscope.core.taxonomy import (
    DecisionStatus,
    HotspotClass,
    LabelProvenance,
    ReviewPriority,
    RiskSeverity,
)
from thermoscope.features.builder import build_feature_rows
from thermoscope.features.schema import (
    MISSING_DISTANCE_KM,
    default_impute_value,
)
from thermoscope.geo.spatial_index import SpatialIndex
from thermoscope.intelligence.fusion import ModelPrediction, fuse_decision
from thermoscope.intelligence.risk import assess_risk
from thermoscope.intelligence.rules import evaluate_rules
from thermoscope.ml.calibration import expected_calibration_error, multiclass_brier_score
from thermoscope.ml.explain import compute_global_shap_importance, shap_available
from thermoscope.ml.splits import spatial_block_folds, temporal_forward_split

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_missing_distance_imputes_to_sentinel_not_zero() -> None:
    assert default_impute_value("dist_industry_km") == MISSING_DISTANCE_KM
    assert default_impute_value("dist_forest_km") == MISSING_DISTANCE_KM
    assert default_impute_value("dist_refinery_km") == 999.0
    assert default_impute_value("count_industry_5km") == 0.0
    assert default_impute_value("is_night") == -1.0


def test_causal_persistence_does_not_peek_into_future() -> None:
    detections = [
        {"id": 1, "latitude": 22.30, "longitude": 70.00, "frp": 8.0, "bright_ti4": 330.0, "bright_ti5": 295.0, "acq_date": "2026-09-01", "acq_time": "2100", "satellite": "N", "daynight": "N", "confidence": "high"},
        {"id": 2, "latitude": 22.30, "longitude": 70.00, "frp": 9.0, "bright_ti4": 332.0, "bright_ti5": 295.0, "acq_date": "2026-09-02", "acq_time": "2100", "satellite": "N", "daynight": "N", "confidence": "high"},
        {"id": 3, "latitude": 22.30, "longitude": 70.00, "frp": 10.0, "bright_ti4": 335.0, "bright_ti5": 296.0, "acq_date": "2026-09-03", "acq_time": "2100", "satellite": "N", "daynight": "N", "confidence": "high"},
    ]
    idx = SpatialIndex([], force_backend="grid")
    rows = build_feature_rows(detections, idx)
    # Day 1 sees ONLY itself (no future leakage from days 2 & 3!)
    assert rows[0]["persist_active_days_30d"] == 1.0
    assert rows[0]["persist_count_30d"] == 1.0
    # Day 3 sees days 1, 2, 3
    assert rows[2]["persist_active_days_30d"] == 3.0
    assert rows[2]["persist_night_ratio_30d"] == 1.0
    assert rows[2]["delta_t"] == 39.0


def test_rules_reject_distant_factory_and_low_frp_industrial_fire() -> None:
    # v1 bug case: 2.5 MW low-FRP detection 1.4 km from industry was called
    # "industrial_fire (confirmed, 0.99 confidence, 99.0 critical risk)"!
    low_frp_near_ind = {
        "frp": 2.5,
        "bright_ti4": 320.0,
        "dist_industry_m": 1400.0,
        "confidence": "nominal",
        "daynight": "D",
    }
    res = evaluate_rules(low_frp_near_ind)
    assert res.label != HotspotClass.INDUSTRIAL_FIRE.value

    # v1 bug case: 15 km from industry must NOT vote industrial_fire!
    far_from_ind = {
        "frp": 25.0,
        "bright_ti4": 340.0,
        "dist_industry_m": 15_000.0,
        "confidence": "high",
        "daynight": "D",
    }
    assert evaluate_rules(far_from_ind).label == HotspotClass.UNCLASSIFIED.value

    # Genuine high-energy fire 500 m from industry -> industrial_fire
    real_fire = {
        "frp": 42.0,
        "bright_ti4": 355.0,
        "dist_industry_m": 500.0,
        "confidence": "high",
        "daynight": "D",
    }
    assert evaluate_rules(real_fire).label == HotspotClass.INDUSTRIAL_FIRE.value


def test_rules_detect_true_ties_and_abstain() -> None:
    # Simultaneously satisfies rule_mining_thermal (1 vote) and rule_agricultural_burn (1 vote)
    # Wait: agricultural requires isolated from industry; use catalog flare + mining tie
    tied = {
        "frp": 8.0,
        "bright_ti4": 330.0,
        "confidence": "high",
        "daynight": "N",
        "dist_refinery_m": 800.0,
        "dist_mining_m": 800.0,
    }
    res = evaluate_rules(tied)
    assert res.tie_detected is True
    assert res.label == HotspotClass.UNCLASSIFIED.value


def test_risk_severity_is_independent_of_confidence() -> None:
    # Low-FRP unclassified point -> UNKNOWN severity (NOT critical like v1!)
    low_unk = assess_risk(
        {"frp": 2.0, "bright_ti4": 310.0, "dist_industry_m": 12_000.0},
        final_label=HotspotClass.UNCLASSIFIED.value,
        requires_human_review=True,
    )
    assert low_unk.severity == RiskSeverity.UNKNOWN
    assert low_unk.review_priority != ReviewPriority.P1_URGENT

    # Steady persistent low-FRP kiln -> damped LOW severity (NOT critical fire!)
    kiln = assess_risk(
        {"frp": 4.0, "bright_ti4": 318.0, "dist_industry_m": 500.0, "persist_active_days_30d": 5.0},
        final_label=HotspotClass.INDUSTRIAL_PROCESS_HEAT.value,
    )
    assert kiln.severity in (RiskSeverity.LOW, RiskSeverity.MEDIUM)
    assert kiln.hazard_score < 25.0

    # Extreme fire next to refinery -> CRITICAL + P1_URGENT
    major_fire = assess_risk(
        {"frp": 90.0, "bright_ti4": 365.0, "dist_refinery_m": 300.0, "cluster_count_2km_1d": 6},
        final_label=HotspotClass.INDUSTRIAL_FIRE.value,
    )
    assert major_fire.severity == RiskSeverity.CRITICAL
    assert major_fire.review_priority == ReviewPriority.P1_URGENT


def test_fusion_prevents_circular_confidence_boosting() -> None:
    rec = {"frp": 45.0, "bright_ti4": 350.0, "dist_industry_m": 600.0, "confidence": "high"}
    weak_ml = ModelPrediction(
        label=HotspotClass.INDUSTRIAL_FIRE.value,
        probability=0.97,
        probabilities={"industrial_fire": 0.97},
        trained_on_gold=False,
    )
    d = fuse_decision(rec, model_prediction=weak_ml)
    assert d.label_provenance == LabelProvenance.WEAK_SUPERVISION
    assert d.decision_status == DecisionStatus.PROBABLE
    # Must NOT boost 0.97 -> 0.99! Weak-supervision capped honestly at 0.85
    assert d.classification_confidence is not None
    assert d.classification_confidence <= 0.85

    # Conflict routes to NEEDS_REVIEW
    conflict_ml = ModelPrediction(
        label=HotspotClass.FOREST_NATURAL_FIRE.value,
        probability=0.80,
        probabilities={"forest_natural_fire": 0.80},
        trained_on_gold=True,
    )
    dc = fuse_decision(rec, model_prediction=conflict_ml)
    assert dc.conflict is True
    assert dc.requires_human_review is True
    assert dc.decision_status == DecisionStatus.NEEDS_REVIEW

    # Gold analyst review always wins
    dg = fuse_decision(rec, model_prediction=conflict_ml, analyst_label=HotspotClass.GAS_FLARE.value)
    assert dg.final_label == HotspotClass.GAS_FLARE.value
    assert dg.label_provenance == LabelProvenance.GOLD_ANALYST
    assert dg.decision_status == DecisionStatus.CONFIRMED


def test_spatial_block_cv_keeps_neighbors_in_same_fold() -> None:
    rows = [
        {"latitude": 10.1, "longitude": 76.1, "acq_date": "2026-09-01"},
        {"latitude": 10.11, "longitude": 76.11, "acq_date": "2026-09-01"},  # same 0.5 deg block
        {"latitude": 15.2, "longitude": 77.2, "acq_date": "2026-09-02"},
        {"latitude": 20.3, "longitude": 78.3, "acq_date": "2026-09-02"},
        {"latitude": 25.4, "longitude": 80.4, "acq_date": "2026-09-03"},
        {"latitude": 30.5, "longitude": 82.5, "acq_date": "2026-09-03"},
    ]
    folds = spatial_block_folds(rows, n_folds=3, block_deg=0.5)
    assert len(folds) == 3
    for tr, va in folds:
        # Indices 0 and 1 MUST always land on the same side of the split
        assert (0 in va) == (1 in va)
        assert not (set(tr) & set(va))

    t_tr, t_te, cutoff = temporal_forward_split(rows, test_fraction=0.33)
    assert cutoff == "2026-09-03"
    assert all(rows[i]["acq_date"] < cutoff for i in t_tr)
    assert all(rows[i]["acq_date"] >= cutoff for i in t_te)


def test_calibration_metrics_and_shap_graceful() -> None:
    # Perfectly calibrated predictions -> Brier = 0, ECE = 0
    y_true = [0, 1, 0, 1]
    perfect = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
    assert multiclass_brier_score(y_true, perfect) == 0.0
    assert expected_calibration_error(y_true, perfect)["ece"] == 0.0

    # Overconfident wrong predictions -> high Brier and ECE
    bad = [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    assert multiclass_brier_score(y_true, bad) == 2.0
    assert expected_calibration_error(y_true, bad)["ece"] == 1.0

    if not shap_available():
        out = compute_global_shap_importance(None, [], [])
        assert out["status"] == "unavailable"


def test_notebooks_are_valid_json() -> None:
    nb_dir = REPO_ROOT / "notebooks"
    files = sorted(nb_dir.glob("*.ipynb"))
    assert len(files) == 5
    for f in files:
        nb = json.loads(f.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 2
