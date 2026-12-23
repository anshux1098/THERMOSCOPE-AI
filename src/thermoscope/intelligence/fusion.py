"""Provenance-tracked multi-signal decision fusion (zero circular boosting).

v1 defect fixed: XGBoost trained strictly on rule labels used to have its
confidence boosted on agreement with those same rules as "independent confirmation".
v2 tracks ``label_provenance`` explicitly and NEVER inflates confidence from
rule-ML self-agreement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from thermoscope.core.taxonomy import (
    DecisionStatus,
    HotspotClass,
    LabelProvenance,
)
from thermoscope.intelligence.risk import RiskAssessment, assess_risk
from thermoscope.intelligence.rules import RuleConsensus, evaluate_rules


@dataclass(frozen=True)
class ModelPrediction:
    """Optional calibrated ML model prediction passed into fusion."""

    label: str
    probability: float
    probabilities: dict[str, float]
    trained_on_gold: bool = False


@dataclass(frozen=True)
class ClassificationDecision:
    """Full transparent decision envelope for a single detection."""

    final_label: str
    decision_status: DecisionStatus
    label_provenance: LabelProvenance
    classification_confidence: float | None
    conflict: bool
    requires_human_review: bool
    review_reason: str | None
    risk: RiskAssessment
    rule_consensus: RuleConsensus
    model_prediction: ModelPrediction | None
    explanation: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_label": self.final_label,
            "decision_status": self.decision_status.value,
            "label_provenance": self.label_provenance.value,
            "classification_confidence": self.classification_confidence,
            "conflict": self.conflict,
            "requires_human_review": self.requires_human_review,
            "review_reason": self.review_reason,
            "risk": {
                "hazard_score": self.risk.hazard_score,
                "severity": self.risk.severity.value,
                "review_priority": self.risk.review_priority.value,
                "factors": list(self.risk.factors),
            },
            "rule_engine": asdict(self.rule_consensus),
            "model_engine": asdict(self.model_prediction) if self.model_prediction else None,
            "explanation": list(self.explanation),
        }


def fuse_decision(
    record: dict[str, Any],
    *,
    model_prediction: ModelPrediction | None = None,
    analyst_label: str | None = None,
    ml_min_prob: float = 0.65,
) -> ClassificationDecision:
    """Combine analyst gold override, physical rules, and optional ML honestly."""
    rules = evaluate_rules(record)
    explanation: list[str] = []

    # 1. Gold analyst review always wins
    if analyst_label:
        explanation.append(f"Verified directly by human analyst as '{analyst_label}'.")
        risk = assess_risk(record, final_label=analyst_label, conflict=False, requires_human_review=False)
        return ClassificationDecision(
            final_label=analyst_label,
            decision_status=DecisionStatus.CONFIRMED,
            label_provenance=LabelProvenance.GOLD_ANALYST,
            classification_confidence=1.0,
            conflict=False,
            requires_human_review=False,
            review_reason=None,
            risk=risk,
            rule_consensus=rules,
            model_prediction=model_prediction,
            explanation=tuple(explanation),
        )

    rule_decided = rules.label != HotspotClass.UNCLASSIFIED.value
    ml_decided = (
        model_prediction is not None
        and model_prediction.label != HotspotClass.UNCLASSIFIED.value
        and model_prediction.probability >= ml_min_prob
    )

    conflict = False
    requires_review = False
    review_reason: str | None = None
    final_label = HotspotClass.UNCLASSIFIED.value
    status = DecisionStatus.UNCERTAIN
    provenance = LabelProvenance.ABSTAINED
    confidence: float | None = None

    if rules.tie_detected:
        explanation.append(
            f"Rule tie detected across {rules.active_votes} active rules ({rules.vote_counts}); abstained safely."
        )
        requires_review = True
        review_reason = "Physical rules tied between competing classes."
        status = DecisionStatus.NEEDS_REVIEW
    elif rule_decided and ml_decided and model_prediction is not None:
        if rules.label == model_prediction.label:
            final_label = rules.label
            # Honest provenance: only call it confirmed if the ML model was trained on gold labels
            if model_prediction.trained_on_gold:
                status = DecisionStatus.CONFIRMED
                provenance = LabelProvenance.MODEL_PREDICTION
                confidence = round(model_prediction.probability, 4)
                explanation.append(
                    f"Rules and gold-trained ML agree on '{final_label}' ({model_prediction.probability:.1%})."
                )
            else:
                status = DecisionStatus.PROBABLE
                provenance = LabelProvenance.WEAK_SUPERVISION
                # NO circular boost — report calibrated model prob honestly capped at 0.85
                confidence = round(min(0.85, model_prediction.probability), 4)
                explanation.append(
                    f"Rules and weak-supervision ML agree on '{final_label}' (no confidence boost applied; "
                    "ML was not yet trained on independent gold labels)."
                )
        else:
            conflict = True
            requires_review = True
            status = DecisionStatus.NEEDS_REVIEW
            provenance = LabelProvenance.ABSTAINED
            review_reason = (
                f"Conflict: physical rules voted '{rules.label}' while ML predicted "
                f"'{model_prediction.label}' ({model_prediction.probability:.1%})."
            )
            explanation.append(review_reason)
    elif rule_decided:
        final_label = rules.label
        status = DecisionStatus.PROBABLE
        provenance = LabelProvenance.RULE_BASELINE
        confidence = None  # Pure rules are deterministic, not calibrated probabilities
        explanation.append(
            f"Physical rules voted '{final_label}' ({', '.join(rules.active_rules.keys())})."
        )
    elif ml_decided and model_prediction is not None:
        final_label = model_prediction.label
        status = DecisionStatus.PROBABLE
        provenance = (
            LabelProvenance.MODEL_PREDICTION
            if model_prediction.trained_on_gold
            else LabelProvenance.WEAK_SUPERVISION
        )
        confidence = round(model_prediction.probability, 4)
        requires_review = not model_prediction.trained_on_gold
        if requires_review:
            review_reason = "Predicted solely by weak-supervision model without rule confirmation."
        explanation.append(
            f"ML predicted '{final_label}' ({model_prediction.probability:.1%}); physical rules abstained."
        )
    else:
        requires_review = True
        status = DecisionStatus.UNCERTAIN
        provenance = LabelProvenance.ABSTAINED
        review_reason = "Insufficient spatial, thermal, or persistence evidence."
        explanation.append(review_reason)

    risk = assess_risk(
        record,
        final_label=final_label,
        conflict=conflict,
        requires_human_review=requires_review,
    )
    return ClassificationDecision(
        final_label=final_label,
        decision_status=status,
        label_provenance=provenance,
        classification_confidence=confidence,
        conflict=conflict,
        requires_human_review=requires_review,
        review_reason=review_reason,
        risk=risk,
        rule_consensus=rules,
        model_prediction=model_prediction,
        explanation=tuple(explanation),
    )
