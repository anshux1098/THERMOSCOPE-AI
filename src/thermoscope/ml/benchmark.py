"""Reproducible multi-model benchmark suite (LogReg, RF, XGBoost, LightGBM).

Fixes all v1 ML training defects:
- Honest missing-value imputation (``999.0`` for distances, NEVER ``0.0``).
- Exact sample-weight parity between CV folds and final model fit.
- Spatial block CV + temporal forward split instead of leaky random splits.
- Probability calibration audit (Brier score + ECE) and feature ablations.
- JSON experiment manifests with git SHA, class support, and coverage warnings.
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thermoscope.core.logging import get_logger
from thermoscope.features.schema import (
    ABLATION_GROUPS,
    NUMERIC_FEATURES,
    default_impute_value,
)
from thermoscope.intelligence.rules import evaluate_rules
from thermoscope.ml.calibration import expected_calibration_error, multiclass_brier_score
from thermoscope.ml.splits import spatial_block_folds, temporal_forward_split

logger = get_logger(__name__)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def load_feature_rows(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        import pandas as pd

        return pd.read_parquet(p).to_dict(orient="records")
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def attach_labels(
    rows: Sequence[dict[str, Any]],
    *,
    gold_labels_by_id: dict[int, str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Attach gold labels when available, else transparent weak-supervision rule labels."""
    gold = gold_labels_by_id or {}
    if gold:
        kept_rows: list[dict[str, Any]] = []
        labels: list[str] = []
        for r in rows:
            did = r.get("detection_id")
            if did is not None and int(did) in gold:
                kept_rows.append(r)
                labels.append(gold[int(did)])
        if len(kept_rows) >= 20:
            return kept_rows, labels, "gold_analyst"

    labels = [evaluate_rules(dict(r)).label for r in rows]
    return list(rows), labels, "weak_supervision"


def _matrix_and_weights(
    rows: Sequence[dict[str, Any]],
    y_idx: Sequence[int],
    features: Sequence[str],
) -> tuple[Any, Any]:
    import numpy as np

    X = np.empty((len(rows), len(features)), dtype=np.float32)
    for r_i, row in enumerate(rows):
        for c_i, feat in enumerate(features):
            raw = row.get(feat)
            if raw is None or raw == "":
                X[r_i, c_i] = default_impute_value(feat)
            else:
                try:
                    val = float(raw)
                    X[r_i, c_i] = default_impute_value(feat) if np.isnan(val) else val
                except (TypeError, ValueError):
                    X[r_i, c_i] = default_impute_value(feat)

    # Capped inverse-frequency sample weights (cap = 10.0), applied identically in CV & final fit
    counts = Counter(y_idx)
    n = float(len(y_idx))
    raw_w = {c: min(n / cnt, 10.0) for c, cnt in counts.items()}
    w = np.array([raw_w[c] for c in y_idx], dtype=np.float32)
    w /= float(np.mean(w))
    return X, w


def _build_estimator(name: str, n_classes: int, random_state: int = 42) -> Any:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "logreg":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, random_state=random_state),
                ),
            ]
        )
    if name == "rf":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=250,
            num_leaves=31,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"Unknown model key '{name}'. Choose from logreg, rf, xgb, lgbm.")


def _fit_with_weights(estimator: Any, name: str, X: Any, y: Any, weights: Any) -> Any:
    if name in ("logreg", "rf"):
        estimator.fit(X, y, clf__sample_weight=weights)
    else:
        estimator.fit(X, y, sample_weight=weights)
    return estimator


def run_benchmark(
    features_path: Path | str,
    *,
    artifacts_dir: Path | str = "artifacts",
    model_names: Sequence[str] = ("logreg", "rf", "xgb", "lgbm"),
    feature_set: str = "thermal_spatial_persistence",
    n_folds: int = 5,
    block_deg: float = 0.5,
    random_state: int = 42,
    gold_labels_by_id: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Run spatial block CV + temporal split benchmark and save a JSON manifest."""
    import joblib
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import LabelEncoder

    rows = load_feature_rows(features_path)
    rows, labels, label_source = attach_labels(rows, gold_labels_by_id=gold_labels_by_id)
    features = ABLATION_GROUPS.get(feature_set, NUMERIC_FEATURES)

    le = LabelEncoder()
    y = le.fit_transform(labels)
    classes = [str(c) for c in le.classes_]
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError(f"Need >= 2 classes to train; found {classes}")

    X_all, _ = _matrix_and_weights(rows, y.tolist(), features)
    folds = spatial_block_folds(rows, n_folds=n_folds, block_deg=block_deg)
    t_train_idx, t_test_idx, cutoff_date = temporal_forward_split(rows, test_fraction=0.25)

    class_counts = {str(c): int(np.sum(y == i)) for i, c in enumerate(classes)}
    coverage_warnings = [
        f"Class '{c}' has only {n} samples (< 15); treat recall/F1 as high-variance."
        for c, n in class_counts.items()
        if n < 15
    ]

    model_results: dict[str, Any] = {}
    best_model_name: str | None = None
    best_macro_f1 = -1.0

    for name in model_names:
        try:
            _ = _build_estimator(name, n_classes, random_state)
        except ImportError as exc:
            model_results[name] = {"status": "skipped", "reason": str(exc)}
            continue

        fold_accs: list[float] = []
        fold_f1s: list[float] = []
        oof_true: list[int] = []
        oof_probs: list[list[float]] = []

        for train_idx, val_idx in folds:
            y_tr = y[train_idx]
            y_va = y[val_idx]
            if len(set(y_tr.tolist())) < n_classes:
                continue  # skip fold missing a rare class required by multi:softprob
            _, w_tr = _matrix_and_weights([rows[i] for i in train_idx], y_tr.tolist(), features)
            est = _build_estimator(name, n_classes, random_state)
            _fit_with_weights(est, name, X_all[train_idx], y_tr, w_tr)
            probs = est.predict_proba(X_all[val_idx])
            preds = np.argmax(probs, axis=1)
            fold_accs.append(float(accuracy_score(y_va, preds)))
            fold_f1s.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))
            oof_true.extend(y_va.tolist())
            oof_probs.extend(probs.tolist())

        # Temporal forward split evaluation
        temp_metrics: dict[str, Any] = {"status": "skipped"}
        y_t_tr, y_t_te = y[t_train_idx], y[t_test_idx]
        if len(set(y_t_tr.tolist())) == n_classes and len(y_t_te) > 0:
            _, w_t = _matrix_and_weights([rows[i] for i in t_train_idx], y_t_tr.tolist(), features)
            t_est = _build_estimator(name, n_classes, random_state)
            _fit_with_weights(t_est, name, X_all[t_train_idx], y_t_tr, w_t)
            t_probs = t_est.predict_proba(X_all[t_test_idx])
            t_preds = np.argmax(t_probs, axis=1)
            temp_metrics = {
                "status": "ok",
                "cutoff_date": cutoff_date,
                "n_train": int(len(t_train_idx)),
                "n_test": int(len(t_test_idx)),
                "accuracy": round(float(accuracy_score(y_t_te, t_preds)), 4),
                "macro_f1": round(float(f1_score(y_t_te, t_preds, average="macro", zero_division=0)), 4),
            }

        macro_mean = float(np.mean(fold_f1s)) if fold_f1s else 0.0
        result_entry: dict[str, Any] = {
            "status": "ok",
            "spatial_cv_folds_completed": len(fold_f1s),
            "spatial_cv_accuracy_mean": round(float(np.mean(fold_accs)), 4) if fold_accs else None,
            "spatial_cv_macro_f1_mean": round(macro_mean, 4) if fold_f1s else None,
            "spatial_cv_macro_f1_std": round(float(np.std(fold_f1s)), 4) if fold_f1s else None,
            "temporal_split": temp_metrics,
            "brier_score": multiclass_brier_score(oof_true, oof_probs) if oof_true else None,
            "ece": expected_calibration_error(oof_true, oof_probs)["ece"] if oof_true else None,
        }
        model_results[name] = result_entry
        if fold_f1s and macro_mean > best_macro_f1:
            best_macro_f1 = macro_mean
            best_model_name = name

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if best_model_name is not None:
        _, w_full = _matrix_and_weights(rows, y.tolist(), features)
        final_est = _build_estimator(best_model_name, n_classes, random_state)
        _fit_with_weights(final_est, best_model_name, X_all, y, w_full)
        joblib.dump(
            {
                "model_name": best_model_name,
                "estimator": final_est,
                "features": list(features),
                "classes": classes,
                "label_source": label_source,
                "trained_on_gold": label_source == "gold_analyst",
            },
            out_dir / "best_model.joblib",
        )

    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "features_path": str(features_path),
        "feature_set": feature_set,
        "feature_count": len(features),
        "features": list(features),
        "label_source": label_source,
        "n_rows": len(rows),
        "classes": classes,
        "class_counts": class_counts,
        "coverage_warnings": coverage_warnings,
        "split_config": {"spatial_n_folds": n_folds, "spatial_block_deg": block_deg},
        "best_model": best_model_name,
        "models": model_results,
    }
    manifest_path = out_dir / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved benchmark manifest -> %s (best=%s)", manifest_path, best_model_name)
    return manifest
