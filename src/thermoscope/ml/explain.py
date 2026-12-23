"""Optional SHAP explainability helper for global and per-detection explanations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

try:
    import shap as _shap

    _HAS_SHAP = True
except ImportError:  # pragma: no cover
    _shap = None  # type: ignore[assignment]
    _HAS_SHAP = False


def shap_available() -> bool:
    """Return True iff the optional ``shap`` package is installed."""
    return _HAS_SHAP


def compute_global_shap_importance(
    model: Any,
    X: Any,
    feature_names: Sequence[str],
    *,
    max_samples: int = 500,
) -> dict[str, Any]:
    """Compute mean |SHAP| feature importance across classes (graceful when unavailable)."""
    if not _HAS_SHAP:
        return {
            "status": "unavailable",
            "reason": "Install optional ML extras with `pip install -e \".[ml]\"` to enable SHAP.",
            "importances": {},
        }

    import numpy as np

    sample = X[:max_samples] if len(X) > max_samples else X
    explainer = _shap.TreeExplainer(model)
    values = explainer.shap_values(sample)

    if isinstance(values, list):
        arr = np.mean([np.abs(v) for v in values], axis=0)
    else:
        arr = np.abs(values)
        if arr.ndim == 3:
            arr = np.mean(arr, axis=2)

    mean_abs = np.mean(arr, axis=0)
    ranked = sorted(
        zip(feature_names, (float(v) for v in mean_abs), strict=True),
        key=lambda item: -item[1],
    )
    return {
        "status": "ok",
        "n_samples": int(len(sample)),
        "importances": {k: round(v, 6) for k, v in ranked},
    }
