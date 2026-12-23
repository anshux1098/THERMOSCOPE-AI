"""Probability calibration metrics: multiclass Brier score, ECE, and reliability bins."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def multiclass_brier_score(
    y_true: Sequence[int],
    probs: Sequence[Sequence[float]],
) -> float:
    """Mean squared error between predicted probability vectors and one-hot targets."""
    if not y_true:
        raise ValueError("y_true must not be empty")
    total = 0.0
    for label_idx, p_vec in zip(y_true, probs, strict=True):
        sq = 0.0
        for c_idx, p in enumerate(p_vec):
            target = 1.0 if c_idx == label_idx else 0.0
            diff = float(p) - target
            sq += diff * diff
        total += sq
    return round(total / len(y_true), 6)


def expected_calibration_error(
    y_true: Sequence[int],
    probs: Sequence[Sequence[float]],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Top-label Expected Calibration Error (ECE) + reliability diagram bin table."""
    if not y_true:
        raise ValueError("y_true must not be empty")
    bins: list[dict[str, float]] = [
        {"count": 0.0, "conf_sum": 0.0, "acc_sum": 0.0} for _ in range(n_bins)
    ]

    for label_idx, p_vec in zip(y_true, probs, strict=True):
        best_c = max(range(len(p_vec)), key=lambda i: float(p_vec[i]))
        conf = max(0.0, min(1.0, float(p_vec[best_c])))
        correct = 1.0 if best_c == label_idx else 0.0
        b_idx = min(n_bins - 1, int(conf * n_bins))
        bins[b_idx]["count"] += 1.0
        bins[b_idx]["conf_sum"] += conf
        bins[b_idx]["acc_sum"] += correct

    n = float(len(y_true))
    ece = 0.0
    bin_rows: list[dict[str, Any]] = []
    for i, b in enumerate(bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        cnt = int(b["count"])
        if cnt > 0:
            avg_conf = b["conf_sum"] / cnt
            avg_acc = b["acc_sum"] / cnt
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            bin_rows.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": cnt,
                    "avg_confidence": round(avg_conf, 4),
                    "accuracy": round(avg_acc, 4),
                }
            )
        else:
            bin_rows.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                }
            )

    return {"ece": round(ece, 6), "n_bins": n_bins, "bins": bin_rows}
