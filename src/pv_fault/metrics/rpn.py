"""Safety categories (Table 1), Risk Priority Numbers (Table 2), and RWA (Section V)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

# Canonical label order matching Section II-A2 (0..4)
CLASS_NAMES: tuple[str, ...] = (
    "STC",
    "Shaded",
    "Soiled",
    "Short Circuit",
    "Degraded",
)
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Alphabetical order used in Figure 8 of the paper
FIG8_CLASS_ORDER: tuple[str, ...] = (
    "Degraded",
    "Shaded",
    "Soiled",
    "Short Circuit",
    "STC",
)


@dataclass(frozen=True)
class SafetyCategory:
    """Broad safety category definition from Table 1."""

    code: str
    description: str


@dataclass(frozen=True)
class RPNEntry:
    """Failure Mode Effects & Criticality entry from Table 2."""

    fault_type: str
    severity: int
    occurrence: int
    detection: int
    rpn: int
    safety_category: str


SAFETY_CATEGORIES: dict[str, SafetyCategory] = {
    "A": SafetyCategory("A", "Failure has no effect on safety."),
    "B (f,e,m)": SafetyCategory(
        "B (f,e,m)",
        "Failure may cause fire (f), electrical shock (e) or physical danger (m) "
        "if failure repeats and/or second failure occurs.",
    ),
    "C (f,e,m)": SafetyCategory("C (f,e,m)", "Failure causes direct safety problem."),
}

# Table 2 values verbatim (note paper text classifies STC/Shading/Degraded/Soiling as Type A,
# and Short Circuit as Type C (f,e,m)).
RPN_TABLE: dict[str, RPNEntry] = {
    "STC": RPNEntry("STC", severity=1, occurrence=1, detection=1, rpn=1, safety_category="A"),
    "Soiled": RPNEntry("Soiled", severity=8, occurrence=3, detection=6, rpn=144, safety_category="A"),
    "Shaded": RPNEntry("Shaded", severity=1, occurrence=6, detection=5, rpn=30, safety_category="A"),
    "Degraded": RPNEntry("Degraded", severity=2, occurrence=10, detection=8, rpn=160, safety_category="A"),
    "Short Circuit": RPNEntry(
        "Short Circuit", severity=8, occurrence=5, detection=6, rpn=240, safety_category="C (f,e,m)"
    ),
}

# Verify S * O * D = RPN invariant at import time
for _entry in RPN_TABLE.values():
    assert _entry.severity * _entry.occurrence * _entry.detection == _entry.rpn

RWA_WEIGHTS: dict[str, int] = {name: entry.rpn for name, entry in RPN_TABLE.items()}
RWA_DENOMINATOR: int = sum(RWA_WEIGHTS.values())  # 1 + 144 + 30 + 160 + 240 = 575
assert RWA_DENOMINATOR == 575


def compute_class_accuracies(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, float]:
    """Compute per-class recall / accuracy (%) for each canonical fault class."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true_arr.shape}, y_pred={y_pred_arr.shape}")

    accuracies: dict[str, float] = {}
    for name in class_names:
        idx = CLASS_TO_IDX[name]
        mask = y_true_arr == idx
        total = int(np.sum(mask))
        if total == 0:
            accuracies[name] = 0.0
        else:
            accuracies[name] = float(np.mean(y_pred_arr[mask] == idx) * 100.0)
    return accuracies


def compute_rwa(class_accuracies: Mapping[str, float]) -> float:
    """Compute RPN Weighted Accuracy (RWA %) from per-class accuracies (0-100 scale).

    Paper formula (Section V, p. 120040):
        RWA = (1/575) * (A1 + 144*A2 + 30*A3 + 160*A4 + 240*A5)
    where A1..A5 are class-wise accuracies for STC, Soiled, Shaded, Degraded, Short Circuit.
    """
    weighted_sum = sum(float(RWA_WEIGHTS[name]) * float(class_accuracies[name]) for name in RWA_WEIGHTS)
    return float(weighted_sum / RWA_DENOMINATOR)


def compute_rwa_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[float, dict[str, float]]:
    """Return (rwa_pct, per_class_accuracy_dict) from ground-truth and predicted indices."""
    per_class = compute_class_accuracies(y_true, y_pred, class_names=class_names)
    return compute_rwa(per_class), per_class
