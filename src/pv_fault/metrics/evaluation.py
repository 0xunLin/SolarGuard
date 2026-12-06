"""Evaluation tables and visualization utilities (Table 3 & Figure 8)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from pv_fault.metrics.rpn import CLASS_TO_IDX, FIG8_CLASS_ORDER


def plot_confusion_matrix_fig8(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: str | Path,
    class_order: Sequence[str] = FIG8_CLASS_ORDER,
    title: str = "Confusion Matrix (Concrete Dropout)",
) -> Path:
    """Plot 5x5 confusion matrix in Figure 8 alphabetical class order."""
    label_indices = [CLASS_TO_IDX[name] for name in class_order]
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=200)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_order))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_order, rotation=40, ha="right", fontsize=10)
    ax.set_yticklabels(class_order, fontsize=10)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                f"{val:,}",
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_ylabel("True label", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def export_table3(
    rows: list[dict[str, Any]],
    csv_path: str | Path,
    json_path: str | Path,
    md_path: str | Path,
) -> None:
    """Export Table 3 comparison metrics to CSV, JSON, and Markdown."""
    csv_p = Path(csv_path)
    json_p = Path(json_path)
    md_p = Path(md_path)
    for p in (csv_p, json_p, md_p):
        p.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "architecture",
        "train_acc_mean_pct",
        "train_acc_std_pct",
        "test_acc_mean_pct",
        "test_acc_std_pct",
        "test_acc_change_pct",
        "rwa_mean_pct",
        "rwa_std_pct",
        "train_time_s_mean",
        "test_time_ms_mean",
    ]
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    with json_p.open("w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)

    lines = [
        "| Architecture | Train Acc (%) | Test Acc (%) | Test Acc Change | RWA (%) | Train Time (s) | Test Time (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        change = (
            "Baseline"
            if r["architecture"] == "Fully Connected"
            else f"{r['test_acc_change_pct']:+.2f}%"
        )
        lines.append(
            f"| {r['architecture']} "
            f"| {r['train_acc_mean_pct']:.2f} ± {r['train_acc_std_pct']:.2f} "
            f"| {r['test_acc_mean_pct']:.2f} ± {r['test_acc_std_pct']:.2f} "
            f"| {change} "
            f"| {r['rwa_mean_pct']:.2f} ± {r['rwa_std_pct']:.2f} "
            f"| {r['train_time_s_mean']:.2f} "
            f"| {r['test_time_ms_mean']:.3f} |"
        )
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
