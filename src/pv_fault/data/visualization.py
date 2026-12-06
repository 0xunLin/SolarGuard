"""Visualization for Dataset & 2D t-SNE projection (reproducing Figure 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from pv_fault.config import resolve_path
from pv_fault.metrics.rpn import CLASS_TO_IDX

# Markers and colors matched closely to Figure 4 of Rao et al. (2021)
_FIG4_STYLE: dict[str, dict[str, Any]] = {
    "Degraded": {"color": "#0000CC", "marker": "v", "size": 14, "alpha": 0.70, "zorder": 3},
    "Shaded": {"color": "#CC0000", "marker": "*", "size": 16, "alpha": 0.55, "zorder": 2},
    "Soiled": {"color": "#008000", "marker": "x", "size": 14, "alpha": 0.65, "zorder": 3},
    "Short Circuit": {"color": "#D4C800", "marker": "s", "size": 12, "alpha": 0.60, "zorder": 2},
    "STC": {"color": "#111111", "marker": ".", "size": 14, "alpha": 0.50, "zorder": 1},
}


def compute_tsne_embedding(
    X: np.ndarray,
    y: np.ndarray,
    perplexity: float = 30.0,
    max_iter: int = 1000,
    learning_rate: str | float = "auto",
    subsample: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize the 9D feature matrix with StandardScaler and compute 2D t-SNE."""
    rng = np.random.default_rng(seed)
    X_in = np.asarray(X, dtype=np.float64)
    y_in = np.asarray(y, dtype=np.int64)

    if subsample is not None and subsample < len(X_in):
        idx = rng.choice(len(X_in), size=int(subsample), replace=False)
        X_in = X_in[idx]
        y_in = y_in[idx]

    X_scaled = StandardScaler().fit_transform(X_in)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=max_iter,
        learning_rate=learning_rate,
        init="pca",
        random_state=seed,
    )
    emb = tsne.fit_transform(X_scaled)
    return emb, y_in


def plot_tsne_projection(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
    base_dir: str | Path | None = None,
) -> Path:
    """Generate and save Fig. 4: 2D t-SNE of the 5 PV fault classes (Std Scaled)."""
    tsne_cfg = cfg["tsne"]
    out_path = resolve_path(tsne_cfg["output_figure"], base_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    emb, y_emb = compute_tsne_embedding(
        X=X,
        y=y,
        perplexity=float(tsne_cfg.get("perplexity", 30.0)),
        max_iter=int(tsne_cfg.get("max_iter", 1000)),
        learning_rate=tsne_cfg.get("learning_rate", "auto"),
        subsample=tsne_cfg.get("subsample"),
        seed=int(cfg.get("seed", 42)),
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=200)
    for name, style in _FIG4_STYLE.items():
        idx = CLASS_TO_IDX[name]
        mask = y_emb == idx
        ax.scatter(
            emb[mask, 0],
            emb[mask, 1],
            c=style["color"],
            marker=style["marker"],
            s=style["size"],
            alpha=style["alpha"],
            label=name,
            zorder=style["zorder"],
            linewidths=0.7 if style["marker"] == "x" else 0.0,
        )

    ax.set_title("t-SNE of 5 classes (Std Scaled)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Embedded space X dimension", fontsize=11)
    ax.set_ylabel("Embedded space Y dimension", fontsize=11)
    ax.legend(loc="best", frameon=True, markerscale=1.4, fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
