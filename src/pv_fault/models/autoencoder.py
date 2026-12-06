"""Unsupervised autoencoder for PV fault detection (Section III & Figure 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from pv_fault.config import resolve_path, set_global_seed
from pv_fault.metrics.rpn import CLASS_TO_IDX


class PVAutoencoder(nn.Module):
    """3-hidden-layer autoencoder (9 -> 8 -> 2 -> 8 -> 9) with sigmoid hidden activations."""

    def __init__(self, input_dim: int = 9, hidden_dims: tuple[int, int, int] = (8, 2, 8)) -> None:
        super().__init__()
        h1, latent, h3 = hidden_dims
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.Sigmoid(),
            nn.Linear(h1, latent),
            nn.Sigmoid(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, h3),
            nn.Sigmoid(),
            nn.Linear(h3, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_and_evaluate_autoencoder(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train 9->8->2->8->9 AE on STC samples for 50 epochs and score STC vs. faulty data."""
    ae_cfg = cfg["autoencoder"]
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed, torch_num_threads=2)

    stc_idx = CLASS_TO_IDX["STC"]
    stc_mask = y == stc_idx
    X_stc = X[stc_mask]
    X_fault = X[~stc_mask]

    rng = np.random.default_rng(seed)
    perm_stc = rng.permutation(len(X_stc))
    n_train = int(float(ae_cfg.get("train_fraction", 0.7)) * len(X_stc))
    X_stc_train_raw = X_stc[perm_stc[:n_train]]
    X_stc_test_raw = X_stc[perm_stc[n_train:]]

    # Fit scaler strictly on STC training partition to avoid leakage
    scaler = StandardScaler().fit(X_stc_train_raw)
    X_stc_train = scaler.transform(X_stc_train_raw).astype(np.float32)
    X_stc_test = scaler.transform(X_stc_test_raw).astype(np.float32)
    X_fault_scaled = scaler.transform(X_fault).astype(np.float32)

    hidden_dims = tuple(int(v) for v in ae_cfg.get("hidden_dims", [8, 2, 8]))
    model = PVAutoencoder(input_dim=X.shape[1], hidden_dims=(hidden_dims[0], hidden_dims[1], hidden_dims[2]))

    epochs = int(ae_cfg.get("epochs", 50))
    batch_size = int(ae_cfg.get("batch_size", 64))
    lr = float(ae_cfg.get("lr", 1e-3))

    loader = DataLoader(TensorDataset(torch.from_numpy(X_stc_train)), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    loss_history: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for (xb,) in loader:
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * xb.size(0)
        loss_history.append(epoch_loss / len(X_stc_train))

    model.eval()
    with torch.no_grad():
        err_stc_train = torch.mean((model(torch.from_numpy(X_stc_train)) - torch.from_numpy(X_stc_train)) ** 2, dim=1).numpy()
        err_stc_test = torch.mean((model(torch.from_numpy(X_stc_test)) - torch.from_numpy(X_stc_test)) ** 2, dim=1).numpy()
        err_fault = torch.mean((model(torch.from_numpy(X_fault_scaled)) - torch.from_numpy(X_fault_scaled)) ** 2, dim=1).numpy()

    # Subsample faulty test set proportionally for balanced threshold metrics, while plotting full distribution
    y_true = np.concatenate([np.zeros(len(err_stc_test)), np.ones(len(err_fault))])
    y_scores = np.concatenate([err_stc_test, err_fault])
    roc_auc = float(roc_auc_score(y_true, y_scores))
    pr_auc = float(average_precision_score(y_true, y_scores))

    # 95th percentile of STC training MSE as anomaly threshold
    threshold = float(np.percentile(err_stc_train, 95.0))
    y_pred = (y_scores > threshold).astype(int)
    f1 = float(f1_score(y_true, y_pred))

    fig_path = resolve_path(ae_cfg["output_figure"], base_dir)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    _plot_reconstruction_histogram(err_stc_test, err_fault, threshold, fig_path)

    metrics = {
        "epochs": epochs,
        "final_train_mse": float(loss_history[-1]),
        "stc_train_mse_mean": float(np.mean(err_stc_train)),
        "stc_test_mse_mean": float(np.mean(err_stc_test)),
        "stc_test_mse_std": float(np.std(err_stc_test)),
        "faulty_mse_mean": float(np.mean(err_fault)),
        "faulty_mse_std": float(np.std(err_fault)),
        "threshold_95pct_stc_train": threshold,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_at_95pct_threshold": f1,
        "loss_history": loss_history,
        "figure_path": str(fig_path),
    }

    out_json = resolve_path(ae_cfg["output_json"], base_dir)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    import json
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def _plot_reconstruction_histogram(
    err_stc: np.ndarray,
    err_fault: np.ndarray,
    threshold: float,
    out_path: Path,
) -> None:
    """Plot Fig. 6 style anomaly reconstruction error histogram (zoomed + log-scale full view)."""
    zoom_max = max(float(np.percentile(err_stc, 99.5)) * 2.0, threshold * 2.5, 1.1)
    bins_zoom = np.linspace(0.0, zoom_max, 42)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    # Left panel: Fig. 6 scale showing STC bell curve & low-error overlap region
    ax1.hist(
        err_stc[err_stc <= zoom_max],
        bins=bins_zoom,
        color="#2ca02c",
        alpha=0.70,
        label=f"STC (held-out, n={len(err_stc):,})",
    )
    ax1.hist(
        err_fault[err_fault <= zoom_max],
        bins=bins_zoom,
        color="#d62728",
        alpha=0.55,
        label=f"Faulty <= {zoom_max:.2f} (overlap tail)",
    )
    ax1.axvline(
        threshold,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.6,
        label=f"95% STC threshold ({threshold:.3f})",
    )
    ax1.set_title("Anomaly Scores (Zoomed STC Region)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Reconstruction Error (MSE)", fontsize=10.5)
    ax1.set_ylabel("Number of Samples", fontsize=10.5)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Right panel: full separation on log10(MSE) across all 17,600 faulty samples
    log_stc = np.log10(np.maximum(err_stc, 1e-6))
    log_fault = np.log10(np.maximum(err_fault, 1e-6))
    lo = min(float(np.min(log_stc)), float(np.min(log_fault)))
    hi = max(float(np.max(log_stc)), float(np.max(log_fault)))
    bins_log = np.linspace(lo, hi, 48)

    ax2.hist(
        log_stc,
        bins=bins_log,
        color="#2ca02c",
        alpha=0.70,
        density=True,
        label="STC (held-out)",
    )
    ax2.hist(
        log_fault,
        bins=bins_log,
        color="#d62728",
        alpha=0.55,
        density=True,
        label=f"Faulty Measurements (n={len(err_fault):,})",
    )
    ax2.axvline(
        np.log10(max(threshold, 1e-6)),
        color="#1f77b4",
        linestyle="--",
        linewidth=1.6,
        label=f"Threshold (log10={np.log10(max(threshold, 1e-6)):.2f})",
    )
    ax2.set_title("Full Distribution: log10(MSE) Separation", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("log10(Reconstruction Error MSE)", fontsize=10.5)
    ax2.set_ylabel("Density", fontsize=10.5)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle("Histogram for PV as Anomaly Scores (Autoencoder 9->8->2->8->9)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
