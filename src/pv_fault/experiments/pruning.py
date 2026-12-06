"""Iterative magnitude pruning / Lottery Ticket Hypothesis experiments (Section IV-C, V, Figs. 9-11)."""

from __future__ import annotations

import concurrent.futures
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pv_fault.config import resolve_path, set_global_seed


class MaskedLinear(nn.Module):
    """Linear layer supporting persistent binary pruning masks with zero forward-overhead."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer("mask", torch.ones_like(self.linear.weight))
        self.register_buffer("init_weight", self.linear.weight.detach().clone())
        self.register_buffer("init_bias", self.linear.bias.detach().clone())
        self._hook_handle: Any = None

    def register_grad_mask_hook(self) -> None:
        """Zero gradients on masked weights (needed when optimizer uses momentum)."""
        if self._hook_handle is None:
            self._hook_handle = self.linear.weight.register_hook(lambda grad: grad * self.mask)

    def apply_mask(self) -> None:
        """Enforce mask M on weights in-place after optimizer updates."""
        with torch.no_grad():
            self.linear.weight.mul_(self.mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def rewind_to_init(self) -> None:
        """Reinitialize weights to W0 masked by M (Frankle & Carbin 2019)."""
        with torch.no_grad():
            self.linear.weight.copy_(self.init_weight * self.mask)
            self.linear.bias.copy_(self.init_bias)

    @property
    def total_weights(self) -> int:
        return int(self.mask.numel())

    @property
    def active_weights(self) -> int:
        return int(torch.sum(self.mask).item())


class PrunableReLUMLP(nn.Module):
    """3-hidden-layer ReLU MLP for Lottery Ticket Hypothesis iterative magnitude pruning."""

    def __init__(
        self,
        input_dim: int = 9,
        hidden_dim: int = 100,
        num_classes: int = 5,
        num_hidden_layers: int = 3,
    ) -> None:
        super().__init__()
        layers: list[MaskedLinear] = []
        in_f = input_dim
        for _ in range(num_hidden_layers):
            layers.append(MaskedLinear(in_f, hidden_dim))
            in_f = hidden_dim
        layers.append(MaskedLinear(in_f, num_classes))
        self.masked_layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.masked_layers[:-1]:
            h = F.relu(layer(h))
        return self.masked_layers[-1](h)

    def apply_masks(self) -> None:
        for layer in self.masked_layers:
            layer.apply_mask()

    def register_grad_mask_hooks(self) -> None:
        for layer in self.masked_layers:
            layer.register_grad_mask_hook()

    def rewind_to_init(self) -> None:
        for layer in self.masked_layers:
            layer.rewind_to_init()

    def pruning_stats(self) -> tuple[int, int, float]:
        """Return (active_weights, total_weights, compression_pct)."""
        active = sum(layer.active_weights for layer in self.masked_layers)
        total = sum(layer.total_weights for layer in self.masked_layers)
        compression_pct = (1.0 - active / total) * 100.0 if total > 0 else 0.0
        return active, total, float(compression_pct)

    def prune_remaining_by_fraction(self, fraction: float) -> float:
        """Prune the lowest-magnitude `fraction` of currently unmasked weights globally."""
        if not 0.0 <= fraction < 1.0:
            raise ValueError(f"prune fraction must be in [0, 1), got {fraction}")
        if fraction == 0.0:
            return self.pruning_stats()[2]

        with torch.no_grad():
            active_mags = torch.cat(
                [
                    layer.linear.weight.detach().abs()[layer.mask > 0.5]
                    for layer in self.masked_layers
                ]
            )
            n_active = active_mags.numel()
            n_to_prune = int(round(fraction * n_active))
            if n_to_prune <= 0 or n_to_prune >= n_active:
                return self.pruning_stats()[2]

            threshold = torch.kthvalue(active_mags, n_to_prune).values
            for layer in self.masked_layers:
                keep = (layer.linear.weight.detach().abs() > threshold) & (layer.mask > 0.5)
                layer.mask.copy_(keep.to(layer.mask.dtype))
                layer.apply_mask()

        return self.pruning_stats()[2]


def _train_lth_stage(
    model: PrunableReLUMLP,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te_np: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    record_curves: bool = False,
) -> tuple[float, list[float], list[float]]:
    """Train one pruning iteration for `epochs` using mini-batch SGD."""
    if momentum != 0.0:
        model.register_grad_mask_hooks()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    criterion = nn.CrossEntropyLoss()
    n_train = X_tr.shape[0]

    loss_curve: list[float] = []
    acc_curve: list[float] = []

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            model.apply_masks()
            epoch_loss += float(loss.item()) * xb.size(0)

        if record_curves:
            loss_curve.append(epoch_loss / n_train)
            model.eval()
            with torch.no_grad():
                preds = torch.argmax(model(X_te), dim=1).numpy()
            acc_curve.append(float(accuracy_score(y_te_np, preds) * 100.0))

    model.eval()
    with torch.no_grad():
        final_preds = torch.argmax(model(X_te), dim=1).numpy()
    final_acc = float(accuracy_score(y_te_np, final_preds) * 100.0)
    return final_acc, loss_curve, acc_curve


def _run_single_width_mc_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one full iterative pruning trajectory for a (width, run_idx) pair."""
    width = int(task["width"])
    run_idx = int(task["run_idx"])
    run_seed = int(task["seed"]) + run_idx
    torch.set_num_threads(int(task["torch_threads"]))
    set_global_seed(run_seed)

    X_tr_raw, X_te_raw, y_tr_np, y_te_np = train_test_split(
        task["X"],
        task["y"],
        test_size=float(task["test_size"]),
        random_state=run_seed,
        shuffle=True,
    )
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = torch.from_numpy(scaler.transform(X_tr_raw).astype(np.float32))
    X_te = torch.from_numpy(scaler.transform(X_te_raw).astype(np.float32))
    y_tr = torch.from_numpy(y_tr_np.astype(np.int64))

    torch.manual_seed(run_seed)
    model = PrunableReLUMLP(
        input_dim=int(task["input_dim"]),
        hidden_dim=width,
        num_classes=5,
        num_hidden_layers=int(task["num_hidden_layers"]),
    )

    max_iters = int(task["max_iters"])
    conv_width = int(task["conv_width"])
    conv_iters = set(task["conv_iters"])
    prune_frac = float(task["prune_frac"])

    accs: list[float] = []
    comps: list[float] = []
    curves: dict[int, dict[str, Any]] = {}

    for it in range(max_iters + 1):
        _, _, comp_pct = model.pruning_stats()
        record = (width == conv_width) and (it in conv_iters)
        test_acc, loss_curve, acc_curve = _train_lth_stage(
            model=model,
            X_tr=X_tr,
            y_tr=y_tr,
            X_te=X_te,
            y_te_np=y_te_np,
            epochs=int(task["epochs"]),
            batch_size=int(task["batch_size"]),
            lr=float(task["lr"]),
            momentum=float(task["momentum"]),
            record_curves=record,
        )
        accs.append(test_acc)
        comps.append(comp_pct)
        if record:
            curves[it] = {
                "loss": loss_curve,
                "acc": acc_curve,
                "compression_pct": comp_pct,
            }
        if it < max_iters:
            model.prune_remaining_by_fraction(prune_frac)
            model.rewind_to_init()

    return {
        "width": width,
        "run_idx": run_idx,
        "accs": accs,
        "comps": comps,
        "curves": curves,
    }


def run_pruning_experiments(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run LTH iterative pruning across widths N={50,100,200,500,1000} and generate Figs 9-11."""
    pr_cfg = cfg["pruning"]
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    widths = [int(w) for w in pr_cfg.get("widths", [50, 100, 200, 500, 1000])]
    num_hidden_layers = int(pr_cfg.get("num_hidden_layers", 3))
    epochs = int(pr_cfg.get("epochs", 150))
    batch_size = int(pr_cfg.get("batch_size", 256))
    lr = float(pr_cfg.get("lr", 0.05))
    momentum = float(pr_cfg.get("momentum", 0.0))
    prune_frac = float(pr_cfg.get("prune_fraction_per_iter", 0.10))
    max_iters = int(pr_cfg.get("max_iterations", 16))
    n_mc = int(pr_cfg.get("n_monte_carlo", 3))
    test_size = float(pr_cfg.get("test_size", 0.30))
    n_jobs = int(pr_cfg.get("n_jobs", 4))
    conv_width = int(pr_cfg.get("convergence_width", 100))
    conv_iters = sorted(int(i) for i in pr_cfg.get("convergence_prune_iters", [0, 2, 5]))

    summary_rows: list[dict[str, Any]] = []
    conv_curves: dict[int, dict[str, list[Any]]] = {
        it: {"loss": [], "acc": [], "compression_pct": []} for it in conv_iters
    }

    small_widths = [w for w in widths if w <= 200]
    large_widths = [w for w in widths if w > 200]

    results_by_width: dict[int, list[dict[str, Any]]] = {w: [] for w in widths}

    def _make_task(width: int, run_idx: int, torch_threads: int) -> dict[str, Any]:
        return {
            "width": width,
            "run_idx": run_idx,
            "seed": seed,
            "torch_threads": torch_threads,
            "X": X,
            "y": y,
            "input_dim": X.shape[1],
            "num_hidden_layers": num_hidden_layers,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "momentum": momentum,
            "prune_frac": prune_frac,
            "max_iters": max_iters,
            "test_size": test_size,
            "conv_width": conv_width,
            "conv_iters": conv_iters,
        }

    # Run smaller widths across parallel single-thread workers
    small_tasks = [_make_task(w, r, 1) for w in small_widths for r in range(n_mc)]
    if small_tasks:
        workers = min(max(1, n_jobs), len(small_tasks))
        if workers == 1:
            for t in small_tasks:
                res = _run_single_width_mc_worker(t)
                results_by_width[res["width"]].append(res)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for res in pool.map(_run_single_width_mc_worker, small_tasks):
                    results_by_width[res["width"]].append(res)

    # Run wide networks with optimal multi-thread BLAS (avoids P/E-core thrashing)
    for w in large_widths:
        if w <= 500 and n_jobs >= 2:
            large_tasks = [_make_task(w, r, 3) for r in range(n_mc)]
            workers = min(2, len(large_tasks))
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for res in pool.map(_run_single_width_mc_worker, large_tasks):
                    results_by_width[res["width"]].append(res)
        else:
            for r in range(n_mc):
                res = _run_single_width_mc_worker(_make_task(w, r, 6))
                results_by_width[res["width"]].append(res)

    for width in widths:
        runs = sorted(results_by_width[width], key=lambda item: item["run_idx"])
        for it in range(max_iters + 1):
            accs_it = [r["accs"][it] for r in runs]
            comps_it = [r["comps"][it] for r in runs]
            summary_rows.append(
                {
                    "width": width,
                    "iteration": it,
                    "compression_pct": float(np.mean(comps_it)),
                    "test_acc_mean_pct": float(np.mean(accs_it)),
                    "test_acc_std_pct": float(np.std(accs_it)),
                }
            )
            if width == conv_width and it in conv_curves:
                for r in runs:
                    conv_curves[it]["loss"].append(r["curves"][it]["loss"])
                    conv_curves[it]["acc"].append(r["curves"][it]["acc"])
                    conv_curves[it]["compression_pct"].append(r["curves"][it]["compression_pct"])

    # Save CSV and JSON
    csv_path = resolve_path(pr_cfg["results_csv"], base_dir)
    json_path = resolve_path(pr_cfg["results_json"], base_dir)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["width", "iteration", "compression_pct", "test_acc_mean_pct", "test_acc_std_pct"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    conv_summary: dict[str, Any] = {}
    for it in conv_iters:
        if not conv_curves[it]["loss"]:
            continue
        mean_comp = float(np.mean(conv_curves[it]["compression_pct"]))
        mean_loss = np.mean(np.array(conv_curves[it]["loss"]), axis=0).tolist()
        mean_acc = np.mean(np.array(conv_curves[it]["acc"]), axis=0).tolist()
        conv_summary[str(it)] = {
            "iteration": it,
            "compression_pct": mean_comp,
            "loss_curve": mean_loss,
            "acc_curve": mean_acc,
        }

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "summary_rows": summary_rows,
                "convergence_width": conv_width,
                "convergence_curves": conv_summary,
            },
            fh,
            indent=2,
        )

    fig9_path = _plot_fig9_compression(
        summary_rows, widths, resolve_path(pr_cfg["fig9_path"], base_dir)
    )
    fig10_path, fig11_path = _plot_figs10_11_convergence(
        conv_summary,
        conv_width,
        resolve_path(pr_cfg["fig10_path"], base_dir),
        resolve_path(pr_cfg["fig11_path"], base_dir),
    )

    return {
        "summary_rows": summary_rows,
        "convergence_curves": conv_summary,
        "fig9_path": str(fig9_path),
        "fig10_path": str(fig10_path),
        "fig11_path": str(fig11_path),
    }


def _plot_fig9_compression(
    summary_rows: list[dict[str, Any]],
    widths: list[int],
    out_path: Path,
) -> Path:
    """Plot Fig. 9: Test accuracy (mean ± std) vs. Compression % across widths N."""
    styles = {
        50: {"color": "#1f77b4", "marker": "o"},
        100: {"color": "#ff7f0e", "marker": "s"},
        200: {"color": "#2ca02c", "marker": "D"},
        500: {"color": "#9467bd", "marker": "p"},
        1000: {"color": "#d62728", "marker": "d"},
    }
    alt_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]

    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=200)
    for idx, w in enumerate(widths):
        rows_w = [r for r in summary_rows if r["width"] == w]
        comp = np.array([r["compression_pct"] for r in rows_w])
        mean_acc = np.array([r["test_acc_mean_pct"] for r in rows_w])
        std_acc = np.array([r["test_acc_std_pct"] for r in rows_w])

        st = styles.get(w, {"color": alt_colors[idx % len(alt_colors)], "marker": "o"})
        color = st["color"]
        ax.plot(
            comp,
            mean_acc,
            color=color,
            marker=st["marker"],
            markersize=4.5,
            linewidth=1.5,
            label=f"N = {w}",
        )
        ax.fill_between(comp, mean_acc - std_acc, mean_acc + std_acc, color=color, alpha=0.18)

    ax.set_title("Test Accuracy vs. Pruning Compression (3 Hidden Layers, ReLU)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Compression %", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_ylim(0, 100)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _plot_figs10_11_convergence(
    conv_summary: dict[str, Any],
    width: int,
    fig10_path: Path,
    fig11_path: Path,
) -> tuple[Path, Path]:
    """Plot Fig. 10 (Loss Convergence) and Fig. 11 (Accuracy Curve) across pruning levels."""
    palette = ["#2ca02c", "#d62728", "#222222"]

    fig_loss, ax_loss = plt.subplots(figsize=(6.8, 4.8), dpi=200)
    fig_acc, ax_acc = plt.subplots(figsize=(6.8, 4.8), dpi=200)

    for idx, key in enumerate(sorted(conv_summary.keys(), key=int)):
        entry = conv_summary[key]
        comp = entry["compression_pct"]
        label = "No Pruning (0%)" if comp < 1e-6 else f"~{round(comp):.0f}% Pruning ({comp:.1f}%)"
        color = palette[idx % len(palette)]
        epochs_x = np.arange(1, len(entry["loss_curve"]) + 1)

        ax_loss.plot(epochs_x, entry["loss_curve"], color=color, linewidth=1.6, label=label)
        ax_acc.plot(epochs_x, entry["acc_curve"], color=color, linewidth=1.6, label=label)

    ax_loss.set_title(f"Convergence Curve (N = {width})", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epochs / Iterations", fontsize=11)
    ax_loss.set_ylabel("Training Cross-Entropy Loss", fontsize=11)
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend(loc="upper right", fontsize=9.5)

    fig10_path.parent.mkdir(parents=True, exist_ok=True)
    fig_loss.tight_layout()
    fig_loss.savefig(fig10_path, dpi=200)
    plt.close(fig_loss)

    ax_acc.set_title(f"Accuracy Curve (N = {width})", fontsize=12, fontweight="bold")
    ax_acc.set_xlabel("Epochs / Iterations", fontsize=11)
    ax_acc.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend(loc="lower right", fontsize=9.5)

    fig11_path.parent.mkdir(parents=True, exist_ok=True)
    fig_acc.tight_layout()
    fig_acc.savefig(fig11_path, dpi=200)
    plt.close(fig_acc)

    return fig10_path, fig11_path
