"""Command-line interface for the Rao et al. (IEEE Access, 2021) replication pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

from pv_fault.config import DEFAULT_CONFIG_PATH, ensure_dirs, load_config, resolve_path, set_global_seed
from pv_fault.data import build_or_load_dataset, plot_tsne_projection
from pv_fault.experiments import run_pruning_experiments, run_supervised_experiments
from pv_fault.models import train_and_evaluate_autoencoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pv_fault.cli")


def _apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "source", None):
        cfg["data"]["source"] = args.source
    if getattr(args, "samples_per_class", None):
        cfg["data"]["samples_per_class"] = int(args.samples_per_class)
    if getattr(args, "seed", None) is not None:
        cfg["seed"] = int(args.seed)
    return cfg


def cmd_data(cfg: dict[str, Any], base_dir: Path | None, force: bool = False) -> tuple[Any, Any, Any, dict[str, Any]]:
    X, y, df, summary = build_or_load_dataset(cfg, base_dir=base_dir, force_rebuild=force)
    logger.info(
        "Dataset ready: shape=%s, classes=%s, provenance=%s",
        X.shape,
        summary["class_counts"],
        summary["provenance"],
    )
    return X, y, df, summary


def cmd_tsne(cfg: dict[str, Any], base_dir: Path | None, force_data: bool = False) -> Path:
    X, y, _, _ = build_or_load_dataset(cfg, base_dir=base_dir, force_rebuild=force_data)
    out = plot_tsne_projection(X, y, cfg, base_dir=base_dir)
    logger.info("Saved t-SNE figure to %s", out)
    return out


def cmd_autoencoder(cfg: dict[str, Any], base_dir: Path | None, force_data: bool = False) -> dict[str, Any]:
    X, y, _, _ = build_or_load_dataset(cfg, base_dir=base_dir, force_rebuild=force_data)
    metrics = train_and_evaluate_autoencoder(X, y, cfg, base_dir=base_dir)
    logger.info(
        "Autoencoder done: STC MSE=%.4f, Faulty MSE=%.4f, ROC-AUC=%.4f, figure=%s",
        metrics["stc_test_mse_mean"],
        metrics["faulty_mse_mean"],
        metrics["roc_auc"],
        metrics["figure_path"],
    )
    return metrics


def cmd_supervised(cfg: dict[str, Any], base_dir: Path | None, force_data: bool = False) -> dict[str, Any]:
    X, y, _, _ = build_or_load_dataset(cfg, base_dir=base_dir, force_rebuild=force_data)
    res = run_supervised_experiments(X, y, cfg, base_dir=base_dir)
    logger.info("Supervised Table 3 complete (%d MC runs); Fig. 8 saved to %s", res["n_monte_carlo"], res["fig8_path"])
    return res


def cmd_pruning(cfg: dict[str, Any], base_dir: Path | None, force_data: bool = False) -> dict[str, Any]:
    X, y, _, _ = build_or_load_dataset(cfg, base_dir=base_dir, force_rebuild=force_data)
    res = run_pruning_experiments(X, y, cfg, base_dir=base_dir)
    logger.info(
        "Pruning complete; figures saved to %s, %s, %s",
        res["fig9_path"],
        res["fig10_path"],
        res["fig11_path"],
    )
    return res


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pv-fault",
        description="Replicate Rao et al. (IEEE Access, 2021): Dropout & Pruned NNs for PV Fault Classification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("data", "tsne", "autoencoder", "supervised", "pruning", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config.")
        sp.add_argument("--base-dir", type=str, default=None, help="Optional root directory for relative paths.")
        sp.add_argument("--source", choices=["auto", "pvwatts", "synthetic"], default=None)
        sp.add_argument("--samples-per-class", type=int, default=None)
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--force-data", action="store_true", help="Force regeneration of dataset.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _apply_overrides(load_config(args.config), args)
    base_dir = Path(args.base_dir) if args.base_dir else None
    ensure_dirs(cfg, base_dir=base_dir)
    set_global_seed(int(cfg.get("seed", 42)))

    cmd = args.command
    if cmd == "data":
        _, _, _, summary = cmd_data(cfg, base_dir, force=args.force_data)
        print(json.dumps(summary["class_counts"], indent=2))
    elif cmd == "tsne":
        cmd_tsne(cfg, base_dir, force_data=args.force_data)
    elif cmd == "autoencoder":
        cmd_autoencoder(cfg, base_dir, force_data=args.force_data)
    elif cmd == "supervised":
        cmd_supervised(cfg, base_dir, force_data=args.force_data)
    elif cmd == "pruning":
        cmd_pruning(cfg, base_dir, force_data=args.force_data)
    elif cmd == "all":
        cmd_data(cfg, base_dir, force=args.force_data)
        cmd_tsne(cfg, base_dir, force_data=False)
        cmd_autoencoder(cfg, base_dir, force_data=False)
        cmd_supervised(cfg, base_dir, force_data=False)
        cmd_pruning(cfg, base_dir, force_data=False)
        logger.info("Full replication pipeline finished. Outputs under %s", resolve_path("reports", base_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
