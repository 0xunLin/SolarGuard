"""End-to-end fast CLI smoke test verifying full pipeline execution."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from pv_fault.cli import main as cli_main


class TestCLISmoke(unittest.TestCase):
    def test_end_to_end_cli_fast_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = {
                "seed": 42,
                "device": "cpu",
                "paths": {
                    "raw_dir": "data/raw",
                    "processed_dir": "data/processed",
                    "tables_dir": "reports/tables",
                    "figures_dir": "reports/figures",
                },
                "data": {
                    "source": "synthetic",
                    "samples_per_class": 40,
                    "pvwatts": {
                        "endpoint": "https://developer.nrel.gov/api/pvwatts/v8.json",
                        "lat": 33.4255,
                        "lon": -111.94,
                        "system_capacity": 1.0,
                        "azimuth": 180.0,
                        "tilt": 33.0,
                        "array_type": 1,
                        "module_type": 0,
                        "losses": 14.0,
                        "timeframe": "hourly",
                        "timeout_sec": 5,
                        "cache_file": "data/raw/pvwatts_v8_cache.json",
                    },
                    "processed_npz": "data/processed/pv_fault_dataset.npz",
                    "processed_csv": "data/processed/pv_fault_dataset.csv",
                    "summary_json": "reports/tables/dataset_summary.json",
                },
                "tsne": {
                    "perplexity": 10.0,
                    "max_iter": 250,
                    "learning_rate": "auto",
                    "subsample": 100,
                    "output_figure": "reports/figures/fig4_tsne.png",
                },
                "autoencoder": {
                    "hidden_dims": [8, 2, 8],
                    "epochs": 2,
                    "batch_size": 16,
                    "lr": 0.005,
                    "train_fraction": 0.7,
                    "output_figure": "reports/figures/fig6_ae_histogram.png",
                    "output_json": "reports/tables/autoencoder_metrics.json",
                },
                "supervised": {
                    "num_hidden_layers": 3,
                    "hidden_dim": 16,
                    "activation": "tanh",
                    "epochs": 2,
                    "batch_size": 32,
                    "lr": 0.005,
                    "test_size": 0.30,
                    "n_monte_carlo": 1,
                    "n_jobs": 1,
                    "dropout_probs": [0.1, 0.5],
                    "concrete_dropout": {
                        "init_min": 0.03,
                        "init_max": 0.10,
                        "temperature": 0.1,
                        "weight_regularizer": 0.0001,
                        "dropout_regularizer": 0.0001,
                    },
                    "baselines": {
                        "cv_folds": 2,
                        "rfc_grid": {"max_depth": [10], "n_estimators": [5]},
                        "knn_grid": {"n_neighbors": [5], "metric": "euclidean"},
                        "svm_grid": {"C": [1], "kernel": ["linear"]},
                    },
                    "table3_csv": "reports/tables/table3_classifiers.csv",
                    "table3_json": "reports/tables/table3_classifiers.json",
                    "table3_md": "reports/tables/table3_classifiers.md",
                    "baselines_cv_json": "reports/tables/baselines_gridsearch.json",
                    "confusion_figure": "reports/figures/fig8_confusion_matrix.png",
                },
                "pruning": {
                    "widths": [16],
                    "num_hidden_layers": 3,
                    "activation": "relu",
                    "epochs": 2,
                    "batch_size": 32,
                    "lr": 0.05,
                    "momentum": 0.0,
                    "prune_fraction_per_iter": 0.10,
                    "max_iterations": 5,
                    "n_monte_carlo": 1,
                    "test_size": 0.30,
                    "convergence_width": 16,
                    "convergence_prune_iters": [0, 2, 5],
                    "results_csv": "reports/tables/pruning_results.csv",
                    "results_json": "reports/tables/pruning_results.json",
                    "fig9_path": "reports/figures/fig9_pruning_compression.png",
                    "fig10_path": "reports/figures/fig10_pruning_loss_convergence.png",
                    "fig11_path": "reports/figures/fig11_pruning_accuracy_curve.png",
                },
            }
            cfg_path = tmp / "smoke.yaml"
            with cfg_path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh)

            rc = cli_main(["all", "--config", str(cfg_path), "--base-dir", str(tmp), "--force-data"])
            self.assertEqual(rc, 0)

            expected_files = [
                "data/processed/pv_fault_dataset.npz",
                "data/processed/pv_fault_dataset.csv",
                "reports/tables/dataset_summary.json",
                "reports/tables/autoencoder_metrics.json",
                "reports/tables/table3_classifiers.csv",
                "reports/tables/table3_classifiers.json",
                "reports/tables/table3_classifiers.md",
                "reports/tables/baselines_gridsearch.json",
                "reports/tables/pruning_results.csv",
                "reports/tables/pruning_results.json",
                "reports/figures/fig4_tsne.png",
                "reports/figures/fig6_ae_histogram.png",
                "reports/figures/fig8_confusion_matrix.png",
                "reports/figures/fig9_pruning_compression.png",
                "reports/figures/fig10_pruning_loss_convergence.png",
                "reports/figures/fig11_pruning_accuracy_curve.png",
            ]
            for rel in expected_files:
                path = tmp / rel
                self.assertTrue(path.exists(), msg=f"Missing expected output: {rel}")
                self.assertGreater(path.stat().st_size, 0, msg=f"Empty output: {rel}")


if __name__ == "__main__":
    unittest.main()
