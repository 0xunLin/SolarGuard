"""Monte Carlo supervised fault classification experiments (Section IV, Section V, Table 3, Fig. 8)."""

from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pv_fault.config import resolve_path, set_global_seed
from pv_fault.metrics.evaluation import export_table3, plot_confusion_matrix_fig8
from pv_fault.metrics.rpn import compute_rwa_from_predictions
from pv_fault.models.baselines import run_baseline_grid_search
from pv_fault.models.concrete_dropout import ConcreteDropoutMLP
from pv_fault.models.mlp_dropout import FaultClassifierMLP


def _train_eval_nn(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    is_concrete: bool = False,
) -> dict[str, Any]:
    """Train a PyTorch classifier with Adam + CrossEntropy using fast tensor batch slicing."""
    torch.manual_seed(seed)
    X_tr = torch.from_numpy(X_train.astype(np.float32))
    y_tr = torch.from_numpy(y_train.astype(np.int64))
    X_te = torch.from_numpy(X_test.astype(np.float32))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n_train = X_tr.shape[0]

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            if is_concrete:
                loss = loss + model.regularization_loss()  # type: ignore[operator]
            loss.backward()
            optimizer.step()
    train_time_s = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        train_preds = torch.argmax(model(X_tr), dim=1).numpy()
        t_inf0 = time.perf_counter()
        test_preds = torch.argmax(model(X_te), dim=1).numpy()
        test_time_ms = (time.perf_counter() - t_inf0) * 1000.0

    train_acc = float(accuracy_score(y_train, train_preds) * 100.0)
    test_acc = float(accuracy_score(y_test, test_preds) * 100.0)
    rwa_pct, per_class = compute_rwa_from_predictions(y_test, test_preds)

    res: dict[str, Any] = {
        "train_acc_pct": train_acc,
        "test_acc_pct": test_acc,
        "rwa_pct": rwa_pct,
        "per_class_acc_pct": per_class,
        "train_time_s": float(train_time_s),
        "test_time_ms": float(test_time_ms),
        "y_pred_test": test_preds,
    }
    if is_concrete:
        res["learned_dropout_probs"] = model.learned_dropout_probs()  # type: ignore[operator]
    return res


def _run_nn_mc_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Run all 7 NN variants for a single Monte Carlo split in a dedicated worker."""
    torch.set_num_threads(int(task.get("torch_threads", 1)))
    run_idx = int(task["run_idx"])
    run_seed = int(task["seed"]) + run_idx
    set_global_seed(run_seed)

    X_tr = task["X_tr"]
    X_te = task["X_te"]
    y_tr = task["y_tr"]
    y_te = task["y_te"]
    input_dim = int(task["input_dim"])
    hidden_dim = int(task["hidden_dim"])
    num_hidden_layers = int(task["num_hidden_layers"])
    activation = str(task["activation"])
    epochs = int(task["epochs"])
    batch_size = int(task["batch_size"])
    lr = float(task["lr"])
    dropout_probs = task["dropout_probs"]
    cd_cfg = task["cd_cfg"]

    out: dict[str, Any] = {"run_idx": run_idx}

    fc_model = FaultClassifierMLP(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=5,
        num_hidden_layers=num_hidden_layers,
        activation=activation,
        dropout_p=0.0,
    )
    out["Fully Connected"] = _train_eval_nn(
        fc_model, X_tr, y_tr, X_te, y_te, epochs, batch_size, lr, run_seed
    )

    cd_model = ConcreteDropoutMLP(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=5,
        num_hidden_layers=num_hidden_layers,
        weight_regularizer=float(cd_cfg["weight_regularizer"]),
        dropout_regularizer=float(cd_cfg["dropout_regularizer"]),
        init_min=float(cd_cfg["init_min"]),
        init_max=float(cd_cfg["init_max"]),
        temperature=float(cd_cfg["temperature"]),
    )
    out["Concrete Dropout"] = _train_eval_nn(
        cd_model, X_tr, y_tr, X_te, y_te, epochs, batch_size, lr, run_seed, is_concrete=True
    )

    for p in dropout_probs:
        key = f"Dropout p={p:g}"
        dp_model = FaultClassifierMLP(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_classes=5,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            dropout_p=p,
        )
        out[key] = _train_eval_nn(
            dp_model, X_tr, y_tr, X_te, y_te, epochs, batch_size, lr, run_seed
        )
    return out


def run_supervised_experiments(
    X: np.ndarray,
    y: np.ndarray,
    cfg: dict[str, Any],
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Monte Carlo 70/30 splits for all 10 classifiers, exporting Table 3 & Fig. 8."""
    sup_cfg = cfg["supervised"]
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    n_mc = int(sup_cfg.get("n_monte_carlo", 10))
    test_size = float(sup_cfg.get("test_size", 0.30))
    epochs = int(sup_cfg.get("epochs", 100))
    batch_size = int(sup_cfg.get("batch_size", 128))
    lr = float(sup_cfg.get("lr", 1e-3))
    hidden_dim = int(sup_cfg.get("hidden_dim", 50))
    num_hidden_layers = int(sup_cfg.get("num_hidden_layers", 3))
    activation = str(sup_cfg.get("activation", "tanh"))
    dropout_probs = [float(p) for p in sup_cfg.get("dropout_probs", [0.1, 0.2, 0.3, 0.4, 0.5])]
    cd_cfg = sup_cfg["concrete_dropout"]

    arch_order = (
        ["Fully Connected", "Concrete Dropout"]
        + [f"Dropout p={p:g}" for p in dropout_probs]
        + ["RFC", "KNN", "SVM"]
    )
    records: dict[str, list[dict[str, Any]]] = {name: [] for name in arch_order}
    baseline_cv_runs: list[dict[str, Any]] = []

    best_cd_run_cm_data: tuple[np.ndarray, np.ndarray] | None = None
    best_cd_acc_diff = float("inf")
    all_cd_y_true: list[np.ndarray] = []
    all_cd_y_pred: list[np.ndarray] = []

    splits: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    nn_tasks: list[dict[str, Any]] = []
    for run_idx in range(n_mc):
        run_seed = seed + run_idx
        X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=run_seed, shuffle=True
        )
        scaler = StandardScaler().fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw)
        X_te = scaler.transform(X_te_raw)
        splits.append((run_idx, X_tr, X_te, y_tr, y_te))
        nn_tasks.append(
            {
                "run_idx": run_idx,
                "seed": seed,
                "torch_threads": 1,
                "X_tr": X_tr,
                "X_te": X_te,
                "y_tr": y_tr,
                "y_te": y_te,
                "input_dim": X.shape[1],
                "hidden_dim": hidden_dim,
                "num_hidden_layers": num_hidden_layers,
                "activation": activation,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "dropout_probs": dropout_probs,
                "cd_cfg": cd_cfg,
            }
        )

    n_jobs_cfg = int(sup_cfg.get("n_jobs", -1))
    nn_workers = min(6 if n_jobs_cfg < 0 else max(1, n_jobs_cfg), len(nn_tasks))
    if nn_workers == 1:
        nn_outputs = [_run_nn_mc_worker(t) for t in nn_tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=nn_workers) as pool:
            nn_outputs = list(pool.map(_run_nn_mc_worker, nn_tasks))

    nn_outputs.sort(key=lambda item: item["run_idx"])
    for run_idx, (_, X_tr, X_te, y_tr, y_te) in enumerate(splits):
        nn_out = nn_outputs[run_idx]
        for key in ["Fully Connected", "Concrete Dropout"] + [f"Dropout p={p:g}" for p in dropout_probs]:
            records[key].append(nn_out[key])
        all_cd_y_true.append(y_te)
        all_cd_y_pred.append(nn_out["Concrete Dropout"]["y_pred_test"])

        # Traditional ML Baselines with 3-fold GridSearchCV
        ml_res = run_baseline_grid_search(X_tr, y_tr, X_te, y_te, cfg, seed=seed + run_idx)
        cv_summary_run: dict[str, Any] = {"run": run_idx}
        for ml_name in ("RFC", "KNN", "SVM"):
            records[ml_name].append(ml_res[ml_name])
            cv_summary_run[ml_name] = {
                "best_params": ml_res[ml_name]["best_params"],
                "best_cv_score_pct": ml_res[ml_name]["best_cv_score_pct"],
            }
        baseline_cv_runs.append(cv_summary_run)

    # Aggregate Table 3 rows
    fc_mean_test = float(np.mean([r["test_acc_pct"] for r in records["Fully Connected"]]))
    table3_rows: list[dict[str, Any]] = []
    for name in arch_order:
        runs = records[name]
        tr_accs = [r["train_acc_pct"] for r in runs]
        te_accs = [r["test_acc_pct"] for r in runs]
        rwas = [r["rwa_pct"] for r in runs]
        tr_times = [r["train_time_s"] for r in runs]
        te_times = [r["test_time_ms"] for r in runs]

        te_mean = float(np.mean(te_accs))
        row: dict[str, Any] = {
            "architecture": name,
            "train_acc_mean_pct": float(np.mean(tr_accs)),
            "train_acc_std_pct": float(np.std(tr_accs)),
            "test_acc_mean_pct": te_mean,
            "test_acc_std_pct": float(np.std(te_accs)),
            "test_acc_change_pct": 0.0 if name == "Fully Connected" else te_mean - fc_mean_test,
            "rwa_mean_pct": float(np.mean(rwas)),
            "rwa_std_pct": float(np.std(rwas)),
            "train_time_s_mean": float(np.mean(tr_times)),
            "test_time_ms_mean": float(np.mean(te_times)),
        }
        if name == "Concrete Dropout":
            learned_ps = np.array([r["learned_dropout_probs"] for r in runs])
            row["mean_learned_dropout_probs"] = [float(v) for v in np.mean(learned_ps, axis=0)]
        table3_rows.append(row)

    # Pick representative single MC run closest to Concrete Dropout mean test accuracy for Fig. 8
    cd_mean_acc = next(r["test_acc_mean_pct"] for r in table3_rows if r["architecture"] == "Concrete Dropout")
    for idx_run, r in enumerate(records["Concrete Dropout"]):
        diff = abs(r["test_acc_pct"] - cd_mean_acc)
        if diff < best_cd_acc_diff:
            best_cd_acc_diff = diff
            best_cd_run_cm_data = (all_cd_y_true[idx_run], all_cd_y_pred[idx_run])

    assert best_cd_run_cm_data is not None
    fig8_path = plot_confusion_matrix_fig8(
        best_cd_run_cm_data[0],
        best_cd_run_cm_data[1],
        resolve_path(sup_cfg["confusion_figure"], base_dir),
    )

    export_table3(
        table3_rows,
        csv_path=resolve_path(sup_cfg["table3_csv"], base_dir),
        json_path=resolve_path(sup_cfg["table3_json"], base_dir),
        md_path=resolve_path(sup_cfg["table3_md"], base_dir),
    )

    cv_out_path = resolve_path(sup_cfg["baselines_cv_json"], base_dir)
    cv_out_path.parent.mkdir(parents=True, exist_ok=True)
    with cv_out_path.open("w", encoding="utf-8") as fh:
        json.dump(baseline_cv_runs, fh, indent=2)

    return {
        "n_monte_carlo": n_mc,
        "table3": table3_rows,
        "baselines_cv": baseline_cv_runs,
        "fig8_path": str(fig8_path),
    }
