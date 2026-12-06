"""Traditional ML baselines (RFC, KNN, SVM) with 3-fold GridSearchCV (Section V)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from pv_fault.metrics.rpn import compute_rwa_from_predictions


def run_baseline_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run 3-fold CV grid search for RFC, KNN, and SVM on standardized split data."""
    sup_cfg = cfg["supervised"]
    base_cfg = sup_cfg["baselines"]
    cv_folds = int(base_cfg.get("cv_folds", 3))
    n_jobs = int(sup_cfg.get("n_jobs", -1))

    specs: list[tuple[str, Any, dict[str, Any]]] = [
        (
            "RFC",
            RandomForestClassifier(random_state=seed),
            {
                "max_depth": list(base_cfg["rfc_grid"]["max_depth"]),
                "n_estimators": list(base_cfg["rfc_grid"]["n_estimators"]),
            },
        ),
        (
            "KNN",
            KNeighborsClassifier(metric=str(base_cfg["knn_grid"].get("metric", "euclidean"))),
            {
                "n_neighbors": list(base_cfg["knn_grid"]["n_neighbors"]),
            },
        ),
        (
            "SVM",
            SVC(cache_size=500, random_state=seed),
            {
                "C": list(base_cfg["svm_grid"]["C"]),
                "kernel": list(base_cfg["svm_grid"]["kernel"]),
            },
        ),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, estimator, param_grid in specs:
        t0 = time.perf_counter()
        gs = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv_folds,
            scoring="accuracy",
            n_jobs=n_jobs,
            refit=True,
        )
        gs.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        best_model = gs.best_estimator_
        y_pred_train = best_model.predict(X_train)

        t_inf0 = time.perf_counter()
        y_pred_test = best_model.predict(X_test)
        test_time_ms = (time.perf_counter() - t_inf0) * 1000.0

        train_acc = float(accuracy_score(y_train, y_pred_train) * 100.0)
        test_acc = float(accuracy_score(y_test, y_pred_test) * 100.0)
        rwa_pct, per_class = compute_rwa_from_predictions(y_test, y_pred_test)

        results[name] = {
            "best_params": gs.best_params_,
            "best_cv_score_pct": float(gs.best_score_ * 100.0),
            "train_acc_pct": train_acc,
            "test_acc_pct": test_acc,
            "rwa_pct": rwa_pct,
            "per_class_acc_pct": per_class,
            "train_time_s": float(train_time_s),
            "test_time_ms": float(test_time_ms),
            "y_pred_test": y_pred_test,
        }

    return results
