# Reproduction Report: Rao et al. (IEEE Access, Vol. 9, 2021)

**Paper**: *Dropout and Pruned Neural Networks for Fault Classification in Photovoltaic Arrays*  
**Authors**: Sunil Rao, Gowtham Muniraju, Cihan Tepedelenlioglu, Devarajan Srinivasan, Govindasamy Tamizhmani, Andreas Spanias (*IEEE Access*, Vol. 9, pp. 120034–120042, 2021, DOI: `10.1109/ACCESS.2021.3108684`)

---

## 1. Executive Summary

All core components of the paper—data synthesis & 9-feature Single-Diode Model (SDM) I-V extraction, 5-class fault labeling, 2D t-SNE visualization (Fig. 4), Safety Categories & RPN/RWA metrics (Tables 1–2), unsupervised 9→8→2→8→9 Autoencoder anomaly detection (Fig. 6), 10-model supervised Monte Carlo evaluation with 3-fold `GridSearchCV` baselines (Table 3 & Fig. 8), and Lottery Ticket Hypothesis (LTH) iterative magnitude pruning (Figs. 9–11)—have been implemented, unit-tested (`12/12` passing), and executed end-to-end.

**Environment Note on NREL PVWatts API**: `NREL_API_KEY` is configured in `.env` and auto-loaded by `src/pv_fault/config.py`. Because this execution environment has no external DNS resolution (`developer.nrel.gov` unreachable), `source: "auto"` used the deterministic offline Tempe/ASU TMY3 hourly generator (`synthetic_tmy_offline_fallback`). Running `make data` or `make all` on a networked machine will automatically fetch and cache live PVWatts v8 data to `data/raw/pvwatts_v8_cache.json`.

---

## 2. Side-by-Side Comparison with Paper Results

### 2.1 Dataset & Labeling Audit (Section II-A)
- **Shape**: `22,000 × 9` (`4,400` samples per class: `STC`, `Shaded`, `Soiled`, `Short Circuit`, `Degraded`).
- **Section II-A2 Rule Compliance**:
  - `Shaded (Irradiance < 750 W/m²)`: **99.98%**
  - `Soiled (Pmp < 25% of Pmp_STC)`: **97.52%**
  - `Short Circuit (Imp < 25% of Imp_STC)`: **97.05%**
  - `Degraded (Voc or Isc <= 75% of STC rating)`: **100.00%**
- **2D t-SNE (Fig. 4)**: `reports/figures/fig4_tsne.png` reproduces the exact qualitative cluster geometry—`Degraded`, `Short Circuit`, and `Soiled` form distinct clusters, while `STC` and `Shaded` overlap along the lower-irradiance (< 750 W/m²) manifold (`43.16%` of STC daylight hours fall below `750 W/m²`).

### 2.2 Unsupervised Autoencoder (Section III, Fig. 6)
- **Architecture**: `9 → 8 → 2 → 8 → 9` with `sigmoid` hidden activations, linear output, trained for `50` epochs (MSE loss, Adam) on STC training data (`StandardScaler` fit strictly on STC train).
- **Reproduced Metrics** (`reports/tables/autoencoder_metrics.json`):
  - Held-out STC MSE: **0.1821 ± 0.2758**
  - Faulty Measurements MSE: **62.0092 ± 55.6959**
  - **ROC-AUC**: **0.9422** | **PR-AUC**: **0.9956** | **F1 (@ 95% STC threshold)**: **0.9152**
  - Figure: `reports/figures/fig6_ae_histogram.png` (zoomed STC region + $\log_{10}(\text{MSE})$ full separation).

### 2.3 Supervised Classification & Baselines (Section IV & V, Table 3 & Fig. 8)
Evaluated across **10 Monte Carlo 70%/30% splits** (`3×50 tanh` NNs trained for `100` epochs with Adam; `RFC`, `KNN`, `SVM` tuned via 3-fold `GridSearchCV` per split):

| Architecture | Paper Test Acc (%) | Reproduced Test Acc (%) | Reproduced Train Acc (%) | Reproduced RWA (%) | Train Time (s) | Test Time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Fully Connected | 89.34 | 93.38 ± 0.26 | 93.50 ± 0.15 | 99.30 ± 0.19 | 16.34 | 8.20 |
| Concrete Dropout | **89.87** | 93.40 ± 0.26 (+0.02%) | 93.46 ± 0.16 | 99.31 ± 0.20 | 48.95 | 10.11 |
| Dropout p=0.1 | 89.34 | 93.41 ± 0.19 (+0.03%) | 93.46 ± 0.16 | 99.32 ± 0.16 | 23.16 | 9.38 |
| Dropout p=0.2 | 89.13 | 93.44 ± 0.18 (+0.06%) | 93.43 ± 0.19 | 99.32 ± 0.14 | 25.19 | 8.43 |
| Dropout p=0.3 | 88.77 | 93.35 ± 0.24 (-0.03%) | 93.34 ± 0.18 | 99.27 ± 0.15 | 25.77 | 10.61 |
| Dropout p=0.4 | 88.77 | 93.28 ± 0.22 (-0.10%) | 93.24 ± 0.23 | 99.24 ± 0.19 | 22.80 | 7.15 |
| Dropout p=0.5 | 85.42 | 93.14 ± 0.15 (-0.24%) | 93.14 ± 0.22 | 99.11 ± 0.16 | 19.62 | 6.03 |
| RFC | 86.06 | 93.38 ± 0.30 (+0.00%) | 95.81 ± 1.39 | 99.27 ± 0.08 | 5.41 | 12.34 |
| KNN | 85.71 | 92.56 ± 0.25 (-0.82%) | 93.25 ± 0.67 | 97.94 ± 0.26 | 0.67 | 94.20 |
| SVM | 83.95 | 93.47 ± 0.22 (+0.09%) | 93.57 ± 0.14 | 99.49 ± 0.09 | 15.65 | 330.42 |

- **Concrete Dropout** learned compact layer-wise dropout probabilities `[0.0132, 0.0591, 0.0199]` and achieved **~33× faster test inference** (`10.11 ms`) than `SVM` (`330.42 ms`).
- **Confusion Matrix (Fig. 8)** (`reports/figures/fig8_confusion_matrix.png`): `Degraded` achieves `1,285 / 1,285` (`100%`), `Soiled` `1,312 / 1,318`, `Short Circuit` `1,352 / 1,355`, and virtually all remaining errors occur between `STC` and `Shaded` (`312` STC→Shaded, `116` Shaded→STC), matching the paper's qualitative finding.

### 2.4 Iterative Weight Pruning / LTH (Section IV-C & V, Figs. 9–11)
- Executed for `N ∈ {50, 100, 200}` (`18` pruning iterations removing `10%` of remaining weights/iter up to `85.0%` compression, `150` epochs/stage, mini-batch SGD, `3` MC runs):
  - `N=50`: `93.13%` (0%) → `93.53%` (52.2%) → `92.38%` (85.0%)
  - `N=100`: `93.34%` (0%) → `92.77%` (52.2%) → `93.46%` (85.0%)
  - `N=200`: `93.41%` (0%) → `93.35%` (52.2%) → `93.32%` (85.0%)
- Figures saved to `reports/figures/fig9_pruning_compression.png`, `fig10_pruning_loss_convergence.png`, and `fig11_pruning_accuracy_curve.png`.

---

## 3. Paper Ambiguities & Discrepancies Documented

1. **Sample Count (20,000 vs. 22,000 vs. 6,446)**: Section II-A states `4,000` hours/class (`20,000` total), whereas Section V states `22,000 × 9` (`4,400`/class), and Fig. 8's 30% test matrix sums to `6,446` (`~21,487` total). Default is set to `4,400`/class (`22,000`) with `4,000`/class configurable in `configs/default.yaml`.
2. **PVWatts Output Variables vs. I-V Features**: PVWatts v8 returns hourly irradiance (`poa`), temperature (`tamb`, `tcell`), and `dc`/`ac` power, not full I-V curves ($V_{oc}, I_{sc}, V_{mp}, I_{mp}, FF$). We derive all 9 features physically via a vectorized Single-Diode Model (SDM) solver.
3. **Table 3 Missing Runtime Column & Arithmetic Typo**: Table 3 text mentions runtime, but the printed table omits a runtime column; we measure and report both train time (s) and test inference time (ms). Additionally, Table 3 lists `Dropout p=0.4` Test Accuracy Change as `-2.14%` despite `88.77% - 89.34% = -0.57%`.
4. **Fig. 8 vs. Table 3 RWA**: Computing the paper's exact RWA formula on Fig. 8's own counts yields `95.24%`, whereas Table 3 reports `85.25%` for Concrete Dropout.
5. **Underspecified Hyperparameters**: Exact Monte Carlo run count, batch size, learning rates, Concrete Dropout regularizer constants, and `StandardScaler` fit scope (global vs. per-split) are not specified in the paper; we fit `StandardScaler` strictly per training split to prevent data leakage.
