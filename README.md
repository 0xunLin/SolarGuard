# Dropout and Pruned Neural Networks for Fault Classification in Photovoltaic Arrays — Replication

End-to-end, reproducible replication of:
> Sunil Rao, Gowtham Muniraju, Cihan Tepedelenlioglu, Devarajan Srinivasan, Govindasamy Tamizhmani, and Andreas Spanias, *"Dropout and Pruned Neural Networks for Fault Classification in Photovoltaic Arrays,"* IEEE Access, Vol. 9, pp. 120034–120042, 2021, DOI: `10.1109/ACCESS.2021.3108684`.

## Project Structure

- `configs/default.yaml` — Central configuration for PVWatts API, dataset size, RPN weights, autoencoder, supervised models, grid searches, and LTH pruning.
- `src/pv_fault/data/` — PVWatts v8 API client (`NREL_API_KEY` + offline TMY3 fallback), vectorized Single-Diode Model I-V solver, 9-feature builder, 5-class labeling/audit, and 2D t-SNE visualization (Fig. 4).
- `src/pv_fault/metrics/` — Table 1 safety categories, Table 2 RPN scores, RPN Weighted Accuracy (RWA), Table 3 exports (CSV/JSON/MD), and confusion matrix visualization (Fig. 8).
- `src/pv_fault/models/` — Unsupervised autoencoder (`9->8->2->8->9` sigmoid, Fig. 6), `3x50 tanh` MLP & Uniform Dropout (`p in 0.1..0.5`), Concrete Dropout (Gal et al. 2017), and GridSearchCV baselines (RFC, KNN, SVM).
- `src/pv_fault/experiments/` — Monte Carlo supervised evaluation and Lottery Ticket Hypothesis iterative magnitude pruning (`N in {50,100,200,500,1000}`, ReLU, 150 epochs, Figs. 9–11).
- `tests/` — Unit & CLI smoke tests.
- `REPRODUCTION_REPORT.md` — Quantitative comparison against the paper's tables/figures and documentation of paper ambiguities.

## Quickstart

```bash
# 1. Setup virtual environment (inherits system packages + editable install)
make setup

# 2. Run unit & smoke tests
make test

# 3. Run the complete pipeline (offline TMY fallback by default if NREL_API_KEY is unset)
make all

# Optional: fetch live NREL PVWatts v8 hourly weather/irradiance first
export NREL_API_KEY="your_nrel_api_key"
.venv/bin/python -m pv_fault.cli all --source pvwatts --force-data
```

## Individual Stages

```bash
make data         # Build dataset & audit Section II-A2 rules
make tsne         # Generate Fig. 4 (2D t-SNE)
make autoencoder  # Train AE & generate Fig. 6 (anomaly histogram)
make supervised   # Run Monte Carlo classifiers & baselines -> Table 3 + Fig. 8
make pruning      # Run LTH pruning -> Figs. 9, 10, 11
```
