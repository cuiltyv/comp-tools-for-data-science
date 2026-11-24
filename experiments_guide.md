# Experiment Runners Guide (E2, E3, E4 & EDA)

This document explains the experiment runner scripts added to execute Steps 2, 5, 6, 7, and 8 of [HeartBeatProject.pdf](../HeartBeatProject.pdf) end to end:

```text
data/raw/*.csv
  └─► src/preprocess.py            (splits + Step 2 EDA figures)
        └─► src/pca.py & src/convolutional_autoencoder.py
              └─► src/representations.py   (E1: purity@10 & linear probe)
                    └─► src/run_e2_lsh.py          (E2: LSH sweeps + saved kNN graphs)
                          └─► src/run_e3_clustering.py     (E3: Louvain, NetworkX, spectral)
                                └─► src/semi_supervised.py         (E4: 1%/5%/10% classification)
```

All three experiment scripts (`run_e2_lsh.py`, `run_e3_clustering.py`, `semi_supervised.py`) default to `--names raw pca_32 ae_32` because validation E1 results (`results/e1_representation_metrics.csv`) showed that **32 dimensions** preserve rare arrhythmia classes (`S` and `F`) much better than 8 dimensions, and `ae_32` outperformed both `pca_32` and `raw` on the linear probe (`macro_f1 = 0.685` vs `0.577` / `0.576`). You can override `--names` on any script.

---

## 1. Step 2 EDA Plots — `src/preprocess.py`

In addition to creating `data/processed/{train,val,test}.npz` and printing window-coverage / duplicate diagnostics, `src/preprocess.py` includes two Step 2 EDA plotters:

- `plot_class_beats(X, labels, n_samples=20, seed=42)` — plots each class's mean waveform over 20 random training beats with the 50-sample crop marked.
- `plot_beat_lengths(lengths, labels)` — plots per-class histograms of true (unpadded) beat lengths with class medians and the 50-sample cutoff.

### Commands
```bash
# Full preprocessing + text diagnostics + EDA plots
python -m src.preprocess --diagnostics

# Only regenerate EDA plots from an existing data/processed/train.npz
python -m src.preprocess --plots-only
```

### Outputs
- `results/figures/eda_class_beats.png`
- `results/figures/eda_beat_lengths.png`

---

## 2. Experiment E2: LSH Benchmark & kNN Graphs — `src/run_e2_lsh.py`

Benchmarks our SimHash LSH implementation (`src/lsh.py`) against batched brute-force `exact_knn`, extrapolates runtime savings to multi-million-beat Holter archives, and builds reusable sparse training graphs for E3 and E4.

### Main functions
- `benchmark_lsh(names, grid, ks, n_queries, seed)` — samples a fixed reproducible set of validation queries (`n_queries=2000`), runs `exact_knn` once per representation at `max(ks)`, then sweeps `(num_bands, bits_per_band)` around `16 × 8` and scores `recall@k`, build/query times, candidate counts, and missing-neighbour rates for `k ∈ {10, 15, 20}`.
- `extrapolate_holter(results, k=10)` — projects measured exact vs best-LSH query speeds to archives of `100k`, `1M`, and `5M` beats (PDF p. 5).
- `plot_lsh_tradeoff(results, k=10)` — plots neighbour recall versus query time with brute-force exact time marked (Report Figure 1).
- `build_and_save_graphs(names, num_bands, bits_per_band, k, mutual, seed)` — builds training self-query kNN graphs (`X_query=None`, excluding self-loops and non-positive similarities) and saves them to `data/graphs/<name>_k<k>_<union|mutual>.npz`.

### Commands
```bash
# Run both the validation LSH sweep and graph building with default 16x8, k=10 union
python -m src.run_e2_lsh

# Recommended two-step workflow: sweep first, inspect plot, then build graphs with chosen L, r, k
python -m src.run_e2_lsh --skip-graphs
python -m src.run_e2_lsh --skip-benchmark --bands 16 --bits 8 --graph-k 10

# Optional mutual kNN graph instead of union kNN
python -m src.run_e2_lsh --skip-benchmark --bands 16 --bits 8 --graph-k 10 --mutual
```

### Outputs
- `results/e2_lsh_benchmark.csv`
- `results/e2_holter_extrapolation.csv`
- `results/e2_graph_summary.csv`
- `results/figures/e2_lsh_recall_vs_time.png`
- `data/graphs/<name>_k<k>_<union|mutual>.npz`

---

## 3. Experiment E3: Graph Clustering & Community Analysis — `src/run_e3_clustering.py`

Runs unsupervised graph clustering on the saved E2 training graphs without using beat labels during clustering (labels are used only afterwards to score ARI/NMI and inspect community class mixtures).

### Main functions
- `run_clustering_experiments(...)`:
  - **Custom Louvain (`src/louvain.py`)**: sweeps resolutions `gamma ∈ {0.5, 1.0, 1.5, 2.0}` across seeds `{42, 43, 44}`. Saves the `gamma=1.0` partition (first seed) to `results/clustering/<name>_louvain_gamma1.0.npz` so E4 community voting can reuse it directly.
  - **NetworkX Louvain reference (`networkx_louvain`)**: runs `nx.community.louvain_communities` at `gamma=1.0` on the same weighted graph to compare runtime and modularity.
  - **Spectral clustering (`src/spectral.py`)**: sweeps `k ∈ {5, 10, 15}` across seeds `{42, 43, 44}` on a connected subgraph returned by `select_spectral_subgraph` (largest connected component, stratified-capped at `--max-spectral-nodes 20000` per the PDF p. 13 fallback so sparse `eigsh` stays fast and connected; coverage is recorded in the metrics table).
- `plot_communities(name, top_n=8)` — plots the mean ECG waveform of the `top_n` largest Louvain communities, coloured by majority class and annotated with size and purity (Report Figure 3).

### Commands
```bash
# Default sweep on k10_union graphs for raw, pca_32, ae_32
python -m src.run_e3_clustering

# Custom graph suffix or faster pilot with 1 seed
python -m src.run_e3_clustering --graph-suffix k10_union --seeds 42
```

### Outputs
- `results/e3_clustering_metrics.csv` (modularity at $\gamma=1$, ARI, NMI, Davies–Bouldin on normalised embeddings, cluster count, coverage, runtime)
- `results/clustering/<name>_louvain_gamma1.0.npz`
- `results/figures/e3_louvain_communities_<name>.png`

---

## 4. Experiment E4: Semi-Supervised Classification — `src/semi_supervised.py`

Implements Step 7 of the project plan and compares whether graph structure improves arrhythmia classification when only **1%, 5%, or 10%** of training beats are labelled.

### Methods implemented
All methods receive the **exact same stratified label masks** (`sample_label_mask`) for each `(budget, seed)` pair; hidden training labels never enter fitting, propagation, or voting:

1. **`labels_only_knn`** — cosine kNN (`k=5`) over revealed training beats only (no graph).
2. **`labels_only_logreg`** — logistic regression with `StandardScaler` fitted on revealed training beats only (no graph).
3. **`label_propagation`** — iterative weighted label propagation (`F <- P @ F` with revealed nodes clamped to one-hot labels each iteration) on the full sparse training graph.
4. **`community_vote`** — assigns each Louvain community its majority revealed class (loading `results/clustering/<name>_louvain_gamma1.0.npz` from E3 if available, or computing Louvain once if missing).

### Inductive held-out prediction (`predict_from_lsh_neighbors`)
Validation (or final test) beats are **never added to the training graph**. Instead, a frozen `SimHashLSH` index fitted on `train` finds each held-out beat's `k` training neighbours and aggregates positive-weight neighbour scores. Queries with no positive-weight scored neighbours (or unlabelled communities/isolates) fall back cleanly to `labels_only_knn`, and the fallback rate is logged.

### Commands
```bash
# Validation sweep (1%, 5%, 10% budgets x 3 seeds)
python -m src.semi_supervised

# Match custom LSH/graph settings from E2
python -m src.semi_supervised --graph-suffix k10_union --bands 16 --bits 8 --k 10

# Final one-shot test evaluation (only after freezing all choices on validation!)
python -m src.semi_supervised --split test
```

> **Before running `--split test`:** make sure `data/embeddings/<name>/test.npz` exists for your chosen representations, generated from the **frozen** `pca_model.npz` / `weights.pt` (avoid re-running `src.pca --include-test` or `src.convolutional_autoencoder --include-test` if you want to keep your exact already-trained models without refitting).

### Outputs
- `results/e4_semi_supervised_<split>.csv` (every run's macro-F1, per-class recall `N..Q`, and fallback rate)
- `results/e4_summary_<split>.csv` (mean ± std across seeds for `macro_f1`, `recall_S`, `recall_F`, `fallback_rate`)
- `results/figures/e4_macro_f1_vs_budget_<split>.png` (Report Figure 2)
- `results/figures/e4_confusion_matrix_5pct_<split>.png` (Report Figure 4)

---

## 5. Verification Tests — `tests/test_experiments_e2_e3_e4.py`

Covers both algorithmic invariants and a synthetic end-to-end smoke test:
- **Zero hidden-label leakage:** corrupts every unrevealed training label and asserts `label_propagation` and `community_vote` return byte-identical scores.
- **Fallback behaviour:** verifies unseeded communities and missing LSH neighbours route cleanly to fallback predictions.
- **Full E2 → E3 → E4 pipeline:** runs all three CLIs on synthetic data in a temporary directory and asserts every CSV, graph, cluster file, and PNG figure is created.

Run all tests from the repository root:
```bash
python -m unittest discover -s tests -v
```
