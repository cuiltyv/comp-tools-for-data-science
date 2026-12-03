# ECG Heartbeat Project – LSH, Graph Clustering & Deep Embeddings

02807 Computational Tools for Data Science, Autumn 2026

A label-efficient ECG arrhythmia classifier built on the Kaggle MIT-BIH Heartbeat dataset (5 classes: `N`, `S`, `V`, `F`, `Q`). The pipeline compares **Raw**, **PCA**, and **1D CNN Autoencoder** representations through our own **SimHash LSH** kNN graph, **Louvain & Spectral clustering**, and **semi-supervised classification** at 1%, 5%, and 10% label budgets.

---

## 1. Setup

### Environment
Use Python **3.11** and install the dependencies in a virtual environment from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data
Download the **ECG Heartbeat Categorization Dataset** from Kaggle:
https://www.kaggle.com/shayanfazeli/heartbeat

Place the two MIT-BIH CSV files in `data/raw/`:
```text
data/raw/mitbih_train.csv
data/raw/mitbih_test.csv
```

---

## 2. Running the Experiments (End to End)

Run all commands from the **repository root** with your virtual environment active.
**Rule:** use `train` and `val` for all tuning and model selection; touch `test` only once at the very end.

### Step 1 — Preprocess & EDA (Step 2 of the plan)
```bash
python -m src.preprocess --diagnostics
```
Creates `data/processed/{train,val,test}.npz` (`train`: 78,798 beats, `val`: 8,756, `test`: 21,892), prints class counts, window padding coverage, and exact duplicate counts, and saves EDA plots (`results/figures/eda_class_beats.png`, `results/figures/eda_beat_lengths.png`).

*(If you already preprocessed and only want to regenerate the EDA plots, run `python -m src.preprocess --plots-only`.)*

### Step 2 — Build Representations & Evaluate E1 (Steps 3–4)
```bash
python -m src.pca --dims 8 32
python -m src.convolutional_autoencoder --dims 8 32
python -m src.representations --names raw pca_8 pca_32 ae_8 ae_32
```
- `src.convolutional_autoencoder` automatically selects **CUDA → MPS → CPU** (override with `--device cpu|mps|cuda`).
- Omit `--dims` to sweep all four sizes `[4, 8, 16, 32]`.
- Validation E1 results are saved to `results/e1_representation_metrics.csv` and `results/figures/e1_purity_vs_dims.png`.
- **Key E1 finding:** 32 dimensions outperform 8 dimensions on rare classes `S` and `F`, and `ae_32` beats both `pca_32` and `raw` on the linear probe (`macro_f1 = 0.685` vs `0.577` / `0.576`). Because of this, E2–E4 default to `raw pca_32 ae_32`.

### Step 3 — Benchmark LSH & Build Training Graphs (E2 / Step 5)
```bash
# Option A: run both validation LSH sweeps and build training graphs (16x16, k=10 union)
python -m src.run_e2_lsh

# Option B: sweep first, inspect e2_lsh_recall_vs_time.png, then build graphs with chosen L, r, k
python -m src.run_e2_lsh --skip-graphs
python -m src.run_e2_lsh --skip-benchmark --bands 16 --bits 16 --graph-k 10
```
Saves `results/e2_lsh_benchmark.csv`, `results/e2_holter_extrapolation.csv`, `results/e2_graph_summary.csv`, `results/figures/e2_lsh_recall_vs_time.png`, and sparse training graphs under `data/graphs/`.

### Step 4 — Graph Clustering & Community Plots (E3 / Step 6)
```bash
python -m src.run_e3_clustering
```
Sweeps custom Louvain (`gamma ∈ {0.5, 1.0, 1.5, 2.0}`), compares against NetworkX Louvain at `gamma = 1.0`, and runs normalized-Laplacian spectral clustering (`k ∈ {5, 10, 15}`, capped at 20k stratified nodes when the graph is large). Saves `results/e3_clustering_metrics.csv`, reusable `gamma = 1.0` Louvain partitions under `results/clustering/`, and community mean-waveform plots in `results/figures/`.

### Step 5 — Semi-Supervised Classification (E4 / Step 7)
```bash
# Validation evaluation at 1%, 5%, and 10% label budgets across 3 seeds
python -m src.semi_supervised
```
Compares cosine `knn_labels_only`, `logreg_labels_only`, weighted `label_propagation`, and `community_vote` under identical stratified masks, attaching held-out beats inductively via the frozen training LSH index. Saves `results/e4_semi_supervised_val.csv`, `results/e4_summary_val.csv`, `results/figures/e4_macro_f1_vs_budget_val.png`, and `results/figures/e4_confusion_matrix_5pct_val.png`.

Once all hyperparameters are frozen on validation and test embeddings are exported from the saved models, run the final test evaluation **once**:
```bash
python -m src.semi_supervised --split test
```

> For CLI flags, function breakdowns, and output schemas for E2–E4, see [docs/experiments_guide.md](docs/experiments_guide.md). For clustering details, see [docs/graph_clustering.md](docs/graph_clustering.md).

---

## 3. Repository Overview

| Module | Role |
| --- | --- |
| `src/config.py` | Shared paths, `SEED = 42`, `WINDOW_LEN = 50`, class names, and default dimensions |
| `src/data.py` | CSV loading, zero-padding detection, masked per-beat z-scoring, stratified splitting |
| `src/preprocess.py` | CLI to generate processed `.npz` splits, diagnostics, and Step 2 EDA figures |
| `src/distance.py` | Shared cosine convention: train-mean-centred, L2-normalised `Normaliser` |
| `src/embeddings.py` | Unified `save_embedding` / `load_embedding` API for `raw`, `pca_*`, `ae_*` |
| `src/pca.py` | Fits PCA on train only, saves embeddings, `pca_model.npz`, and variance plot |
| `src/convolutional_autoencoder.py` | 1D CNN autoencoder with masked MSE, best-val checkpointing, and `tqdm` progress |
| `src/metrics.py` & `src/representations.py` | Experiment E1: validation neighbour purity@10 and logistic linear probe |
| `src/lsh.py` & `src/run_e2_lsh.py` | Own SimHash LSH with banding, batched `exact_knn`, kNN graph builder, and E2 runner |
| `src/louvain.py`, `src/spectral.py`, `src/graph_utils.py`, `src/run_e3_clustering.py` | Own multilevel Louvain, sparse spectral clustering, partition metrics, and E3 runner |
| `src/semi_supervised.py` | Experiment E4: label masking, baselines, label propagation, community vote, and runner |

### Preprocessing & Distance Conventions
- Each beat has 187 samples at 125 Hz (8 ms/sample) with trailing zero padding; labels are `0=N, 1=S, 2=V, 3=F, 4=Q`.
- `X_win` crops raw beats to the first `WINDOW_LEN = 50` samples (400 ms, ≥97.7% padding-free across all classes) and independently z-scores real samples.
- All representations are saved **unnormalised**; `Normaliser` (train-mean centering + L2 normalisation) is fitted on `train` inside `exact_knn`, `SimHashLSH`, and `neighbour_purity` so Raw, PCA, and Autoencoder use the exact same cosine similarity.

### Loading Data, Embeddings & Graphs in Python
```python
from src.data import load_split, load_arrays
from src.embeddings import load_embedding
from src.lsh import load_graph

X, y = load_split("train")                        # full beats,   (78798, 187)
X_win, y = load_split("val", variant="window")    # 400 ms crop,  (8756, 50)
arrays = load_arrays("train")                     # X, X_win, y, length, mask, idx

Z, y = load_embedding("ae_32", "train")           # or "raw", "pca_32", ...
A = load_graph("ae_32_k10_union")                 # sparse (78798, 78798) CSR matrix
```

---

## 4. Running Tests

Run the synthetic unit and end-to-end test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

See [REMAINING_TODOS.md](REMAINING_TODOS.md) for the current experiment & report checklist.
