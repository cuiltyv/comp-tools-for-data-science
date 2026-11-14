# ECG Heartbeat Project – LSH, Graph Clustering & Deep Embeddings

02807 Computational Tools for Data Science, Autumn 2026

### 1. Environment

I started using python 3.11.x so get that one please and I wrote in the requirements.txt the libraries used, if you use one add it there for future reference. Run the following inside of your python env.

```bash
pip install -r requirements.txt
```

### 2. Folders
From the project root:
```bash
mkdir -p data/raw data/processed results/figures
```

Or create the folders by hand

### 3. Data
Download the **ECG Heartbeat Categorization Dataset** from Kaggle:
https://www.kaggle.com/shayanfazeli/heartbeat

Put these two files in `data/raw/`:
```
data/raw/mitbih_train.csv
data/raw/mitbih_test.csv
```

### 4. Preprocess
Open `notebooks/preprocess.ipynb`, select the **ecg** kernel, and run the first two cells.
It creates three files in `data/processed/`: `train.npz`, `val.npz`, `test.npz`.
The cell should print:
```
train X=(78798, 187)  X_win=(78798, 50)
val   X=(8756, 187)   X_win=(8756, 50)
test  X=(21892, 187)  X_win=(21892, 50)
```

## Using the data

First cell of any notebook in `notebooks/`:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
```

Then:
```python
from src.data import load_split, load_arrays

X, y = load_split("train")                    # full beat,     (78798, 187)
X_win, y = load_split("val", variant="window")    # first 400 ms,  (8756, 50)
arrays = load_arrays("train")                 # everything: X, X_win, y, length, mask, idx
```

X_win is X with the mask which is predetermined in the config.py file, if you want to change it change it there and run the preprocessing again. This is to avoid having padding.

Labels: 0 = N, 1 = S, 2 = V, 3 = F, 4 = Q.
**Use `train` and `val` for everything; touch `test` only for final numbers.**

## What preprocessing did
- Each row = one heartbeat, 187 samples at 125 Hz (8 ms apart), zero-padded at the end.
- Found each beat's true length and a mask of real signal vs padding.
- Per-beat z-score (mean 0, std 1) over the real samples only; padding set to 0.
- Two variants: full 187 samples, and a 50-sample window (400 ms), where ≥97.7% of beats in every class have no padding.
- Stratified 10% validation split from train (seed 42, set in `src/config.py`).
- Checked: no exact duplicate beats within or between train and test.

## Representations (Run A / B / C)

Distance convention for the whole project (`src/distance.py`, `src/config.py`): the 50-sample window as input, cosine similarity on train-centred, L2-normalised vectors. Every metric, LSH and graph step uses `Normaliser` from `src/distance.py`.

Run in this order:
1. `notebooks/pca.ipynb` saves `data/embeddings/pca_{4,8,16,32}/` (Run B).
2. `notebooks/convolutional_autoencoder.ipynb` saves `data/embeddings/ae_{4,8,16,32}/` (Run C). About 20 min on CPU.
3. `notebooks/representations.ipynb` runs experiment E1 (neighbour purity and a linear probe on val) and saves `results/figures/e1_purity_vs_dims.png`.

Main embedding size is `EMBED_DIM = 8`: PCA-32 keeps 99.7% of the variance of a 50-sample window, so 32 is barely compression.

```python
from src.embeddings import load_embedding
Z, y = load_embedding("pca_8", "train")   # or "raw", "ae_8", ...
```
