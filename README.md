# PM2.5 Uncertainty Estimation via Mahalanobis Distance

Uncertainty proxy estimation for a daily North American PM2.5 deep learning model (3D-CNN Mixture-of-Conditional-Experts, MoCE). The uncertainty proxy is the **log-Mahalanobis distance** of each test observation from its nearest training neighbours in PCA space, computed under **BLISCO** (blind-site cross-validation) fold assignments.

---

## Overview

For each test site-day, this pipeline:

1. Projects raw 3D-CNN inputs (37 channels × 3-day window × 5×5 spatial patch) into a low-dimensional PCA space.
2. For each BLISCO fold, builds a FAISS nearest-neighbour index over the fold's training samples in PC space.
3. Computes the Mahalanobis distance from each test sample to its local neighbourhood mean (k=20 neighbours) under the year-level covariance inverse.
4. Saves per-sample uncertainty scores alongside PM2.5 predictions and metadata.

The resulting `mahal_dist.npy` files serve as a post-hoc uncertainty proxy for the trained model — no changes to model weights are needed.

---

## Repository Structure

```
.
├── main_get_BLISCO_mahalanobis_distances.py   # Main pipeline entry point
├── run_one_year.sbatch                        # SLURM batch script (one year × one radius)
├── submit_all_years.sh                        # Convenience script: submit all years in parallel
│
└── uncertainty_func/                          # Core module
    ├── utils.py                               # Global constants: channel names, paths, model flags
    ├── data_func.py                           # CNN3DInputDatasets — loads and normalises raw inputs
    ├── iostream.py                            # Load saved BLISCO model outputs and site indices
    ├── BLISCO_data_preparation.py             # Split a fold's year data into test / train arrays
    ├── PCA_Analysis.py                        # PCA fit, transform, and save/load utilities
    └── Process_Mahalanobis_Distances.py       # Mahalanobis + FAISS helpers
```

> **Warning**: `PCA_Analysis.py` and `Process_Mahalanobis_Distances.py` run heavy data-loading code at **module import time**. Do not import them directly in new scripts — copy the required functions, as done in `main_get_BLISCO_mahalanobis_distances.py`.

---

## Data and Input Format

| Stage | Shape | Description |
|---|---|---|
| Raw 3D-CNN input | `(N, 37, 3, 5, 5)` | 37 channels × 3-day window × 5×5 spatial patch |
| After `prepare_pca_input` | `(N, 222)` | 6 summary statistics per channel (center-day value, temporal mean/std, spatial mean/std, spatial heterogeneity) |
| After PCA (95% variance) | `(N, n_components)` | Typically 50–100 principal components |

### Key conventions

- Dates are stored as `int` in `YYYYMMDD` format.
- Site dictionaries use **string integer keys** (`'0'`, `'1'`, …).
- `BLISCO_index[ifold]` is an array over valid sites: `-1` = train, `1` = test.

---

## Running the Pipeline

### Prerequisites

1. Fill in the `TODO` placeholders in the **settings block** near the top of `main_get_BLISCO_mahalanobis_distances.py`:
   - `VERSION` — output version string (e.g. `'v1.1.0'`)
   - `TYPENAME` — model type label (e.g. `'GaussianNormalized-PM25'`)
   - `MAHAL_OUTPUT_DIR` — root directory for output files

2. Ensure the conda/micromamba environment is activated (edit `run_one_year.sbatch` for your HPC setup).

### Single date range (local)

```bash
python main_get_BLISCO_mahalanobis_distances.py \
    --startdate 20190101 --enddate 20191231
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--startdate` | required | Start date (`YYYYMMDD`) |
| `--enddate` | required | End date (`YYYYMMDD`) |
| `--buffer_radius` | `20` | Spatial buffer radius (km) for site exclusion |
| `--n_neighbors` | `20` | k-NN neighbours for local mean |
| `--gpu_id` | `0` | GPU device ID (`-1` = all GPUs, CPU fallback if unavailable) |

### All years in parallel on SLURM

```bash
# Default: 2019–2023, all buffer radii
bash submit_all_years.sh

# Custom year range
bash submit_all_years.sh 2020 2022

# Custom year range and radii
bash submit_all_years.sh 2019 2023 "1 10 20"

# Manually submit a single year
sbatch --export=ALL,STARTDATE=20190101,ENDDATE=20191231,BUFFER_RADIUS=20 run_one_year.sbatch
```

---

## Output Layout

For each year and buffer radius:

```
MAHAL_OUTPUT_DIR/<year>/radius_<R>/
    mahal_dist.npy   (N_test,)   log-Mahalanobis uncertainty proxy per test sample
    obsPM.npy        (N_test,)   observed PM2.5
    finalPM.npy      (N_test,)   model-predicted PM2.5
    fold_id.npy      (N_test,)   BLISCO fold index
    dates.npy        (N_test,)   date in YYYYMMDD
    lat.npy          (N_test,)   site latitude
    lon.npy          (N_test,)   site longitude
```

---

## PCA Artefacts

Saved under `PCA_SAVE_DIR/time_{startdate}_{enddate}/`:

| File | Contents |
|---|---|
| `scaler.pkl` | Fitted `StandardScaler` |
| `skewed_channels.npy` | Channel indices receiving `log1p` transform (\|skewness\| > 2) |
| `pca_matrices_threshold_95.npz` | `components`, `train_mean`, `variance`, `variance_ratio`, `n_components`, `n_variables` |
| `X_train_pca.npy` | Full training set projected to PC space (FAISS reference) |

---

## Mahalanobis Distance Formula

For a test sample $\mathbf{x}$ with local neighbourhood mean $\boldsymbol{\mu}_k$:

$$d_M = \log\!\left(1 + \sqrt{(\mathbf{x} - \boldsymbol{\mu}_k)^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu}_k)}\right)$$

where $\Sigma^{-1}$ is the regularised inverse covariance of the year's training data in PC space ($\lambda_\text{reg} = 10^{-6}$).

---

## Interactive Notebooks

Three development/test notebooks are included:

| Notebook | Purpose |
|---|---|
| `PCA_data_test.ipynb` | Explore PCA fit, variance explained, and input feature distributions |
| `BLISCO_data_test.ipynb` | Inspect BLISCO fold assignments and data loading |
| `Mahalanobis_data_test.ipynb` | End-to-end Mahalanobis distance computation and sanity checks |
| `Mahalanobis_rRMSE_analysis.ipynb` | Evaluate uncertainty calibration via LOWESS-smoothed rRMSE vs distance curves |

```bash
jupyter notebook PCA_data_test.ipynb
```

---

## Dependencies

Core requirements (install into your environment):

```
numpy
scipy
scikit-learn
faiss-gpu   # or faiss-cpu if no GPU available
joblib
torch       # for data loading helpers
```

---

## Citation / Context

This uncertainty module is a companion to the **3D-CNN MoCE** daily North American PM2.5 model. The Mahalanobis distance proxy quantifies how far each test observation lies from the training distribution in the model's input feature space, providing a data-driven, training-free uncertainty estimate suitable for downstream reliability filtering.
