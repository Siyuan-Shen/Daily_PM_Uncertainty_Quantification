# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with this repository.

## Project Purpose

Uncertainty proxy estimation for a daily North American PM2.5 deep learning model (3D-CNN MoCE). The proxy is the **Mahalanobis distance** of each test observation from its nearest training neighbours in PCA space, computed under BLISCO (blind-site cross-validation) fold assignments.

## Running the Pipeline

Fill in the `TODO` placeholders in the settings block of the main script (`VERSION`, `TYPENAME`, `MAHAL_OUTPUT_DIR`) before running.

```bash
# single date range (one job)
python main_get_BLISCO_mahalanobis_distances.py \
    --startdate 20190101 --enddate 20191231

# all years in parallel on SLURM (submits 5 jobs, 2019-2023)
bash submit_all_years.sh

# custom year range
bash submit_all_years.sh 2020 2022

# single job manually
sbatch --export=ALL,STARTDATE=20190101,ENDDATE=20191231 run_one_year.sbatch
```

Edit `run_one_year.sbatch` to set your partition, memory, and conda/module activation.

There are no automated tests or lint configs. The three notebooks serve as interactive tests / development sandboxes:

```bash
jupyter notebook PCA_data_test.ipynb
jupyter notebook BLISCO_data_test.ipynb
jupyter notebook Mahalanobis_data_test.ipynb
```

## Architecture

### Module layout (`uncertainty_func/`)

| File | Role |
|---|---|
| `utils.py` | All global constants — channel names, file paths, model flags, `PCA_SAVE_DIR`, `PCA_threshold` |
| `data_func.py` | `CNN3DInputDatasets` — loads raw data at init, exposes `get_desired_range_inputdatasets` / `normalize_trainingdatasets` / `concatenate_trainingdatasets` |
| `iostream.py` | `load_BLISCO_recording`, `load_BLISCO_sites_indices` — load saved `.npy` model outputs |
| `BLISCO_data_preparation.py` | `find_corresponding_input_matrix` — splits a year's normalised data into test/train arrays for one fold |
| `PCA_Analysis.py` | Full PCA pipeline functions **but also runs heavy module-level code on import** (loads all 2019–2023 data) |
| `Process_Mahalanobis_Distances.py` | Mahalanobis + FAISS helpers **but imports `PCA_Analysis`**, triggering the same side effect |

**Critical**: do not `import` from `PCA_Analysis.py` or `Process_Mahalanobis_Distances.py` in any new script. Copy the needed functions instead (as done in `main_get_BLISCO_mahalanobis_distances.py`).

### Data shapes

- Raw 3D-CNN input per sample: `(N, 37, 3, 5, 5)` — 37 channels × 3-day window × 5×5 spatial patch
- After `prepare_pca_input`: `(N, 222)` — 6 summary statistics per channel (center-day, temporal mean/std, spatial mean/std, spatial heterogeneity)
- After PCA (95% variance threshold): `(N, n_components)` — typically ~50–100 PCs

### Key data conventions

- Dates are `int` in `YYYYMMDD` format
- Site dictionaries use **string integer keys** (`'0'`, `'1'`, …) throughout
- `BLISCO_index[ifold]` is an array over valid sites: `-1` = train, `1` = test
- `sites_recording` stores the integer site index for each (sample, date) pair; used to look up sites in `normalized_TrainingDatasets`

### PCA artefacts (saved per year)

Saved under `PCA_SAVE_DIR + 'time_{startdate}_{enddate}/'`:
- `scaler.pkl` — fitted `StandardScaler`
- `skewed_channels.npy` — channel indices that received `log1p` transform (|skewness| > 2)
- `pca_matrices_threshold_95.npz` — `components`, `train_mean`, `variance`, `variance_ratio`, `n_components`, `n_variables`
- `X_train_pca.npy` — full training set projected into PC space (reference for FAISS)

### Mahalanobis computation (per fold)

1. `transform_to_pc_space` — apply saved scaler + log transform + PCA projection (never refit)
2. `compute_global_cov_inv` — regularised covariance inverse from fold's **training** PC data
3. `build_faiss_index` — flat-L2 index on training PC data (GPU if available)
4. `find_neighbors` — k=20 nearest neighbours for each test sample
5. `compute_mahalanobis_distances` — `log(1 + sqrt(diff @ cov_inv @ diff))` using local neighbourhood mean

### Output layout (per year)

```
MAHAL_OUTPUT_DIR/<year>/
    mahal_dist.npy   (N_test,)   log-Mahalanobis per test sample
    obsPM.npy        (N_test,)   observed PM2.5
    finalPM.npy      (N_test,)   model-estimated PM2.5
    fold_id.npy      (N_test,)   which BLISCO fold each sample came from
```
