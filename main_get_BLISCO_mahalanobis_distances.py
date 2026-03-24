"""
main_get_BLISCO_mahalanobis_distances.py

Pipeline
--------
Step 1 – For each year 2019-2023 (YYYY0101 – YYYY1231):
           Fit and save PCA on all sites' normalised training data for that year.
           If PCA matrices already exist on disk, load them instead.

Step 2 – Load BLISCO recordings (full 2019-2023 period) and the per-fold
           site-assignment indices.

Step 1b– Compute (or load) year-level covariance inverse from all training
           data in PC space; saved to MAHAL_OUTPUT_DIR/<date_label>/.

Step 3 – For each year × fold:
           a. Extract test / train input matrices and the matching obs / final PM
           b. Project both to PC space using the year-specific PCA
           c. Build a FAISS index on the fold's training PC data
           d. Find nearest neighbours for the test PC data
           e. Compute log-Mahalanobis distances using the year-level cov_inv
           Aggregate all folds and save per year.

Outputs (one directory per year):
    mahal_dist.npy   – (N_test_year,)  log(1+dist) for every test sample
    obsPM.npy        – (N_test_year,)  observed PM2.5
    finalPM.npy      – (N_test_year,)  model-estimated PM2.5
    fold_id.npy      – (N_test_year,)  integer fold index for each sample
    dates.npy        – (N_test_year,)  date (YYYYMMDD int) for each sample
    lat.npy          – (N_test_year,)  site latitude for each sample
    lon.npy          – (N_test_year,)  site longitude for each sample

NOTE: all strings marked TODO need to be filled in before running.
"""

import argparse
import os
import gc
import time

import numpy as np

from uncertainty_func.utils import (
    species,
    total_channel_names,
    PCA_SAVE_DIR,
    PCA_threshold,
    Get_typeName,
    Apply_3D_CNN_architecture,
    Apply_CNN_architecture,
    Apply_CNN_Transformer_architecture,
    Apply_Transformer_architecture,
    MoCE_num_experts,
    MoCE_Settings,
    MoE_num_experts,
    MoE_Settings
)
from uncertainty_func.data_func import CNN3DInputDatasets
from uncertainty_func.iostream import load_BLISCO_recording, load_BLISCO_sites_indices
from uncertainty_func.BLISCO_data_preparation import find_corresponding_input_matrix
from uncertainty_func.PCA_Analysis import (
    fit_and_save_pca,
    load_pca_matrices,
    transform_to_pc_space,
)
from uncertainty_func.Process_Mahalanobis_Distances import (
    compute_global_cov_inv,
    load_global_cov_inv,
    build_faiss_index,
    find_neighbors,
    compute_mahalanobis_distances,
)


# =============================================================================
# SETTINGS  <- fill in before running
# =============================================================================

VERSION  = 'v1.1.0'   # e.g. 'v1.1.0'

# BLISCO cross-validation configuration (must match the training run)
# BUFFER_RADIUS is passed via --buffer_radius at runtime; only folds/seeds are static
BLISCO_CV_FOLDS = 10
BLISCO_CV_SEEDS = 10

# Description suffix used in BLISCO recording filenames (must match training run)
DESCRIPTION = '_AVD_d20250804_Filled_AOD_NAPS_20250807_BenchMark_scsg_GCHP_270dayfilling'

# Derived automatically — matches the BLISCO recording's objective type
# (notebook uses bias=False, normalize_species=True for the recording typename)
TYPENAME = Get_typeName(bias=False, normalize_bias=False, normalize_species=True,
                        absolute_species=False, log_species=False, species=species)

NCHANNEL = len(total_channel_names)

# Date range of the BLISCO recordings (strings, as in recording filenames)
BEGINDATES = '20190101'
ENDDATES   = '20231231'

# Width / height / depth must match the model architecture
WIDTH  = 5
HEIGHT = 5
DEPTH  = 3

# Output root — sub-dirs per radius and date range are created automatically
# Final layout: MAHAL_OUTPUT_DIR/radius_<R>/<startdate>_<enddate>/
if Apply_CNN_architecture:
    Model_structure_type = 'CNNModel'    
elif Apply_3D_CNN_architecture:
    if MoE_Settings:
        Model_structure_type = '3DCNN_MoE_{}Experts_Model'.format(MoE_num_experts)
    elif MoCE_Settings:
        Model_structure_type = '3DCNN_MoCE_{}Experts_Model'.format(MoCE_num_experts)
    else:
        Model_structure_type = 'CNN3DModel'     
elif Apply_Transformer_architecture:
    Model_structure_type = 'TransformerModel'            
elif Apply_CNN_Transformer_architecture:
    Model_structure_type = 'CNNTransformerModel'   
    
MAHAL_OUTPUT_DIR = f'./results/BLISCO_mahalanobis/{VERSION}/{Model_structure_type}_Channel{NCHANNEL}{DESCRIPTION}'  # e.g. './results/BLISCO_mahalanobis/'


# =============================================================================
# MAIN
# =============================================================================

BUFFER_RADII = [0, 1, 3, 5, 7, 10, 20, 30, 40, 50, 70, 100]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compute BLISCO Mahalanobis distances for one date range and one buffer radius.'
    )
    parser.add_argument(
        '--startdate', type=int, required=True,
        help='Start date in YYYYMMDD format (e.g. 20190101).'
    )
    parser.add_argument(
        '--enddate', type=int, required=True,
        help='End date in YYYYMMDD format (e.g. 20191231).'
    )
    parser.add_argument(
        '--buffer_radius', type=int, required=True,
        choices=BUFFER_RADII,
        help=f'Buffer radius in km for BLISCO site exclusion zone. Choices: {BUFFER_RADII}.'
    )
    parser.add_argument(
        '--n_neighbors', type=int, default=20,
        help='Number of FAISS nearest neighbours (default: 20).'
    )
    parser.add_argument(
        '--gpu_id', type=int, default=0,
        help='GPU id for FAISS (-1 = all GPUs, 0/1/… = specific GPU, '
             'CPU used automatically when no GPU is found).'
    )
    return parser.parse_args()


def main():
    t_total       = time.time()
    args          = parse_args()
    startdate     = args.startdate
    enddate       = args.enddate
    buffer_radius = args.buffer_radius
    date_label    = f'{startdate}_{enddate}'

    # Build evaluation type from the buffer radius (matches training-run naming)
    evaluation_type = 'BLISCO_{}km_{}folds_{}seeds'.format(
        buffer_radius, BLISCO_CV_FOLDS, BLISCO_CV_SEEDS
    )

    # ----------------------------------------------------------------
    # Initialise dataset object (loads metadata / mean-std matrices only)
    # ----------------------------------------------------------------
    print("Initialising CNN3DInputDatasets...")
    t0 = time.time()
    Init_CNN_Datasets = CNN3DInputDatasets(
        species              = species,
        total_channel_names  = total_channel_names,
        bias                 = False,
        normalize_bias       = False,
        normalize_species    = True,
        absolute_species     = False,
        datapoints_threshold = 0,
    )
    sites_lat_array = Init_CNN_Datasets.sites_lat
    sites_lon_array = Init_CNN_Datasets.sites_lon
    print(f"  CNN3DInputDatasets init: {time.time()-t0:.1f}s")

    # ----------------------------------------------------------------
    # Load BLISCO recordings (full 2019-2023, all folds combined)
    # ----------------------------------------------------------------
    print(f"\nLoading BLISCO recordings (radius={buffer_radius}km, {evaluation_type})...")
    t0 = time.time()
    (final_data_recording,
     obs_data_recording,
     sites_recording,
     dates_recording,
     blisco_sites_lat,
     blisco_sites_lon,
     training_sites_recording,
     training_dates_recording) = load_BLISCO_recording(
        species         = species,
        version         = VERSION,
        begindates      = BEGINDATES,
        enddates        = ENDDATES,
        evaluation_type = evaluation_type,
        typeName        = TYPENAME,
        nchannel        = NCHANNEL,
        special_name    = DESCRIPTION,
        width           = WIDTH,
        height          = HEIGHT,
        depth           = DEPTH,
    )

    print(f"  BLISCO recordings loaded: {time.time()-t0:.1f}s")

    # Load per-fold site-assignment indices
    print("Loading BLISCO site-fold indices...")
    t0 = time.time()
    valid_site_lat, valid_site_lon, BLISCO_index = load_BLISCO_sites_indices(
        version                    = VERSION,
        type_Name                  = TYPENAME,
        evaluation_type            = evaluation_type,
        BLISCO_training_begin_date = str(startdate),
        BLISCO_training_end_date   = str(enddate),
        nchannel                   = NCHANNEL,
        description                = DESCRIPTION,
        width                      = WIDTH,
        height                     = HEIGHT,
        depth                      = DEPTH,
    )
    n_folds = len(BLISCO_index)
    print(f"  n_folds = {n_folds}")
    print(f"  BLISCO site-fold indices loaded: {time.time()-t0:.1f}s")

    # ----------------------------------------------------------------
    # Single date-range processing (startdate/enddate from argparse)
    # ----------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Date range: {startdate} - {enddate}")
    print(f"{'='*60}")

    pca_save_dir      = PCA_SAVE_DIR + f'time_{startdate}_{enddate}/'
    pca_matrices_file = os.path.join(
        pca_save_dir,
        f'pca_matrices_threshold_{int(PCA_threshold*100)}.npz'
    )

    # ── Load year's normalised input datasets for fold splitting ──────────
    print(f"[Step 1/2] Loading and normalising data ({startdate}-{enddate})...")
    t0 = time.time()
    (desired_ds,
     desired_true,
     desired_obs,
     desired_geo) = Init_CNN_Datasets.get_desired_range_inputdatasets(
        start_date=startdate, end_date=enddate
    )
    normalized_TrainingDatasets = Init_CNN_Datasets.normalize_trainingdatasets(
        desired_trainingdatasets=desired_ds
    )
    del desired_ds
    gc.collect()
    print(f"  Data loading & normalisation: {time.time()-t0:.1f}s")

    # ── Step 1: fit PCA (or load if already on disk) ──────────────────────
    t0 = time.time()
    if os.path.isfile(pca_matrices_file):
        print(f"[Step 1] PCA already exists - loading from {pca_save_dir}")
        pca_info, X_train_pca, scaler, skewed = load_pca_matrices(pca_save_dir)
        del desired_true, desired_obs, desired_geo
        gc.collect()
    else:
        print(f"[Step 1] Fitting PCA for {startdate}-{enddate}...")
        # Concatenate all sites into (N_total, 37, 3, 5, 5)
        (cctnd_X, _, _, _,
         _, _) = Init_CNN_Datasets.concatenate_trainingdatasets(
            desired_true_input                  = desired_true,
            desired_normalized_trainingdatasets = normalized_TrainingDatasets,
            desired_ground_observation_data     = desired_obs,
            desired_geophysical_species_data    = desired_geo,
        )
        del desired_true, desired_obs, desired_geo
        gc.collect()

        pca_info, X_train_pca, scaler, skewed = fit_and_save_pca(
            cctnd_X, save_dir=pca_save_dir
        )
        del cctnd_X
        gc.collect()
    print(f"  PCA fit/load: {time.time()-t0:.1f}s")

    # ── Step 1b: compute (or load) year-level covariance inverse ──────────
    year_cov_dir = os.path.join(MAHAL_OUTPUT_DIR, date_label)
    os.makedirs(year_cov_dir, exist_ok=True)
    year_cov_file = os.path.join(year_cov_dir, 'global_cov_inv.npz')
    if os.path.isfile(year_cov_file):
        print(f"[Step 1b] Loading year-level cov_inv from {year_cov_file}")
        cov_inv, _ = load_global_cov_inv(year_cov_dir)
    else:
        print(f"[Step 1b] Computing year-level cov_inv from all training data...")
        cov_inv, _ = compute_global_cov_inv(X_train_pca, year_cov_dir)
    del X_train_pca
    gc.collect()

    # ── Steps 2 & 3: iterate over folds ──────────────────────────────────
    print(f"\n[Steps 2-3] Processing {n_folds} folds for {startdate}-{enddate}...")
    fold_mahal   = []
    fold_obsPM   = []
    fold_finalPM = []
    fold_ids     = []
    fold_dates   = []
    fold_lat     = []
    fold_lon     = []

    for ifold in range(n_folds):
        t_fold = time.time()
        print(f"\n  -- Fold {ifold + 1}/{n_folds} --")

        # Step 2: extract test / train samples for this fold × year
        t0 = time.time()
        (test_obsPM,
         test_finalPM,
         test_input,
         train_input,
         test_dates,
         test_lat,
         test_lon) = find_corresponding_input_matrix(
            ifold,
            valid_site_lat,
            valid_site_lon,
            BLISCO_index,
            sites_lat_array,
            sites_lon_array,
            startdate,
            enddate,
            final_data_recording,
            obs_data_recording,
            sites_recording,
            dates_recording,
            normalized_TrainingDatasets,
        )

        if test_input.shape[0] == 0:
            print(f"    No test samples - skipping fold {ifold} ({startdate}-{enddate}).")
            continue

        print(f"    test_input  : {test_input.shape}")
        print(f"    train_input : {train_input.shape}")

        # Step 3a: project both sets into PC space (year-specific PCA)
        test_pca  = transform_to_pc_space(test_input,  pca_info, scaler, skewed)
        train_pca = transform_to_pc_space(train_input, pca_info, scaler, skewed)
        print(f"    test_pca    : {test_pca.shape}")
        print(f"    train_pca   : {train_pca.shape}")

        # Step 3b: FAISS index on fold's training PC data
        faiss_index, n_search_dims = build_faiss_index(train_pca, gpu_id=args.gpu_id)

        # Step 3c: nearest-neighbour search for every test sample
        neighbor_indices = find_neighbors(test_pca, faiss_index, n_search_dims,
                                          n_neighbors=args.n_neighbors)

        # Step 3d: Mahalanobis distances (year-level cov_inv)
        mahal_dist = compute_mahalanobis_distances(
            test_pca, train_pca, neighbor_indices, cov_inv
        )
        print(f"    mahal_dist  : {mahal_dist.shape}  "
              f"(min={mahal_dist.min():.3f}, max={mahal_dist.max():.3f})")

        fold_mahal.append(mahal_dist)
        fold_obsPM.append(test_obsPM)
        fold_finalPM.append(test_finalPM)
        fold_ids.append(np.full(mahal_dist.shape[0], ifold, dtype=np.int32))
        fold_dates.append(test_dates)
        fold_lat.append(test_lat)
        fold_lon.append(test_lon)

        del test_pca, train_pca, faiss_index, neighbor_indices, mahal_dist
        gc.collect()

    # ── aggregate all folds and save ──────────────────────────────────────
    if not fold_mahal:
        print(f"  No results collected for {startdate}-{enddate}.")
    else:
        all_mahal   = np.concatenate(fold_mahal)
        all_obsPM   = np.concatenate(fold_obsPM)
        all_finalPM = np.concatenate(fold_finalPM)
        all_fold_id = np.concatenate(fold_ids)
        all_dates   = np.concatenate(fold_dates)
        all_lat     = np.concatenate(fold_lat)
        all_lon     = np.concatenate(fold_lon)

        print(f"\n  radius={buffer_radius}km  {startdate}-{enddate} — total samples: {all_mahal.shape[0]:,}")

        # TODO: adjust out_dir path as needed
        # Layout: MAHAL_OUTPUT_DIR/radius_<R>/<startdate>_<enddate>/
        out_dir = os.path.join(MAHAL_OUTPUT_DIR, date_label, f'radius_{buffer_radius}')
        os.makedirs(out_dir, exist_ok=True)

        np.save(os.path.join(out_dir, 'mahal_dist.npy'), all_mahal)
        np.save(os.path.join(out_dir, 'obsPM.npy'),      all_obsPM)
        np.save(os.path.join(out_dir, 'finalPM.npy'),    all_finalPM)
        np.save(os.path.join(out_dir, 'fold_id.npy'),    all_fold_id)
        np.save(os.path.join(out_dir, 'dates.npy'),      all_dates)
        np.save(os.path.join(out_dir, 'lat.npy'),        all_lat)
        np.save(os.path.join(out_dir, 'lon.npy'),        all_lon)
        print(f"  Saved to {out_dir}/")

    del normalized_TrainingDatasets, fold_mahal, fold_obsPM, fold_finalPM, fold_ids, fold_dates, fold_lat, fold_lon
    gc.collect()

    print("\nDone.")


if __name__ == '__main__':
    main()
