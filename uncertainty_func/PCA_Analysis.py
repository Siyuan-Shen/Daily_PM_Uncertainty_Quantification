
# ================================================================
# COMPLETE PCA PIPELINE FOR PM2.5 UNCERTAINTY ESTIMATION
# ================================================================
# Data shape: (N, 37, 3, 5, 5)
#              N  = number of samples
#              37 = number of input channels
#              3  = time window (3 days)
#              5  = spatial window width
#              5  = spatial window height
#
# Pipeline steps:
#   Step 0: prepare_pca_input()    collapse (N,37,3,5,5) → (N,222)
#   Step 1: check_skewness()       identify skewed channels
#   Step 2: log_transform()        normalize skewed distributions
#   Step 3: fit_and_save_pca()     fit PCA on training data, save matrices
#   Step 4: load_pca_matrices()    load saved matrices for production
#   Step 5: transform_to_pc_space() project any dataset into PC space
#   Step 6: compute_local_mahalanobis() compute uncertainty distances
# ================================================================

import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KDTree
from uncertainty_func.data_func import CNNInputDatasets, CNN3DInputDatasets
from uncertainty_func.utils import *

N_CHANNELS = len(total_channel_names)   # 37
N_BLOCKS   = 6
N_FLAT     = N_CHANNELS * N_BLOCKS      # 222
# ================================================================
# STEP 0: PREPARE PCA INPUT (updated for 37 channels)
# ================================================================


def prepare_pca_input(X,original_channel_names=total_channel_names):
    """
    Collapse (N, 37, 3, 5, 5) into (N, 222) for PCA.
    
    Parameters
    ----------
    X : np.ndarray, shape (N, 37, 3, 5, 5)
    
    Returns
    -------
    X_flat : np.ndarray, shape (N, 222)
    """
    PCA_CHANNEL_NAMES = []
    for ch in original_channel_names:
        PCA_CHANNEL_NAMES.extend([
            f"{ch}_t_mid", f"{ch}_t_mean", f"{ch}_t_std",
            f"{ch}_sm_mean", f"{ch}_sm_std", f"{ch}_het"
        ])
    # Spatial summaries
    X_center       = X[:, :, :, 2, 2]       # (N, 37, 3) center pixel
    X_spatial_mean = X.mean(axis=(3, 4))     # (N, 37, 3) regional mean
    X_spatial_std  = X.std(axis=(3, 4))      # (N, 37, 3) spatial heterogeneity
    
    # Temporal summaries
    X_t_mid  = X_center[:, :, 2]            # (N, 37) target day (the last day of the 3-day window)
    X_t_mean = X_center.mean(axis=2)        # (N, 37) 3-day mean
    X_t_std  = X_center.std(axis=2)         # (N, 37) 3-day variability
    X_sm_mean = X_spatial_mean.mean(axis=2) # (N, 37) regional 3-day mean
    X_sm_std  = X_spatial_mean.std(axis=2)  # (N, 37) regional 3-day std
    X_het     = X_spatial_std[:, :, 2]      # (N, 37) spatial heterogeneity
    
    # Concatenate all blocks → (N, 222)
    X_flat = np.concatenate([
        X_t_mid,    # block 0: local, target day
        X_t_mean,   # block 1: local, 3-day mean
        X_t_std,    # block 2: local, 3-day std
        X_sm_mean,  # block 3: regional, 3-day mean
        X_sm_std,   # block 4: regional, 3-day std
        X_het,      # block 5: spatial heterogeneity
    ], axis=1)

    assert X_flat.shape[1] == N_FLAT, \
        f"Expected {N_FLAT} features, got {X_flat.shape[1]}"
    
    return X_flat, PCA_CHANNEL_NAMES


# ================================================================
# STEP 1: CHECK SKEWNESS
# ================================================================

def check_skewness(X_flat, n_channels=N_CHANNELS, threshold=2.0):
    """
    Identify channels with highly skewed distributions that need
    log-transformation before PCA.

    Skewness interpretation:
        |skewness| < 1   → approximately symmetric, OK for PCA
        1 < |skewness| < 2 → moderately skewed, borderline
        |skewness| > 2   → highly skewed, log-transform needed

    Typical skewed variables in PM2.5 datasets:
        AOD          → extreme values during wildfires
        Emissions    → urban hotspots vs. rural background
        Road density → near zero for most pixels, high in cities
        Precipitation→ mostly zero, extreme during storms

    Parameters
    ----------
    X_flat     : np.ndarray, shape (N, 222)
    n_channels : int, number of original channels (default 37)
    threshold  : float, skewness threshold to flag (default 2.0)

    Returns
    -------
    skewed_channels : list of int, indices of skewed channels in X_flat
    """

    block_names = [
        'center_mid',    # block 0
        'center_tmean',  # block 1
        'center_tstd',   # block 2
        'spatial_mean',  # block 3
        'spatial_std',   # block 4
        'spatial_het',   # block 5
    ]

    print(f"Checking skewness (threshold = {threshold})...\n")
    print(f"  {'Channel':<30} {'Block':<15} {'Var':>5} "
          f"{'Skewness':>10} {'Kurtosis':>10}")
    print("  " + "-" * 73)

    skewed_channels = []

    for ch in range(X_flat.shape[1]):

        # Compute skewness and kurtosis for this channel
        skew = stats.skew(X_flat[:, ch])
        kurt = stats.kurtosis(X_flat[:, ch])

        # Identify which block and variable this channel belongs to
        block_idx  = ch // n_channels
        var_idx    = ch % n_channels
        block_name = block_names[block_idx]

        # Flag highly skewed channels
        if abs(skew) > threshold:
            channel_name = f"{block_name}_var{var_idx}"
            print(f"  {channel_name:<30} {block_name:<15} {var_idx:>5} "
                  f"{skew:>10.3f} {kurt:>10.3f}")
            skewed_channels.append(ch)

    print("  " + "-" * 73)
    print(f"\n  Total flagged: {len(skewed_channels)} "
          f"out of {X_flat.shape[1]} channels")
    print(f"  Flagged indices: {skewed_channels}")

    return skewed_channels

# ================================================================
# STEP 2: LOG TRANSFORM
# ================================================================

def log_transform(X_flat, skewed_channels):
    """
    Apply log1p transformation to skewed channels.

    Why log1p instead of log:
        log(0)   = -inf → breaks for zero values
        log1p(x) = log(1+x)
        log1p(0) = 0    → safe for zero values

    Why shift negative values:
        log1p requires x >= 0
        If a channel has negative values, shift by minimum first

    Parameters
    ----------
    X_flat          : np.ndarray, shape (N, 222)
    skewed_channels : list of int, from check_skewness()

    Returns
    -------
    X_transformed : np.ndarray, shape (N, 222)
                    log1p applied to skewed channels only
                    other channels unchanged
    """

    # Copy to avoid modifying original data
    X_transformed = X_flat.copy()

    print(f"Applying log1p to {len(skewed_channels)} skewed channels...\n")
    print(f"  {'Ch':>4} {'Min_before':>12} {'Max_before':>12} "
          f"{'Min_after':>12} {'Max_after':>12} {'Shifted':>8}")
    print("  " + "-" * 65)

    for ch in skewed_channels:

        min_val = X_flat[:, ch].min()
        max_val = X_flat[:, ch].max()

        if min_val < 0:
            # Shift to make all values non-negative, then apply log1p
            X_transformed[:, ch] = np.log1p(X_flat[:, ch] - min_val)
            shifted = True
        else:
            # Directly apply log1p
            X_transformed[:, ch] = np.log1p(X_flat[:, ch])
            shifted = False

        min_after = X_transformed[:, ch].min()
        max_after = X_transformed[:, ch].max()

        print(f"  {ch:>4} {min_val:>12.4f} {max_val:>12.4f} "
              f"{min_after:>12.4f} {max_after:>12.4f} {str(shifted):>8}")

    print("  " + "-" * 65)
    print("Log transform complete.\n")

    return X_transformed

# ================================================================
# STEP 3: FIT PCA AND SAVE
# ================================================================

def fit_and_save_pca(X_train,
                     variance_threshold = PCA_threshold,
                     save_dir           = None):
    """
    Fit PCA on all training data and save all matrices needed
    for future transformation and Mahalanobis distance computation.

    What gets saved:
        scaler.pkl          → StandardScaler fitted on training data
        skewed_channels.npy → list of skewed channel indices
        pca_matrices.npz    → all PCA matrices (see below)
        X_train_pca.npy     → training data in PC space
                              needed as reference for local Mahalanobis

    Contents of pca_matrices.npz:
        components     (n_components, 222) PC coefficient matrix
                       each row = one PC's coefficients
                       how to combine 222 variables into each PC
        train_mean     (222,) mean of training data in scaled space
                       MUST subtract before projecting new data
        variance       (n_components,) variance explained per PC
        variance_ratio (n_components,) variance ratio per PC
        n_components   int, number of PCs kept
        n_variables    int = 222

    Parameters
    ----------
    X_train            : np.ndarray, shape (N_train, 37, 3, 5, 5)
    variance_threshold : float, cumulative variance threshold (default 0.95)
    save_dir           : str, where to save all files

    Returns
    -------
    pca_info    : dict with all saved matrices
    X_train_pca : np.ndarray, shape (N_train, n_components)
    scaler      : fitted StandardScaler
    skewed      : list of int, skewed channel indices
    """
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 60)
    print("FITTING PCA PIPELINE ON TRAINING DATA")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 0: Prepare input
    # ------------------------------------------------------------------
    print("\n[Step 0] Preparing PCA input...")
    print(f"  Raw input shape: {X_train.shape}")
    X_flat,PCA_CHANNEL_NAMES = prepare_pca_input(X_train, original_channel_names=total_channel_names)
    print(f"  Flat shape:      {X_flat.shape}")

    # ------------------------------------------------------------------
    # Step 1: Check skewness
    # ------------------------------------------------------------------
    print("\n[Step 1] Checking skewness...")
    skewed = check_skewness(X_flat)

    # ------------------------------------------------------------------
    # Step 2: Log transform
    # ------------------------------------------------------------------
    print("\n[Step 2] Applying log transform...")
    X_log = log_transform(X_flat, skewed)

    # ------------------------------------------------------------------
    # Step 3a: Fit StandardScaler on training data
    # ------------------------------------------------------------------
    print("[Step 3a] Fitting StandardScaler...")
    # Training data — FIT the scaler (learn mean and std)
    # then TRANSFORM (apply scaling)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)   # (N_train, 222)

    # Sanity check
    print(f"  Mean after scaling (should be ~0): "
          f"{X_scaled.mean():.6f}")
    print(f"  Std  after scaling (should be ~1): "
          f"{X_scaled.std():.6f}")

    # Save scaler and skewed channels
    joblib.dump(scaler, f'{save_dir}/scaler.pkl')
    np.save(f'{save_dir}/skewed_channels.npy', skewed)
    print(f"  Saved: '{save_dir}/scaler.pkl'")
    print(f"  Saved: '{save_dir}/skewed_channels.npy'")

    # ------------------------------------------------------------------
    # Step 3b: Fit full PCA for diagnostics
    # ------------------------------------------------------------------
    print("\n[Step 3b] Fitting full PCA for diagnostics...")
    pca_full = PCA()
    pca_full.fit(X_scaled)

    # Cumulative variance explained
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)

    # Report variance thresholds
    print(f"\n  {'Threshold':>10} {'N_components':>14}")
    print("  " + "-" * 26)
    for threshold in [0.80, 0.90, 0.95, 0.99]:
        n = np.argmax(cumvar >= threshold) + 1
        print(f"  {threshold*100:.0f}%{' ':>9} {n:>14}")

    # Diagnostic plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Scree plot — individual variance per PC
    axes[0].bar(range(1, 31),
                pca_full.explained_variance_ratio_[:30],
                color='steelblue', alpha=0.7)
    axes[0].set_xlabel('Principal Component')
    axes[0].set_ylabel('Variance Explained')
    axes[0].set_title('Scree Plot (first 30 PCs)')
    axes[0].grid(True, alpha=0.3)

    # Cumulative variance plot — helps choose n_components
    axes[1].plot(range(1, len(cumvar)+1), cumvar,
                 'b-', linewidth=2)
    for threshold, color in [(0.80, 'g'), (0.90, 'orange'),
                              (0.95, 'r'), (0.99, 'purple')]:
        n = np.argmax(cumvar >= threshold) + 1
        axes[1].axhline(threshold, color=color, linestyle='--',
                        label=f'{threshold*100:.0f}%: {n} PCs')
        axes[1].axvline(n, color=color, linestyle=':', alpha=0.5)
    axes[1].set_xlabel('Number of Components')
    axes[1].set_ylabel('Cumulative Variance Explained')
    axes[1].set_title('Cumulative Variance Explained')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/variance_explained.png',
                dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n  Saved: '{save_dir}/variance_explained.png'")

    # ------------------------------------------------------------------
    # Step 3c: Fit final PCA with chosen n_components
    # ------------------------------------------------------------------
    n_components = int(np.argmax(cumvar >= variance_threshold) + 1)
    print(f"\n[Step 3c] Fitting final PCA with {n_components} components "
          f"({variance_threshold*100:.0f}% variance threshold)...")

    pca         = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_scaled)
    # X_train_pca shape: (N_train, n_components)
    # Each column = one PC variable for all training samples
    # Each row    = one training sample in PC space 

    print(f"  Input shape:  {X_scaled.shape}")
    print(f"  Output shape: {X_train_pca.shape}")

    # ------------------------------------------------------------------
    # Step 3d: Verify manual transform matches sklearn
    # ------------------------------------------------------------------
    print("\n[Step 3d] Verifying manual transform...")
    n_check   = min(1000, X_scaled.shape[0])
    X_manual  = ((X_scaled[:n_check] - pca.mean_)
                 @ pca.components_.T)
    X_sklearn = pca.transform(X_scaled[:n_check])
    max_diff  = np.max(np.abs(X_manual - X_sklearn))
    print(f"  Max diff manual vs sklearn: {max_diff:.2e}")
    if max_diff < 1e-4:
        print(f"  Verification PASSED (max_diff={max_diff:.2e} < 1e-4)")
    elif max_diff < 1e-2:
        print(f"  WARNING: max_diff={max_diff:.2e} is larger than expected")
        print(f"  but still acceptable — proceeding...")
    else:
        raise AssertionError(
            f"Manual transform mismatch is too large: {max_diff:.2e}\n"
            f"This suggests a real problem with components or mean"
        )

    # ------------------------------------------------------------------
    # Step 3e: Save all PCA matrices
    # ------------------------------------------------------------------
    print(f"\n[Step 3e] Saving PCA matrices...")
    np.savez(
        f'{save_dir}/pca_matrices_threshold_{int(variance_threshold*100)}.npz',

        # Transformation matrices — needed to project new data
        # X_pca = (X_scaled - train_mean) @ components.T
        components     = pca.components_,              # (n_components, 222)
        train_mean     = pca.mean_,                    # (222,)

        # Variance information — for diagnostics
        variance       = pca.explained_variance_,      # (n_components,)
        variance_ratio = pca.explained_variance_ratio_, # (n_components,)

        # Metadata
        n_components   = n_components,
        n_variables    = N_FLAT                        # 222
    )

    # Save training data in PC space
    # This is the REFERENCE SET for local Mahalanobis neighbor search
    np.save(f'{save_dir}/X_train_pca.npy', X_train_pca)

    # ------------------------------------------------------------------
    # Print final summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"ALL FILES SAVED TO '{save_dir}/':")
    print(f"{'='*60}")
    print(f"  {'File':<30} {'Shape':<25} Purpose")
    print(f"  {'-'*70}")
    print(f"  {'scaler.pkl':<30} {'sklearn object':<25} "
          f"Scale new data")
    print(f"  {'skewed_channels.npy':<30} "
          f"{str(np.array(skewed).shape):<25} "
          f"Log transform indices")
    print(f"  {'pca_matrices_threshold_{int(variance_threshold*100)}.npz':<30}")
    print(f"    {'components':<28} "
          f"{str(pca.components_.shape):<25} "
          f"PC coefficient matrix")
    print(f"    {'train_mean':<28} "
          f"{str(pca.mean_.shape):<25} "
          f"Training mean for centering")
    print(f"    {'variance':<28} "
          f"{str(pca.explained_variance_.shape):<25} "
          f"Variance per PC")
    print(f"    {'variance_ratio':<28} "
          f"{str(pca.explained_variance_ratio_.shape):<25} "
          f"Variance ratio per PC")
    print(f"  {'X_train_pca.npy':<30} "
          f"{str(X_train_pca.shape):<25} "
          f"Training data in PC space")

    pca_info = {
        'components'    : pca.components_,
        'train_mean'    : pca.mean_,
        'variance'      : pca.explained_variance_,
        'variance_ratio': pca.explained_variance_ratio_,
        'n_components'  : n_components,
        'n_variables'   : N_FLAT,
    }

    return pca_info, X_train_pca, scaler, skewed, PCA_CHANNEL_NAMES

# ================================================================
# STEP 4: LOAD SAVED MATRICES
# ================================================================

def load_pca_matrices(save_dir=None):
    """
    Load all saved PCA matrices and related objects from disk.
    Call this at the start of every production run.

    Parameters
    ----------
    save_dir : str

    Returns
    -------
    pca_info    : dict with transformation matrices
    X_train_pca : np.ndarray, shape (N_train, n_components)
                  training data in PC space
                  used as reference for local Mahalanobis
    scaler      : fitted StandardScaler from training
    skewed      : list of int, skewed channel indices
    """
    print(f"Loading PCA pipeline from '{save_dir}/'...")

    # Load PCA matrices
    data = np.load(f'{save_dir}/pca_matrices_threshold_{int(PCA_threshold*100)}.npz')
    pca_info = {
        'components'    : data['components'],      # (n_components, 222)
        'train_mean'    : data['train_mean'],      # (222,)
        'variance'      : data['variance'],        # (n_components,)
        'variance_ratio': data['variance_ratio'],  # (n_components,)
        'n_components'  : int(data['n_components']),
        'n_variables'   : int(data['n_variables']),
    }

    # Load training data in PC space
    X_train_pca = np.load(f'{save_dir}/X_train_pca.npy')

    # Load scaler and skewed channels
    scaler = joblib.load(f'{save_dir}/scaler.pkl')
    skewed = np.load(
        f'{save_dir}/skewed_channels.npy',
        allow_pickle=True
    ).tolist()

    print(f"  n_components:   {pca_info['n_components']}")
    print(f"  n_variables:    {pca_info['n_variables']}")
    print(f"  components:     {pca_info['components'].shape}")
    print(f"  X_train_pca:    {X_train_pca.shape}")
    print(f"  skewed channels:{skewed}")

    return pca_info, X_train_pca, scaler, skewed



# ================================================================
# STEP 5: TRANSFORM ANY DATASET TO PC SPACE
# ================================================================

def transform_to_pc_space(X, pca_info, scaler, skewed):
    """
    Transform any dataset into PC space using saved matrices.
    Pure numpy — no sklearn needed except for scaler.transform().

    The transformation:
        X_flat     = prepare_pca_input(X)
        X_log      = log_transform(X_flat, skewed)
        X_scaled   = scaler.transform(X_log)        ← uses training stats
        X_centered = X_scaled - train_mean
        X_pca      = X_centered @ components.T

    NEVER use scaler.fit_transform() here — only scaler.transform()
    NEVER refit PCA here — only use saved components and train_mean

    Parameters
    ----------
    X        : np.ndarray, shape (N, 37, 3, 5, 5)
               Any dataset — training, validation, test, or daily
    pca_info : dict from load_pca_matrices()
    scaler   : fitted StandardScaler from training
    skewed   : list of int from training

    Returns
    -------
    X_pca : np.ndarray, shape (N, n_components)
            Data in PC space — same coordinate system as training
    """
    print(f"Transforming to PC space...")
    print(f"  Input shape: {X.shape}")

    # Step 0: Prepare input
    X_flat, _ = prepare_pca_input(X)         # (N, 222)

    # Step 2: Log transform — same channels as training
    X_log  = log_transform(X_flat, skewed)   # (N, 222)

    # Step 3: Scale — use TRAINING scaler, never refit
    X_scaled = scaler.transform(X_log)       # (N, 222)

    # Step 5: Project onto PC axes using saved matrices
    # Subtract training mean first (same centering as during training)
    X_centered = X_scaled - pca_info['train_mean']     # (N, 222)

    # Project onto PC axes
    # components shape:   (n_components, 222)
    # components.T shape: (222, n_components)
    # X_pca shape:        (N, n_components)
    X_pca = X_centered @ pca_info['components'].T

    print(f"  Output shape: {X_pca.shape}")

    return X_pca


if __name__ == '__main__':
    import gc
    Init_CNN_Datasets = CNN3DInputDatasets(species=species, total_channel_names=total_channel_names,
                                          bias=True, normalize_bias=False, normalize_species=False,
                                          absolute_species=False, datapoints_threshold=0)
    total_sites_number = Init_CNN_Datasets.total_sites_number
    true_input_mean, true_input_std = Init_CNN_Datasets.true_input_mean, Init_CNN_Datasets.true_input_std
    TrainingDatasets_mean, TrainingDatasets_std = Init_CNN_Datasets.TrainingDatasets_mean, Init_CNN_Datasets.TrainingDatasets_std
    depth, width, height = Init_CNN_Datasets.depth, Init_CNN_Datasets.width, Init_CNN_Datasets.height
    sites_lat, sites_lon = Init_CNN_Datasets.sites_lat, Init_CNN_Datasets.sites_lon

    startdate = 20190101
    enddate   = 20231231
    SAVE_DIR  = PCA_SAVE_DIR + f'time_{startdate}_{enddate}/'

    desired_trainingdatasets, desired_true_input, desired_ground_observation_data, desired_geophysical_species_data = \
        Init_CNN_Datasets.get_desired_range_inputdatasets(start_date=startdate, end_date=enddate)
    print('2...', 'Desired Training Datasets: ', desired_trainingdatasets.keys())
    normalized_TrainingDatasets = Init_CNN_Datasets.normalize_trainingdatasets(
        desired_trainingdatasets=desired_trainingdatasets)
    del desired_trainingdatasets
    gc.collect()
    print('3...')
    cctnd_trainingdatasets, cctnd_true_input, cctnd_ground_observation_data, \
        cctnd_geophysical_species_data, cctnd_sites_index, cctnd_dates = \
        Init_CNN_Datasets.concatenate_trainingdatasets(
            desired_true_input=desired_true_input,
            desired_normalized_trainingdatasets=normalized_TrainingDatasets,
            desired_ground_observation_data=desired_ground_observation_data,
            desired_geophysical_species_data=desired_geophysical_species_data)

    pca_info, X_train_pca, scaler, skewed, _ = fit_and_save_pca(
        cctnd_trainingdatasets, save_dir=SAVE_DIR)
