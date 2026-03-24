
import numpy as np
import os
import time
import joblib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
from uncertainty_func.utils import *
from uncertainty_func.PCA_Analysis import transform_to_pc_space
# ================================================================
# STEP 1: Compute and save global covariance inverse
# ================================================================

def compute_global_cov_inv(X_train_pca, SAVE_DIR,lambda_reg=1e-6):
    """
    Compute the global inverse covariance matrix from ALL training
    data in PC space.
    
    This is computed ONCE and reused for all test points.
    Combined with local mean, gives a fast approximation to
    fully local Mahalanobis distance.
    
    Parameters
    ----------
    X_train_pca : np.ndarray, shape (N_train, n_components)
                  ALL training data in PC space
    lambda_reg  : float, regularization term (default 1e-6)
    
    Returns
    -------
    global_cov_inv : np.ndarray, shape (n_components, n_components)
    global_mu      : np.ndarray, shape (n_components,)
                     global mean — kept for reference/diagnostics
    """
    n_components = X_train_pca.shape[1]
    
    print(f"  Computing global covariance from "
          f"{X_train_pca.shape[0]:,} training samples...")
    
    # Global mean — center of entire training distribution
    # shape: (n_components,)
    global_mu = X_train_pca.mean(axis=0)
    
    # Global covariance — shape of entire training distribution
    # shape: (n_components, n_components)
    # Nearly diagonal since PCA components are orthogonal
    global_cov = np.cov(X_train_pca, rowvar=False)
    
    # Regularize to ensure invertibility
    global_cov_reg = global_cov + lambda_reg * np.eye(n_components)
    
    # Invert — done ONCE, reused for all test points
    global_cov_inv = np.linalg.inv(global_cov_reg)
    
    # Verify inversion accuracy
    error = np.max(
        np.abs(global_cov_reg @ global_cov_inv - np.eye(n_components))
    )
    print(f"  Covariance inversion error: {error:.2e}")
    print(f"  global_mu shape:      {global_mu.shape}")
    print(f"  global_cov_inv shape: {global_cov_inv.shape}")
    
    np.savez(
        f'{SAVE_DIR}/global_cov_inv.npz',
        global_cov_inv=global_cov_inv,
        global_mu=global_mu
    )
    print(f"  Saved: '{SAVE_DIR}/global_cov_inv.npz'")
    return global_cov_inv, global_mu

def load_global_cov_inv(save_dir):
    """
    Load precomputed global covariance inverse and mean.
    
    Parameters
    ----------
    save_dir : str, directory where 'global_cov_inv.npz' is saved
    
    Returns
    -------
    global_cov_inv : np.ndarray, shape (n_components, n_components)
    global_mu      : np.ndarray, shape (n_components,)
    """
    file_path = os.path.join(save_dir, 'global_cov_inv.npz')
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Global covariance inverse file not found: {file_path}")
    
    data = np.load(file_path)
    global_cov_inv = data['global_cov_inv']
    global_mu      = data['global_mu']
    
    print(f"  Loaded global covariance inverse from '{file_path}'")
    print(f"  global_mu shape:      {global_mu.shape}")
    print(f"  global_cov_inv shape: {global_cov_inv.shape}")
    
    return global_cov_inv, global_mu
# ================================================================
# STEP 2: BUILD FAISS INDEX
# ================================================================

def build_faiss_index(X_train_pca_year,
                      n_search_dims = None,
                      gpu_id        = 0):
    """
    Build FAISS index for one year's training data.
    Supports single GPU, multi-GPU, or CPU fallback.
    
    Parameters
    ----------
    X_train_pca_year : np.ndarray, shape (N_year, n_components)
    n_search_dims    : int or None
                       None → use all n_components
                       int  → use top k dims only
    gpu_id           : int, which GPU to use (default 0)
                       -1  → use all available GPUs
                       0,1,2... → use specific GPU
    
    Returns
    -------
    index         : FAISS index
    n_search_dims : int, actual dims used
    """
    try:
        import faiss
    except ImportError:
        raise ImportError("Install FAISS: pip install faiss-gpu "
                          "or pip install faiss-cpu")
    
    n_components  = X_train_pca_year.shape[1]
    n_search_dims = n_components if n_search_dims is None \
                    else min(n_search_dims, n_components)
    
    # Prepare data — float32 required by FAISS
    X_search = X_train_pca_year[:, :n_search_dims].astype(np.float32)
    N_train  = X_search.shape[0]
    
    print(f"  Building FAISS index: {N_train:,} vectors, "
          f"{n_search_dims} dims...")
    
    # Check GPU availability
    n_gpus_available = faiss.get_num_gpus()
    print(f"  GPUs available: {n_gpus_available}")
    
    if n_gpus_available == 0:
        # CPU fallback
        print("  No GPU found — using CPU FAISS")
        index = faiss.IndexFlatL2(n_search_dims)
        index.add(X_search)
        
    elif gpu_id == -1 and n_gpus_available > 1:
        # Use ALL available GPUs
        print(f"  Using ALL {n_gpus_available} GPUs")
        cpu_index = faiss.IndexFlatL2(n_search_dims)
        index     = faiss.index_cpu_to_all_gpus(cpu_index)
        index.add(X_search)
        
    else:
        # Use specific GPU
        actual_gpu = min(gpu_id, n_gpus_available - 1)
        print(f"  Using GPU {actual_gpu}")
        res       = faiss.StandardGpuResources()
        cpu_index = faiss.IndexFlatL2(n_search_dims)
        index     = faiss.index_cpu_to_gpu(res, actual_gpu, cpu_index)
        index.add(X_search)
    
    print(f"  Index built: {index.ntotal:,} vectors")
    
    return index, n_search_dims


# ================================================================
# STEP 3: FIND NEIGHBORS FOR ONE DAY
# ================================================================

def find_neighbors(X_pca,
                    faiss_index,
                    n_search_dims,
                    n_neighbors = 20):
    """
    Find nearest neighbors for all pixels in one day.
    Single FAISS search call for all 10M pixels.
    
    Parameters
    ----------
    X_pca         : np.ndarray, shape (N_pixels, n_components)
    faiss_index   : built FAISS index
    n_search_dims : int
    n_neighbors   : int
    
    Returns
    -------
    neighbor_indices : np.ndarray, shape (N_pixels, n_neighbors)
    """
    # Use same dims as index
    X_search = X_pca[:, :n_search_dims].astype(np.float32)
    
    find_neighbors_time = time.time()
    
    # Single call for ALL pixels — FAISS handles this efficiently
    _, neighbor_indices = faiss_index.search(X_search, k=n_neighbors)
    
    find_neighbors_time = time.time() - find_neighbors_time
    print(f"  FAISS search time: {find_neighbors_time:.2f} seconds")
    
    return neighbor_indices.astype(np.int64)



# ================================================================
# STEP 4: COMPUTE MAHALANOBIS 
# ================================================================

def compute_mahalanobis_distances(X_target_pca,
                                 X_train_pca,
                                 neighbor_indices,
                                 cov_inv,
                                 batch_size = 100_000):
    """
    Compute Mahalanobis distances for all pixels in one day.
    Pure numpy math — no neighbor search here.
    
    Parameters
    ----------
    X_target_pca        : np.ndarray, shape (N_pixels, n_components)
    X_train_pca        : np.ndarray, shape (N_year, n_components)
    neighbor_indices : np.ndarray, shape (N_pixels, n_neighbors)
    cov_inv          : np.ndarray, shape (n_components, n_components)
    batch_size       : int
    
    Returns
    -------
    dist_log : np.ndarray, shape (N_pixels,)
    """
    N_pixels  = X_target_pca.shape[0]
    n_batches = int(np.ceil(N_pixels / batch_size))
    dist_raw  = np.zeros(N_pixels, dtype=np.float32)
    
    for b in range(n_batches):
        start = b * batch_size
        end   = min(start + batch_size, N_pixels)
        
        # Get neighbors — array indexing only, no search
        # shape: (batch, n_neighbors, n_components)
        neighbors = X_train_pca[neighbor_indices[start:end]]
        
        # Local mean — shape: (batch, n_components)
        local_mu = neighbors.mean(axis=1)
        
        # Difference — shape: (batch, n_components)
        diff = X_target_pca[start:end] - local_mu
        
        # Mahalanobis — shape: (batch,)
        dist_raw[start:end] = np.sqrt(
            np.einsum('ij,jk,ik->i', diff, cov_inv, diff)
        )
    
    return np.log1p(dist_raw)

# ================================================================
# STEP 5: PROCESS ONE DAY (combined search + distance), this is for the map datasets
# ================================================================

def process_one_day(args):
    """
    Process one day completely:
        1. Find neighbors using FAISS
        2. Compute Mahalanobis distances
        3. Save result
    
    Designed to work with multiprocessing — takes single args tuple.
    
    Parameters
    ----------
    args : tuple of:
        day_path         : str, path to daily .npy file
        out_path         : str, path to save uncertainty map
        X_train_pca_year : np.ndarray, shape (N_year, n_components)
        cov_inv          : np.ndarray, shape (n_comp, n_comp)
        pca_info         : dict
        scaler           : StandardScaler
        skewed           : list of int
        n_neighbors      : int
        n_search_dims    : int
        batch_size       : int
        gpu_id           : int, which GPU for FAISS
                           use -1 for CPU (safer for multiprocessing)
    
    Returns
    -------
    out_path : str, path where result was saved
    elapsed  : float, processing time in seconds
    """
    (day_path, out_path, X_train_pca_year, cov_inv,
     pca_info, scaler, skewed, n_neighbors,
     n_search_dims, batch_size, gpu_id) = args
    
    t_start = time.time()
    
    # Skip if already processed
    if os.path.exists(out_path):
        return out_path, 0.0
    
    try:
        # Load and transform daily data to PC space
        X_day     = np.load(day_path)
        X_day_pca = transform_to_pc_space(
            X_day, pca_info, scaler, skewed
        )
        
        # Build FAISS index for this process
        # Note: for multiprocessing, each process builds its own index
        # For single-process with threading, share the index
        faiss_index, n_dims = build_faiss_index(
            X_train_pca_year,
            n_search_dims = n_search_dims,
            gpu_id        = gpu_id
        )
        
        # Find neighbors
        neighbor_indices = find_neighbors_one_day(
            X_day_pca     = X_day_pca,
                faiss_index   = faiss_index,
                n_search_dims = n_dims,
            n_neighbors   = n_neighbors
        )
        
        # Compute distances
        dist_log = compute_mahalanobis_distances(
            X_target_pca        = X_day_pca,
            X_train_pca = X_train_pca_year,
            neighbor_indices = neighbor_indices,
            cov_inv          = cov_inv,
            batch_size       = batch_size
        )
        
        # Save result
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.save(out_path, dist_log)
        
        elapsed = time.time() - t_start
        return out_path, elapsed
        
    except Exception as e:
        print(f"  ERROR processing {day_path}: {e}")
        return out_path, -1.0


if __name__ == '__main__':
    SAVE_DIR = Mahalanobis_Distances_save_dir + "/time_range_{}-{}/".format(start_date, end_date)
    os.makedirs(SAVE_DIR, exist_ok=True)
