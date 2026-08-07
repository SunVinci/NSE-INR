"""
Image Quality Metrics for MRI Reconstruction
Includes PSNR, SSIM, NMSE, and other evaluation metrics
"""

import numpy as np
from typing import Tuple, Optional

# Try to import LPIPS (optional dependency)
try:
    import torch
    import lpips
    LPIPS_AVAILABLE = True
    # Initialize LPIPS model (will be loaded on first use)
    _lpips_model = None
except ImportError:
    LPIPS_AVAILABLE = False


def calculate_psnr(gt: np.ndarray, pred: np.ndarray, data_range: Optional[float] = None) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR)

    Args:
        gt: Ground truth image
        pred: Predicted/reconstructed image
        data_range: Data range of the images. If None, uses max(gt) - min(gt)

    Returns:
        PSNR value in dB
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {pred.shape}")

    # Calculate MSE
    mse = np.mean((gt - pred) ** 2)

    if mse == 0:
        return float('inf')

    # Determine data range
    if data_range is None:
        data_range = np.max(gt) - np.min(gt)
        # Safety check: prevent division by zero for constant images
        if data_range == 0:
            data_range = 1.0

    # Calculate PSNR
    psnr = 20 * np.log10(data_range / np.sqrt(mse))

    return float(psnr)


def calculate_ssim(gt: np.ndarray, pred: np.ndarray,
                   data_range: Optional[float] = None,
                   win_size: int = 7,
                   K1: float = 0.01,
                   K2: float = 0.03) -> float:
    """
    Calculate Structural Similarity Index (SSIM)

    Args:
        gt: Ground truth image (2D or 3D)
        pred: Predicted/reconstructed image
        data_range: Data range of the images. If None, uses max(gt) - min(gt)
        win_size: Window size for local statistics (default: 7)
        K1: Constant for stability (default: 0.01)
        K2: Constant for stability (default: 0.03)

    Returns:
        SSIM value (between -1 and 1, typically 0 to 1)
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {pred.shape}")

    # Determine data range
    if data_range is None:
        data_range = np.max(gt) - np.min(gt)
        # Safety check: prevent division by zero for constant images
        if data_range == 0:
            data_range = 1.0

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    # Handle 3D images by computing SSIM for each slice
    if gt.ndim == 3:
        ssim_values = []
        for i in range(gt.shape[2]):
            ssim_slice = _ssim_2d(gt[:, :, i], pred[:, :, i], C1, C2, win_size)
            ssim_values.append(ssim_slice)
        return float(np.mean(ssim_values))
    elif gt.ndim == 2:
        return float(_ssim_2d(gt, pred, C1, C2, win_size))
    else:
        raise ValueError(f"Unsupported number of dimensions: {gt.ndim}")


def _ssim_2d(gt: np.ndarray, pred: np.ndarray, C1: float, C2: float, win_size: int) -> float:
    """
    Calculate SSIM for 2D images using sliding window

    Args:
        gt: Ground truth 2D image
        pred: Predicted 2D image
        C1: Stability constant 1
        C2: Stability constant 2
        win_size: Window size

    Returns:
        SSIM value
    """
    # Use uniform window
    window = np.ones((win_size, win_size)) / (win_size ** 2)

    # Compute local means
    mu1 = _convolve2d(gt, window)
    mu2 = _convolve2d(pred, window)

    # Compute local variances and covariance
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _convolve2d(gt ** 2, window) - mu1_sq
    sigma2_sq = _convolve2d(pred ** 2, window) - mu2_sq
    sigma12 = _convolve2d(gt * pred, window) - mu1_mu2

    # Compute SSIM
    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator

    return np.mean(ssim_map)


def _convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Simple 2D convolution using numpy

    Args:
        image: Input image
        kernel: Convolution kernel

    Returns:
        Convolved image
    """
    from scipy.ndimage import convolve
    return convolve(image, kernel, mode='reflect')


def calculate_nmse(gt: np.ndarray, pred: np.ndarray) -> float:
    """
    Calculate Normalized Mean Squared Error (NMSE)

    Args:
        gt: Ground truth image
        pred: Predicted/reconstructed image

    Returns:
        NMSE value
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {pred.shape}")

    mse = np.mean((gt - pred) ** 2)
    norm = np.mean(gt ** 2)

    if norm == 0:
        return float('inf')

    nmse = mse / norm
    return float(nmse)


def calculate_mae(gt: np.ndarray, pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error (MAE)

    Args:
        gt: Ground truth image
        pred: Predicted/reconstructed image

    Returns:
        MAE value
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {pred.shape}")

    mae = np.mean(np.abs(gt - pred))
    return float(mae)


def calculate_fsim(gt: np.ndarray, pred: np.ndarray, eps: float = 1e-8) -> float:
    """
    Calculate approximate Feature Similarity Index (FSIM)

    This is a lightweight approximation that combines gradient-magnitude
    similarity with local-energy weighting, matching the backup implementation.

    Args:
        gt: Ground truth image (2D or 3D)
        pred: Predicted/reconstructed image
        eps: Small constant to avoid division by zero

    Returns:
        FSIM value (between 0 and 1)
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {pred.shape}")

    # Handle 3D images by computing FSIM for each slice
    if gt.ndim == 3:
        fsim_values = []
        for i in range(gt.shape[2]):
            fsim_slice = _fsim_2d(gt[:, :, i], pred[:, :, i], eps)
            fsim_values.append(fsim_slice)
        return float(np.mean(fsim_values))
    elif gt.ndim == 2:
        return float(_fsim_2d(gt, pred, eps))
    else:
        raise ValueError(f"Unsupported number of dimensions: {gt.ndim}")


def calculate_temporal_fsim(gt: np.ndarray, pred: np.ndarray, eps: float = 1e-8,
                           center_line_only: bool = False) -> float:
    """
    Calculate Temporal Feature Similarity Index (Temporal FSIM)

    Computes FSIM in the temporal dimension by treating time as a spatial dimension.
    For cardiac MRI, this measures how well temporal features (motion patterns) are preserved.

    Args:
        gt: Ground truth image (H, W, T) - time in last dimension
        pred: Predicted/reconstructed image (H, W, T)
        eps: Small constant to avoid division by zero
        center_line_only: If True, only compute FSIM for the center horizontal line (much faster)

    Returns:
        Temporal FSIM value (between 0 and 1)
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {pred.shape}")

    if gt.ndim != 3:
        raise ValueError(f"Expected 3D tensor (H, W, T), got shape {gt.shape}")

    H, W, T = gt.shape

    # Compute FSIM for each spatial location across time
    # Treat each (H, W) location as a 1D temporal signal
    temporal_fsim_values = []

    # Determine which rows to process
    if center_line_only:
        # Only process the center horizontal line
        h_indices = [H // 2]
    else:
        # Process all rows
        h_indices = range(H)

    for h in h_indices:
        for w in range(W):
            # Extract temporal profiles at this spatial location
            gt_temporal = gt[h, w, :]      # (T,)
            pred_temporal = pred[h, w, :]  # (T,)

            # Compute temporal gradient (finite difference)
            gt_grad = np.abs(np.diff(gt_temporal))
            pred_grad = np.abs(np.diff(pred_temporal))

            # Temporal gradient similarity
            T1 = 0.01 * (np.mean(gt_grad) + np.mean(pred_grad) + eps)
            num = 2.0 * gt_grad * pred_grad + T1
            den = gt_grad**2 + pred_grad**2 + T1
            S_g = num / (den + eps)

            # Local temporal energy (second derivative)
            gt_laplace = np.abs(np.diff(gt_temporal, n=2))
            pred_laplace = np.abs(np.diff(pred_temporal, n=2))
            local_energy = (gt_laplace + pred_laplace) / 2.0

            # Weighted average
            w_sum = np.sum(local_energy) + eps
            if w_sum > eps:
                fsim_temporal = np.sum(S_g[:-1] * local_energy) / w_sum
            else:
                fsim_temporal = np.mean(S_g)

            temporal_fsim_values.append(fsim_temporal)

    # Average across all spatial locations
    temporal_fsim = float(np.mean(temporal_fsim_values))

    # Clamp to [0, 1]
    temporal_fsim = max(0.0, min(1.0, temporal_fsim))
    return temporal_fsim


def calculate_lpips(gt: np.ndarray, pred: np.ndarray, net: str = 'alex') -> float:
    """
    Calculate LPIPS (Learned Perceptual Image Patch Similarity)

    LPIPS measures perceptual similarity using deep features from pretrained networks.
    Lower values indicate better perceptual quality (0 = identical, higher = more different).

    This metric is particularly useful when PSNR/SSIM are high but visual quality is poor,
    as it better correlates with human perception.

    Args:
        gt: Ground truth image (2D or 3D: H, W, T)
        pred: Predicted/reconstructed image
        net: Network to use ('alex', 'vgg', 'squeeze'). Default: 'alex' (fastest)

    Returns:
        LPIPS value (lower is better, typically 0-1)
    """
    if not LPIPS_AVAILABLE:
        raise ImportError("LPIPS requires 'lpips' package. Install with: pip install lpips")

    global _lpips_model

    # Initialize LPIPS model on first use
    if _lpips_model is None:
        _lpips_model = lpips.LPIPS(net=net, verbose=False)
        if torch.cuda.is_available():
            _lpips_model = _lpips_model.cuda()

    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape} vs pred {gt.shape}")

    # Normalize to [0, 1] range
    gt_norm = (gt - gt.min()) / (gt.max() - gt.min() + 1e-8)
    pred_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

    # Handle 3D images by computing LPIPS for each slice
    if gt.ndim == 3:
        lpips_values = []
        for i in range(gt.shape[2]):
            lpips_slice = _lpips_2d(gt_norm[:, :, i], pred_norm[:, :, i], _lpips_model)
            lpips_values.append(lpips_slice)
        return float(np.mean(lpips_values))
    elif gt.ndim == 2:
        return float(_lpips_2d(gt_norm, pred_norm, _lpips_model))
    else:
        raise ValueError(f"Unsupported number of dimensions: {gt.ndim}")


def _lpips_2d(gt: np.ndarray, pred: np.ndarray, model) -> float:
    """
    Calculate LPIPS for 2D images

    Args:
        gt: Ground truth 2D image (normalized to [0, 1])
        pred: Predicted 2D image (normalized to [0, 1])
        model: LPIPS model instance

    Returns:
        LPIPS value
    """
    # Convert to torch tensors: (1, 1, H, W) for grayscale
    # LPIPS expects (N, C, H, W) format with values in [-1, 1]
    gt_tensor = torch.from_numpy(gt).float().unsqueeze(0).unsqueeze(0)
    pred_tensor = torch.from_numpy(pred).float().unsqueeze(0).unsqueeze(0)

    # Normalize to [-1, 1] range (LPIPS expects this)
    gt_tensor = gt_tensor * 2.0 - 1.0
    pred_tensor = pred_tensor * 2.0 - 1.0

    # Replicate grayscale to 3 channels (LPIPS expects RGB)
    gt_tensor = gt_tensor.repeat(1, 3, 1, 1)
    pred_tensor = pred_tensor.repeat(1, 3, 1, 1)

    if torch.cuda.is_available():
        gt_tensor = gt_tensor.cuda()
        pred_tensor = pred_tensor.cuda()

    with torch.no_grad():
        lpips_value = model(gt_tensor, pred_tensor)

    return float(lpips_value.item())


def _fsim_2d(gt: np.ndarray, pred: np.ndarray, eps: float = 1e-8) -> float:
    """
    Calculate FSIM for 2D images (matching backup implementation)

    Steps:
    - Compute gradient magnitude maps (Sobel) for both images
    - Compute local energy map using magnitude of Laplacian
    - Compute per-pixel similarity of gradient magnitudes
    - Weight similarity map by normalized local energy and average

    Args:
        gt: Ground truth 2D image
        pred: Predicted 2D image
        eps: Small constant to avoid division by zero

    Returns:
        FSIM value
    """
    from scipy import ndimage as ndi

    A = np.asarray(gt, dtype=np.float64)
    B = np.asarray(pred, dtype=np.float64)

    # Gradient magnitude (Sobel)
    gxA = ndi.sobel(A, axis=0)
    gyA = ndi.sobel(A, axis=1)
    gmA = np.hypot(gxA, gyA)

    gxB = ndi.sobel(B, axis=0)
    gyB = ndi.sobel(B, axis=1)
    gmB = np.hypot(gxB, gyB)

    # Local energy proxy: magnitude of Laplacian (higher at salient features)
    lapA = np.abs(ndi.laplace(A))
    lapB = np.abs(ndi.laplace(B))
    local_energy = (lapA + lapB) / 2.0

    # Similarity of gradient magnitude (per-pixel)
    T1 = 0.01 * (np.mean(gmA) + np.mean(gmB) + eps)
    num = 2.0 * gmA * gmB + T1
    den = gmA**2 + gmB**2 + T1
    S_g = num / (den + eps)

    # Normalize local energy to use as weights
    w = local_energy
    w_sum = np.sum(w) + eps
    fsim_map = S_g * w
    fsim = float(np.sum(fsim_map) / w_sum)

    # Clamp to [0, 1]
    fsim = max(0.0, min(1.0, fsim))
    return fsim


def calculate_all_metrics(gt: np.ndarray, pred: np.ndarray,
                         data_range: Optional[float] = None,
                         include_lpips: bool = True,
                         temporal_fsim_center_line_only: bool = True) -> dict:
    """
    Calculate all image quality metrics

    Args:
        gt: Ground truth image
        pred: Predicted/reconstructed image
        data_range: Data range of the images. If None, uses max(gt) - min(gt)
        include_lpips: Whether to include LPIPS metric (requires lpips package)
        temporal_fsim_center_line_only: If True, compute temporal FSIM only on center line (faster)

    Returns:
        Dictionary containing all metrics
    """
    if data_range is None:
        data_range = np.max(gt) - np.min(gt)
        # Safety check: prevent division by zero for constant images
        if data_range == 0:
            data_range = 1.0

    metrics = {
        'psnr': calculate_psnr(gt, pred, data_range),
        'ssim': calculate_ssim(gt, pred, data_range),
    }

    # Add temporal FSIM if input is 3D (H, W, T)
    if gt.ndim == 3:
        metrics['temporal_fsim'] = calculate_temporal_fsim(gt, pred, center_line_only=temporal_fsim_center_line_only)

    # Add LPIPS if requested and available
    if include_lpips:
        if LPIPS_AVAILABLE:
            try:
                metrics['lpips'] = calculate_lpips(gt, pred)
            except Exception as e:
                print(f"Warning: Failed to calculate LPIPS: {e}")
        else:
            print("Warning: LPIPS requested but not available. Install with: pip install lpips")

    return metrics


def calculate_pcc(error: np.ndarray, uncertainty: np.ndarray) -> float:
    """
    Calculate Pearson Correlation Coefficient (PCC) between error and uncertainty

    PCC measures the linear correlation between reconstruction error and predicted uncertainty.
    A well-calibrated uncertainty estimator should have high positive correlation.

    Args:
        error: Absolute reconstruction error |GT - Pred| (same shape as images)
        uncertainty: Predicted uncertainty map (same shape as images)

    Returns:
        PCC value (range: -1 to 1, higher is better)
        - 1: Perfect positive correlation (ideal)
        - 0: No correlation
        - -1: Perfect negative correlation (worst)
    """
    if error.shape != uncertainty.shape:
        raise ValueError(f"Shape mismatch: error {error.shape} vs uncertainty {uncertainty.shape}")

    # Flatten to 1D arrays
    error_flat = error.flatten()
    uncertainty_flat = uncertainty.flatten()

    # Calculate Pearson correlation
    pcc = np.corrcoef(error_flat, uncertainty_flat)[0, 1]

    # Handle NaN (can occur if one array is constant)
    if np.isnan(pcc):
        return 0.0

    return float(pcc)


def calculate_nll(error: np.ndarray, uncertainty: np.ndarray, eps: float = 1e-8) -> float:
    """
    Calculate Negative Log-Likelihood (NLL) assuming Gaussian distribution

    NLL measures how well the uncertainty estimates match the actual errors,
    assuming errors follow a Gaussian distribution with variance = uncertainty^2.

    Args:
        error: Absolute reconstruction error |GT - Pred| (same shape as images)
        uncertainty: Predicted uncertainty (standard deviation) map (same shape as images)
        eps: Small constant to avoid division by zero

    Returns:
        NLL value (lower is better)
        - Lower values indicate better calibrated uncertainty
        - Typical range: -5 to 5 (after normalization)
    """
    if error.shape != uncertainty.shape:
        raise ValueError(f"Shape mismatch: error {error.shape} vs uncertainty {uncertainty.shape}")

    # Ensure uncertainty is positive
    uncertainty = np.abs(uncertainty) + eps

    # Normalize uncertainty to match error scale (calibration)
    # This makes NLL scale-invariant
    error_std = np.std(error)
    uncertainty_mean = np.mean(uncertainty)
    if uncertainty_mean > eps:
        uncertainty = uncertainty * (error_std / uncertainty_mean)

    # Gaussian NLL: 0.5 * log(2π * σ²) + (error² / (2σ²))
    # Simplified: 0.5 * log(σ²) + (error² / (2σ²)) + constant
    variance = uncertainty ** 2
    nll = 0.5 * np.log(variance + eps) + (error ** 2) / (2 * variance + eps)

    # Average over all pixels
    nll_mean = float(np.mean(nll))

    return nll_mean


def calculate_ji_st(error: np.ndarray, uncertainty: np.ndarray,
                    error_threshold_percentile: float = 75.0,
                    uncertainty_threshold_percentile: float = 75.0) -> float:
    """
    Calculate Jaccard Index - Spatio-Temporal (JI-ST)

    JI-ST measures the overlap between high-error regions and high-uncertainty regions.
    It's the intersection-over-union of the top percentile error and uncertainty regions.

    Args:
        error: Absolute reconstruction error |GT - Pred| (same shape as images)
        uncertainty: Predicted uncertainty map (same shape as images)
        error_threshold_percentile: Percentile for defining high-error regions (default: 75)
        uncertainty_threshold_percentile: Percentile for defining high-uncertainty regions (default: 75)

    Returns:
        JI-ST value (range: 0 to 1, higher is better)
        - 1: Perfect overlap between high-error and high-uncertainty regions
        - 0: No overlap
    """
    if error.shape != uncertainty.shape:
        raise ValueError(f"Shape mismatch: error {error.shape} vs uncertainty {uncertainty.shape}")

    # Calculate thresholds
    error_threshold = np.percentile(error, error_threshold_percentile)
    uncertainty_threshold = np.percentile(uncertainty, uncertainty_threshold_percentile)

    # Create binary masks for high-error and high-uncertainty regions
    high_error_mask = error >= error_threshold
    high_uncertainty_mask = uncertainty >= uncertainty_threshold

    # Calculate intersection and union
    intersection = np.sum(high_error_mask & high_uncertainty_mask)
    union = np.sum(high_error_mask | high_uncertainty_mask)

    # Calculate Jaccard Index
    if union == 0:
        return 0.0

    ji_st = float(intersection / union)

    return ji_st


def _apply_temperature(samples: np.ndarray, T: float) -> np.ndarray:
    """
    Apply temperature scaling to a set of decoder samples.

    Each pixel's distribution is scaled around its median by factor T:
        scaled_sample = median + T * (sample - median)

    T > 1 widens the interval (increases AC), T < 1 narrows it.
    T = 1 leaves samples unchanged.

    Args:
        samples: shape (N, H, W, T_frames)
        T: temperature scalar > 0

    Returns:
        scaled samples of same shape
    """
    median = np.median(samples, axis=0, keepdims=True)  # (1, H, W, T_frames)
    return median + T * (samples - median)


def find_optimal_temperature(gt: np.ndarray, decoder_images_list: list,
                             n_levels: int = 50,
                             T_min: float = 1.0,
                             T_max: float = 200.0,
                             n_search: int = 100) -> float:
    """
    Grid search for the temperature T that minimises ECE.

    Vectorized implementation: precomputes quantile half-widths once,
    then for each T candidate only does a single broadcast comparison.
    Reduces cost from O(n_search * n_levels * percentile) to
    O(n_levels * percentile + n_search * n_levels * HWT).

    Since AC < TC (intervals too narrow), optimal T > 1.
    Searches over a log-uniform grid in [T_min, T_max].

    Args:
        gt: Ground truth image (H, W, T_frames)
        decoder_images_list: List of N arrays (H, W, T_frames)
        n_levels: Number of coverage levels for ECE (default: 50)
        T_min: Lower bound of search range (default: 1.0)
        T_max: Upper bound of search range (default: 200.0)
        n_search: Number of candidate temperatures (default: 100)

    Returns:
        Optimal temperature T* that minimises ECE
    """
    samples  = np.stack([np.abs(img) for img in decoder_images_list], axis=0)  # (N, H, W, F)
    gt_mag   = np.abs(gt)                                                        # (H, W, F)
    p_levels = np.linspace(1.0 / n_levels, 1.0, n_levels)                       # (n_levels,)

    # --- Pre-compute quantities that don't depend on T ---
    median = np.median(samples, axis=0)          # (H, W, F)
    gt_dist = np.abs(gt_mag - median)            # (H, W, F)  distance from GT to median

    # Half-widths of the [50-p*50, 50+p*50] interval at T=1
    # shape: (n_levels, H, W, F)
    half_widths = np.stack([
        np.percentile(samples, 50.0 + p * 50.0, axis=0) - median
        for p in p_levels
    ], axis=0)
    # Clamp to >= 0 (rounding artifacts)
    half_widths = np.maximum(half_widths, 0.0)

    # --- Vectorised search over T ---
    # For temperature T: scaled interval half-width = T * half_width
    # GT is covered iff gt_dist <= T * half_width
    T_candidates = np.logspace(np.log10(T_min), np.log10(T_max), n_search)
    best_T, best_ece = 1.0, float('inf')

    for T in T_candidates:
        # covered[l] = fraction of pixels where GT falls inside level-l interval
        # Broadcasting: (n_levels, H, W, F) vs (H, W, F) -> (n_levels, H, W, F)
        covered = gt_dist[np.newaxis] <= T * half_widths        # (n_levels, H, W, F) bool
        ac = covered.mean(axis=(1, 2, 3))                       # (n_levels,)
        ece = float(np.mean(np.abs(ac - p_levels)))
        if ece < best_ece:
            best_ece = ece
            best_T   = float(T)

    return best_T


def calculate_ece(gt: np.ndarray, decoder_images_list: list,
                  n_levels: int = 50,
                  temperature: float = 1.0) -> float:
    """
    Calculate Expected Calibration Error (ECE) following the standard definition:

        ECE = (1/|P|) * sum_{p in P} |AC(p) - p|

    where P is a set of target coverages evenly spaced in [0, 1], and AC(p) is the
    achieved coverage -- the fraction of pixels whose ground-truth value falls inside
    the [50-p/2, 50+p/2] percentile interval of the N decoder predictions at that pixel.

    Optionally applies temperature scaling before computing quantile intervals:
        scaled_sample = median + T * (sample - median)
    Use find_optimal_temperature() to find the T that minimises ECE.

    Args:
        gt: Ground truth image, shape (H, W, T)
        decoder_images_list: List of N arrays each with shape (H, W, T),
                             one per decoder head. The magnitude (abs) is taken
                             internally so complex arrays are accepted.
        n_levels: Number of evenly-spaced target-coverage levels in (0, 1)
                  (default: 50, giving P = {0.02, 0.04, ..., 1.0})
        temperature: Temperature scalar for scaling intervals (default: 1.0 = no scaling).
                     T > 1 widens intervals (increases AC), T < 1 narrows them.

    Returns:
        ECE value (lower is better, >= 0)
    """
    samples = np.stack([np.abs(img) for img in decoder_images_list], axis=0)  # (N, H, W, T)
    gt_mag  = np.abs(gt)                                                        # (H, W, T)

    if temperature != 1.0:
        samples = _apply_temperature(samples, temperature)

    p_levels = np.linspace(1.0 / n_levels, 1.0, n_levels)

    ece = 0.0
    for p in p_levels:
        lo_q = 50.0 - p * 50.0
        hi_q = 50.0 + p * 50.0
        lo = np.percentile(samples, lo_q, axis=0)
        hi = np.percentile(samples, hi_q, axis=0)
        covered = (gt_mag >= lo) & (gt_mag <= hi)
        ac = float(np.mean(covered))
        ece += abs(ac - p)

    ece /= n_levels
    return float(ece)


def calculate_ece_curve(gt: np.ndarray, decoder_images_list: list,
                        n_levels: int = 50,
                        temperature: float = 1.0) -> tuple:
    """
    Same as calculate_ece but also returns the full (tc, ac) arrays for
    plotting the reliability curve (AC vs TC).

    Args:
        temperature: Temperature scalar (default 1.0). Pass the value from
                     find_optimal_temperature() to plot the calibrated curve.

    Returns:
        ece: scalar ECE value
        tc:  array of target coverages, shape (n_levels,)
        ac:  array of achieved coverages, shape (n_levels,)
    """
    samples = np.stack([np.abs(img) for img in decoder_images_list], axis=0)
    gt_mag  = np.abs(gt)

    if temperature != 1.0:
        samples = _apply_temperature(samples, temperature)

    p_levels = np.linspace(1.0 / n_levels, 1.0, n_levels)
    ac_values = []

    for p in p_levels:
        lo_q = 50.0 - p * 50.0
        hi_q = 50.0 + p * 50.0
        lo = np.percentile(samples, lo_q, axis=0)
        hi = np.percentile(samples, hi_q, axis=0)
        covered = (gt_mag >= lo) & (gt_mag <= hi)
        ac_values.append(float(np.mean(covered)))

    ac = np.array(ac_values)
    ece = float(np.mean(np.abs(ac - p_levels)))
    return ece, p_levels, ac


def calculate_uncertainty_metrics(gt: np.ndarray, pred: np.ndarray,
                                  uncertainty: np.ndarray,
                                  decoder_images_list: list = None) -> dict:
    """
    Calculate uncertainty calibration metrics.

    For ECE, automatically finds the optimal temperature T* via grid search
    and reports both the raw ECE (T=1) and the calibrated ECE (T=T*).

    Args:
        gt: Ground truth image (H, W, T)
        pred: Ensemble/mean reconstruction (H, W, T)
        uncertainty: Per-pixel std across decoder heads (H, W, T)
        decoder_images_list: List of N arrays (H, W, T), one per decoder head.
                             Required for ECE; if None, ECE is skipped.

    Returns:
        Dictionary containing:
        - nll:             Negative Log-Likelihood (lower is better)
        - ece_raw:         ECE without temperature scaling (T=1)
        - ece_calibrated:  ECE after optimal temperature scaling
        - temperature:     Optimal temperature T* found by grid search
    """
    if gt.shape != pred.shape or gt.shape != uncertainty.shape:
        raise ValueError(f"Shape mismatch: gt {gt.shape}, pred {pred.shape}, uncertainty {uncertainty.shape}")

    error = np.abs(gt - pred)

    metrics = {
        'nll': calculate_nll(error, uncertainty),
    }

    if decoder_images_list is not None and len(decoder_images_list) > 1:
        # Raw ECE (no scaling)
        metrics['ece_raw'] = calculate_ece(gt, decoder_images_list, temperature=1.0)

        # Find optimal temperature and compute calibrated ECE
        T_opt = find_optimal_temperature(gt, decoder_images_list)
        metrics['temperature']    = T_opt
        metrics['ece_calibrated'] = calculate_ece(gt, decoder_images_list, temperature=T_opt)

    return metrics


def print_metrics(metrics: dict, prefix: str = ""):
    """
    Print metrics in a formatted way

    Args:
        metrics: Dictionary of metrics
        prefix: Optional prefix for the output
    """
    if prefix:
        print(f"\n{prefix}")
    print(f"  PSNR: {metrics['psnr']:.2f} dB")
    print(f"  SSIM: {metrics['ssim']:.4f}")
    if 'temporal_fsim' in metrics:
        print(f"  Temporal FSIM: {metrics['temporal_fsim']:.4f}")
    if 'lpips' in metrics:
        print(f"  LPIPS: {metrics['lpips']:.4f} (lower is better)")

    # Print uncertainty metrics if available
    if 'nll' in metrics:
        print(f"  NLL: {metrics['nll']:.4f} (lower is better)")
    if 'ece' in metrics:
        print(f"  ECE: {metrics['ece']:.4f} (lower is better)")
