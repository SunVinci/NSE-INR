"""
Null-space t-SNE Visualization for Multi-Decoder INR
====================================================

Extract features from the k-space null-space (undersampled regions) of a trained
multi-decoder INR model and visualize them using t-SNE.

Logic:
1. Load a trained multi-decoder model
2. Identify sampled vs. unsampled k-space regions
3. Extract INR predictions at null-space locations
4. Use t-SNE to reduce dimensionality to 2D
5. Visualize with decoder head coloring
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
from sklearn.manifold import TSNE
from tqdm import tqdm
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.hash_inr_mri import HashINR_MRI, ProgressiveHashINR_MRI, create_image_coordinate_grid
from quick_test_inr import load_or_generate_data

# ============================================================================
# CONFIGURATION
# ============================================================================

# Data parameters
CHOSEN_PATIENT = 'P01'
SUB_SPOKES_PER_FRAME = 64
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Model parameters (must match training configuration)
L = 12
F = 4
LOG2T = 21
N_MIN = 4
B = 1.6
N_HIDDEN_LAYERS = 2
N_HIDDEN_FEATURES = 128
OUTPUT_SCALE = 1.0
N_DECODERS = 4  # Must be > 1 for null-space analysis

# t-SNE parameters
N_NULLSPACE_SAMPLES = 5000  # Number of null-space points to sample
TSNE_PERPLEXITY = 30
TSNE_RANDOM_SEED = 42

# Output
OUTPUT_DIR = Path(__file__).parent / 'nullspace_tsne_results'
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# STEP 1: Load or train model
# ============================================================================

def load_trained_model(model_path=None):
    """
    Load a pre-trained model or train a quick one.

    Returns:
        model: Trained multi-decoder INR model
        data: Dict with gt_images, kspace_coords, etc.
    """
    print("="*80)
    print("Loading data and model...")
    print("="*80)

    # Load data
    data = load_or_generate_data(CHOSEN_PATIENT, SUB_SPOKES_PER_FRAME)

    if data is None:
        raise ValueError(f"Failed to load data for {CHOSEN_PATIENT}")

    n_frames = data['n_frames']
    image_size = data['image_size']

    # Create model
    print(f"\nCreating multi-decoder INR model (n_decoders={N_DECODERS})...")
    model = HashINR_MRI(
        L=L, F=F, log2T=LOG2T, N_min=N_MIN, b=B,
        n_hidden_layers=N_HIDDEN_LAYERS,
        n_hidden_features=N_HIDDEN_FEATURES,
        n_decoders=N_DECODERS,
        n_frames=n_frames,
        output_scale=OUTPUT_SCALE
    ).to(DEVICE)

    if model_path and Path(model_path).exists():
        print(f"Loading pre-trained weights from {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    else:
        print("⚠️  No pre-trained model found. Using randomly initialized weights.")
        print("   For meaningful results, train a model first or provide model_path.")

    model.eval()
    print(f"✓ Model loaded with {model.get_parameters_count()} parameters")

    return model, data


# ============================================================================
# STEP 2: Identify null-space (unsampled k-space regions)
# ============================================================================

def create_full_kspace_grid(image_size, n_frames):
    """
    Create a full k-space grid for all frames.

    Returns:
        kspace_grid: (n_frames * kH * kW, 3) array with [frame, kx, ky] coordinates
    """
    H, W = image_size

    # Create k-space frequency grid
    kx = np.fft.fftfreq(H, d=1.0)  # Normalized frequencies [-0.5, 0.5]
    ky = np.fft.fftfreq(W, d=1.0)

    # Create meshgrid
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing='ij')

    # Flatten and replicate for all frames
    kspace_coords_list = []
    for t in range(n_frames):
        frame_coords = np.stack([
            np.full_like(kx_grid.ravel(), t),  # frame index
            kx_grid.ravel(),  # kx
            ky_grid.ravel()   # ky
        ], axis=1)
        kspace_coords_list.append(frame_coords)

    kspace_grid = np.concatenate(kspace_coords_list, axis=0)
    return kspace_grid


def identify_nullspace(sampled_coords, full_grid, image_size, n_frames):
    """
    Identify null-space (unsampled) k-space points.

    Args:
        sampled_coords: (N_sampled, 2) array of sampled [kx, ky] normalized to [-0.5, 0.5]
        full_grid: (N_total, 3) array of full k-space [frame, kx, ky]
        image_size: (H, W) tuple
        n_frames: Number of temporal frames

    Returns:
        nullspace_mask: Boolean mask for null-space points in full_grid
        nullspace_coords: Coordinates of null-space points
    """
    print("\nIdentifying null-space (unsampled k-space regions)...")

    H, W = image_size

    # Convert sampled coordinates to grid indices
    # sampled_coords is in range [-0.5, 0.5], need to map to [0, H-1] or [0, W-1]
    sampled_kx_idx = np.round((sampled_coords[:, 0] + 0.5) * H).astype(int) % H
    sampled_ky_idx = np.round((sampled_coords[:, 1] + 0.5) * W).astype(int) % W

    # Create a mask for the full k-space grid
    sampled_mask = np.zeros((n_frames, H, W), dtype=bool)

    # Mark sampled points (assume uniform across frames for radial sampling)
    for kx_idx, ky_idx in zip(sampled_kx_idx, sampled_ky_idx):
        sampled_mask[:, kx_idx, ky_idx] = True

    # Flatten the mask
    sampled_mask_flat = sampled_mask.ravel()

    # Null-space is the complement
    nullspace_mask = ~sampled_mask_flat
    nullspace_coords = full_grid[nullspace_mask]

    n_sampled = sampled_mask_flat.sum()
    n_nullspace = nullspace_mask.sum()
    n_total = len(sampled_mask_flat)

    print(f"  Total k-space points: {n_total:,}")
    print(f"  Sampled points: {n_sampled:,} ({100*n_sampled/n_total:.1f}%)")
    print(f"  Null-space points: {n_nullspace:,} ({100*n_nullspace/n_total:.1f}%)")

    return nullspace_mask, nullspace_coords


# ============================================================================
# STEP 3: Extract INR predictions at null-space locations
# ============================================================================

def kspace_to_image_coords(kspace_coords, image_size):
    """
    Convert k-space coordinates to image-space coordinates for INR input.

    For null-space visualization, we want to see what the INR predicts
    at image locations corresponding to those k-space frequencies.

    Args:
        kspace_coords: (N, 3) array [frame, kx, ky]
        image_size: (H, W) tuple

    Returns:
        image_coords: (N, 3) tensor [x, y, t] normalized to [-1, 1]
    """
    H, W = image_size

    # Extract frame indices and k-space coordinates
    frame_idx = kspace_coords[:, 0]  # (N,)
    kx = kspace_coords[:, 1]  # (N,) in [-0.5, 0.5]
    ky = kspace_coords[:, 2]  # (N,) in [-0.5, 0.5]

    # Map k-space to image-space grid indices
    # For simplicity, use spatial frequencies as proxy for image locations
    x_idx = ((kx + 0.5) * H).astype(int) % H
    y_idx = ((ky + 0.5) * W).astype(int) % W

    # Normalize to [-1, 1] for INR input
    x_norm = 2 * x_idx / (H - 1) - 1
    y_norm = 2 * y_idx / (W - 1) - 1
    t_norm = 2 * frame_idx / (len(np.unique(frame_idx)) - 1) - 1

    # Stack into (N, 3) coordinate array
    image_coords = np.stack([x_norm, y_norm, t_norm], axis=1)

    return torch.from_numpy(image_coords).float()


def extract_nullspace_features(model, nullspace_coords, image_size, n_samples=5000):
    """
    Extract multi-decoder predictions at null-space locations.

    Args:
        model: Trained multi-decoder INR
        nullspace_coords: (N_null, 3) array of null-space [frame, kx, ky]
        image_size: (H, W) tuple
        n_samples: Number of points to sample from null-space

    Returns:
        features: (n_samples, n_decoders * 2) array of decoder outputs
        sampled_coords: (n_samples, 3) coordinates of sampled points
    """
    print(f"\nExtracting null-space features...")
    print(f"  Sampling {n_samples} points from {len(nullspace_coords):,} null-space points")

    # Sample random subset
    if len(nullspace_coords) > n_samples:
        sample_idx = np.random.choice(len(nullspace_coords), n_samples, replace=False)
        sampled_nullspace = nullspace_coords[sample_idx]
    else:
        sampled_nullspace = nullspace_coords
        n_samples = len(nullspace_coords)

    # Convert to image coordinates for INR
    image_coords = kspace_to_image_coords(sampled_nullspace, image_size).to(DEVICE)

    # Forward pass through model
    print(f"  Running forward pass through {model.n_decoders} decoder heads...")
    with torch.no_grad():
        decoder_outputs = model(image_coords).float()  # (n_decoders, n_samples, 2)

    # Reshape to (n_samples, n_decoders * 2) for t-SNE
    n_decoders = decoder_outputs.shape[0]
    features = decoder_outputs.permute(1, 0, 2).reshape(n_samples, n_decoders * 2)
    features = features.cpu().numpy()

    print(f"  ✓ Extracted features shape: {features.shape}")

    return features, sampled_nullspace


# ============================================================================
# STEP 4: t-SNE dimensionality reduction
# ============================================================================

def compute_tsne(features, perplexity=30, random_seed=42):
    """
    Apply t-SNE to reduce features to 2D.

    Args:
        features: (N, D) array of high-dimensional features
        perplexity: t-SNE perplexity parameter
        random_seed: Random seed for reproducibility

    Returns:
        embedded: (N, 2) array of 2D coordinates
    """
    print(f"\nApplying t-SNE dimensionality reduction...")
    print(f"  Input dimension: {features.shape[1]}")
    print(f"  Perplexity: {perplexity}")
    print(f"  Random seed: {random_seed}")

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_seed,
        n_iter=1000,
        verbose=1
    )

    embedded = tsne.fit_transform(features)

    print(f"  ✓ t-SNE complete. Output shape: {embedded.shape}")

    return embedded


# ============================================================================
# STEP 5: Visualization
# ============================================================================

def plot_nullspace_tsne(embedded, n_decoders, output_path):
    """
    Plot t-SNE visualization colored by decoder head diversity.

    Args:
        embedded: (N, 2) array of t-SNE coordinates
        n_decoders: Number of decoder heads
        output_path: Path to save figure
    """
    print(f"\nCreating t-SNE visualization...")

    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)

    # Use a distinct colormap
    colors = plt.cm.Set2(np.linspace(0, 1, n_decoders))

    # For multi-decoder, we can color by which decoder is "dominant"
    # Since we don't have per-point decoder labels, just use a single color
    # or compute decoder variance as a proxy

    scatter = ax.scatter(
        embedded[:, 0],
        embedded[:, 1],
        c='#3498DB',
        s=10,
        alpha=0.6,
        edgecolors='none'
    )

    ax.set_title(
        f't-SNE Visualization of Null-space Features\n'
        f'{CHOSEN_PATIENT} | {SUB_SPOKES_PER_FRAME} spokes/frame | {n_decoders} decoder heads',
        fontsize=14,
        fontweight='bold',
        pad=15
    )
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"  ✓ Saved visualization to {output_path}")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main(model_path=None):
    """
    Main pipeline for null-space t-SNE visualization.

    Args:
        model_path: Optional path to pre-trained model weights
    """
    print("\n" + "="*80)
    print("  Null-space t-SNE Visualization Pipeline")
    print("="*80)
    print(f"  Patient: {CHOSEN_PATIENT}")
    print(f"  Undersampling: {SUB_SPOKES_PER_FRAME} spokes/frame")
    print(f"  Decoder heads: {N_DECODERS}")
    print(f"  Device: {DEVICE}")
    print("="*80 + "\n")

    # Step 1: Load model and data
    model, data = load_trained_model(model_path)

    image_size = data['image_size']
    n_frames = data['n_frames']
    kspace_coords_sampled = data['kspace_coords']  # (N_sampled, 2)

    # Step 2: Create full k-space grid
    full_kspace_grid = create_full_kspace_grid(image_size, n_frames)

    # Step 3: Identify null-space
    nullspace_mask, nullspace_coords = identify_nullspace(
        kspace_coords_sampled, full_kspace_grid, image_size, n_frames
    )

    # Step 4: Extract features from null-space
    features, sampled_coords = extract_nullspace_features(
        model, nullspace_coords, image_size, n_samples=N_NULLSPACE_SAMPLES
    )

    # Step 5: Apply t-SNE
    embedded = compute_tsne(features, perplexity=TSNE_PERPLEXITY, random_seed=TSNE_RANDOM_SEED)

    # Step 6: Visualize
    output_path = OUTPUT_DIR / f'nullspace_tsne_{CHOSEN_PATIENT}_{SUB_SPOKES_PER_FRAME}spf.png'
    plot_nullspace_tsne(embedded, N_DECODERS, output_path)

    # Save results
    results_path = OUTPUT_DIR / f'nullspace_tsne_{CHOSEN_PATIENT}_{SUB_SPOKES_PER_FRAME}spf.npz'
    np.savez(
        results_path,
        embedded=embedded,
        features=features,
        nullspace_coords=sampled_coords,
        config={
            'patient': CHOSEN_PATIENT,
            'sub_spokes_per_frame': SUB_SPOKES_PER_FRAME,
            'n_decoders': N_DECODERS,
            'tsne_perplexity': TSNE_PERPLEXITY,
            'tsne_seed': TSNE_RANDOM_SEED
        }
    )
    print(f"\n✓ Results saved to {results_path}")

    print("\n" + "="*80)
    print("  Pipeline complete!")
    print("="*80)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate null-space t-SNE visualization')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to pre-trained model weights (.pth file)')
    args = parser.parse_args()

    main(model_path=args.model)
