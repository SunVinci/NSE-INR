"""
Multi-Head MCD Experiment
==========================
Train a multi-head INR (shared hash grid + N independent dropout MLP heads).
At inference, keep Dropout active and perform T stochastic forward passes
per head, giving N*T samples total for uncertainty estimation.

Two configurations are tested back-to-back:
  - N_DECODERS = 2, MCD_PASSES = [4, 20]
  - N_DECODERS = 4, MCD_PASSES = [4, 20]

Results saved to:
  mcd_experiment/results/mh_mcd_N{N}_T{T}/

Outputs per run:
  - GT / mean / error / uncertainty frame panels
  - Temporal mean panel
  - x-t profiles
  - Reliability curve (calibrated, AC vs TC)
  - NLL and ECE metrics printed to console
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import gc
from pathlib import Path
from tqdm import tqdm
from scipy.stats import spearmanr

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.hash_inr_mri_multihead_mcd import HashINR_MRI_MultiHeadMCD
from models.nufft_operator import RadialNUFFTOperator
from models.loss_functions import CombinedLoss
from dataset.harvard.harvard_dataset import get_db_config
from dataset.harvard.harvard_preprocess_numpy import acquisition_from_harvard_data
from utils.image_processing import BeforeLinRegNormalizer, Flipper
from utils.metrics import (
    calculate_all_metrics,
    calculate_uncertainty_metrics,
    calculate_ece_curve,
)
from config.patient_config import correctFlip, PATIENTS_HEART_LOCATION
from models.hash_inr_mri import create_image_coordinate_grid

# ============================================================================
# CONFIGURATION
# ============================================================================

CHOSEN_PATIENT       = 'P01'
SUB_SPOKES_PER_FRAME = 64

N_EPOCHS             = 750
LEARNING_RATE        = 0.00898

# Hash encoding
L       = 12
F       = 4
LOG2T   = 21
N_MIN   = 4
B       = 1.6

# MLP
N_HIDDEN_LAYERS   = 2
N_HIDDEN_FEATURES = 128
OUTPUT_SCALE      = 1.0
DROPOUT_RATE      = 0.1

# Loss weights
TV_WEIGHT        = 0.00355
TEMPORAL_WEIGHT  = 0.1
LOW_RANK_WEIGHT  = 4.346e-4
DIVERSITY_WEIGHT = 1e-5
DIVERSITY_TYPE   = 'variance'
EPSILON          = 1e-5
HUBER_DELTA      = 4.755

# LR scheduler
USE_SCHEDULER           = True
SCHEDULER_ETA_MIN_RATIO = 0.356

# Curriculum
ENABLE_CURRICULUM            = True
CURRICULUM_STABILIZATION_END = 30
CURRICULUM_TRANSITION_END    = 60
CURRICULUM_SCHEDULE          = 'cosine'
CURRICULUM_MIN_LEVELS        = 4

DEVICE = 'cuda'

# Experiments: list of (n_decoders, mcd_passes_list)
EXPERIMENTS = [
    (2,  [4, 5, 6, 8, 10, 16, 20]),
    (4,  [4, 5, 6, 8, 10, 16, 20]),
]

RESULTS_ROOT = Path(__file__).parent / 'results'


# ============================================================================
# DATA LOADING
# ============================================================================

def _load_data():
    cache_dir  = _PROJECT_ROOT / 'cache'
    cache_file = cache_dir / f'{CHOSEN_PATIENT}_{SUB_SPOKES_PER_FRAME}spf_data.npz'

    if cache_file.exists():
        print(f'✓ Loading cached data from {cache_file}')
        data = np.load(cache_file, allow_pickle=True)
        return {
            'gt_images':     data['gt_images'],
            'grasp_images':  data['grasp_images'],
            'coil_sens':     data['coil_sens'],
            'kspace_data':   data['kspace_data'],
            'kspace_coords': data['kspace_coords'],
            'angles':        data['angles'],
            'image_size':    tuple(data['image_size']),
            'n_frames':      int(data['n_frames']),
        }

    print('Cache not found — generating data from Harvard dataset...')
    db_config  = get_db_config()
    patient_db = db_config[CHOSEN_PATIENT]
    return acquisition_from_harvard_data(
        patient_db, sub_spokes_per_frame=SUB_SPOKES_PER_FRAME)


def _free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


# ============================================================================
# TRAINING
# ============================================================================

def train_multihead_mcd(data, n_decoders):
    """Train HashINR_MRI_MultiHeadMCD with `n_decoders` heads."""
    coil_sens_np  = data['coil_sens']
    kspace_data   = data['kspace_data']
    kspace_coords = data['kspace_coords']
    angles        = data['angles']
    image_size    = data['image_size']
    n_frames      = data['n_frames']

    C = coil_sens_np.shape[0]
    T = n_frames
    S = kspace_data.shape[2]
    R = kspace_data.shape[3]
    samples_per_frame = S * R

    print(f'\n{"="*70}')
    print(f'  Training Multi-Head MCD  N={n_decoders} heads')
    print(f'  Patient: {CHOSEN_PATIENT}  {SUB_SPOKES_PER_FRAME} spokes/frame')
    print(f'  k-space: (C={C}, T={T}, S={S}, R={R})')
    print(f'  Dropout: {DROPOUT_RATE}   Epochs: {N_EPOCHS}')
    print(f'{"="*70}')

    model = HashINR_MRI_MultiHeadMCD(
        L=L, F=F, log2T=LOG2T, N_min=N_MIN, b=B,
        n_decoders=n_decoders,
        n_hidden_layers=N_HIDDEN_LAYERS,
        n_hidden_features=N_HIDDEN_FEATURES,
        dropout_rate=DROPOUT_RATE,
        n_frames=n_frames,
        output_scale=OUTPUT_SCALE,
        enable_curriculum=ENABLE_CURRICULUM,
        stabilization_end_percent=CURRICULUM_STABILIZATION_END,
        transition_end_percent=CURRICULUM_TRANSITION_END,
        curriculum_schedule=CURRICULUM_SCHEDULE,
        curriculum_min_levels=CURRICULUM_MIN_LEVELS,
    ).to(DEVICE)

    print(f'Model parameters: {model.get_parameters_count():,}')
    for k, v in model.get_hash_config_summary().items():
        print(f'  {k}: {v}')

    coil_sens = torch.from_numpy(coil_sens_np).to(DEVICE)

    kspace_values_per_frame = []
    for t in range(T):
        kv = torch.from_numpy(kspace_data[:, t, :, :].reshape(C, -1)).to(DEVICE)
        kspace_values_per_frame.append(kv)

    trajs_per_frame = []
    for t in range(T):
        start = t * samples_per_frame
        end   = start + samples_per_frame
        trajs_per_frame.append(kspace_coords[start:end, :])

    nufft_ops = []
    for t in range(T):
        op = RadialNUFFTOperator(im_size=image_size, n_coils=C,
                                 device=DEVICE, readout_length=R)
        op.set_trajectory(trajs_per_frame[t], angles[t:t+1, :])
        nufft_ops.append(op)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if USE_SCHEDULER:
        eta_min = LEARNING_RATE * SCHEDULER_ETA_MIN_RATIO
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=N_EPOCHS, eta_min=eta_min)
    else:
        sched = None

    loss_fn = CombinedLoss(
        tv_weight=TV_WEIGHT,
        temporal_weight=TEMPORAL_WEIGHT,
        low_rank_weight=LOW_RANK_WEIGHT,
        diversity_weight=DIVERSITY_WEIGHT,
        diversity_type=DIVERSITY_TYPE,
        epsilon=EPSILON,
        huber_delta=HUBER_DELTA,
    )

    all_coords   = create_image_coordinate_grid(*image_size, n_frames, device=DEVICE)
    loss_history = []

    for epoch in tqdm(range(N_EPOCHS), desc=f'Training N={n_decoders}'):
        model.train()

        if ENABLE_CURRICULUM:
            model.set_curriculum_progress((epoch / N_EPOCHS) * 100)

        # full_output: (n_decoders, N, 2)
        full_output = model(all_coords).float()

        # Average data+regularization loss across all heads,
        # then add diversity loss once (over all heads jointly)
        total_loss = torch.tensor(0.0, device=DEVICE)
        for d in range(n_decoders):
            dec_out      = full_output[d]                           # (N, 2)
            dec_reshaped = dec_out.reshape(n_frames, *image_size, 2)
            dec_image    = torch.view_as_complex(dec_reshaped.contiguous())  # (T,H,W)
            multicoil    = dec_image.unsqueeze(1) * coil_sens.unsqueeze(0)

            pred_kspace_list = [nufft_ops[t](multicoil[t]) for t in range(T)]
            # Pass decoder_outputs only for d==0 to avoid double-counting diversity
            loss_d, _ = loss_fn(pred_kspace_list, kspace_values_per_frame, dec_image,
                                decoder_outputs=full_output if d == 0 else None)
            total_loss = total_loss + loss_d

        loss = total_loss / n_decoders

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if sched is not None:
            sched.step()

        loss_history.append(loss.item())

        del full_output
        _free_gpu()

        if (epoch + 1) % 10 == 0:
            print(f'  Epoch {epoch+1}/{N_EPOCHS}  loss={loss.item():.4e}')

    return model, nufft_ops, kspace_values_per_frame, coil_sens, loss_history


# ============================================================================
# MCD INFERENCE
# ============================================================================

def mcd_inference_multihead(model, n_passes, image_size, n_frames):
    """
    Perform `n_passes` stochastic forward passes with Dropout active.
    Each pass returns all n_decoders heads → total n_passes * n_decoders images.

    Returns:
        all_images: list of (H, W, T) numpy arrays  (length = n_passes * n_decoders)
    """
    all_coords = create_image_coordinate_grid(*image_size, n_frames, device=DEVICE)
    model.eval()
    model.enable_dropout()

    all_images = []
    n_decoders = model.n_decoders

    with torch.no_grad():
        for _ in tqdm(range(n_passes),
                      desc=f'MCD T={n_passes} × N={n_decoders}'):
            out = model(all_coords).float()  # (n_decoders, N, 2)
            for d in range(n_decoders):
                out_r = out[d].reshape(n_frames, *image_size, 2)
                img   = torch.view_as_complex(out_r.contiguous())
                img_np = img.cpu().numpy()                    # (T, H, W)
                img_np = np.transpose(img_np, (1, 2, 0))      # (H, W, T)
                all_images.append(img_np)

    return all_images  # length = n_passes * n_decoders


# ============================================================================
# VISUALISATION HELPERS
# ============================================================================

def _save_reliability_curve(gt_proc, decoder_procs, unc_metrics, out_dir, prefix):
    if 'ece_raw' not in unc_metrics:
        return
    T_opt = unc_metrics['temperature']
    _, tc, ac_cal = calculate_ece_curve(gt_proc, decoder_procs, temperature=T_opt)

    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5)
    ax.plot(tc, ac_cal, '-o', color='#E53935', linewidth=2.5, markersize=5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(labelsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout(pad=0.5)
    path = out_dir / f'{prefix}_reliability_curve.png'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'   Reliability curve → {path}')


def _save_frame_panel(gt_proc, mean_img, std_img, metrics,
                      n_decoders, n_passes, frame_idx, frame_label,
                      out_dir, prefix):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=150)
    vmax = float(np.percentile(gt_proc[:, :, frame_idx], 99))
    axes[0].imshow(gt_proc[:, :, frame_idx],  cmap='gray', vmin=0, vmax=vmax)
    axes[0].set_title('GT')
    axes[1].imshow(mean_img[:, :, frame_idx], cmap='gray', vmin=0, vmax=vmax)
    axes[1].set_title(f'MH-MCD Mean (N={n_decoders}, T={n_passes})')
    err = np.abs(gt_proc[:, :, frame_idx] - mean_img[:, :, frame_idx])
    axes[2].imshow(err, cmap='YlGn', vmin=0, vmax=0.15)
    axes[2].set_title('Error')
    axes[3].imshow(std_img[:, :, frame_idx], cmap='hot',
                   vmin=0, vmax=np.percentile(std_img, 99))
    axes[3].set_title('Uncertainty (std)')
    for ax in axes:
        ax.axis('off')
    plt.suptitle(
        f'MH-MCD N={n_decoders} T={n_passes}  frame={frame_idx} ({frame_label})  '
        f'PSNR={metrics["psnr"]:.2f} dB  SSIM={metrics["ssim"]:.4f}',
        fontsize=10)
    plt.tight_layout()
    plt.savefig(out_dir / f'{prefix}_frame_{frame_label}.png',
                dpi=150, bbox_inches='tight')
    plt.close()


def _save_temporal_mean(gt_proc, mean_img, out_dir, prefix):
    gt_m  = gt_proc.mean(axis=2)
    mh_m  = mean_img.mean(axis=2)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=150)
    vmax = float(np.percentile(gt_m, 99))
    axes[0].imshow(gt_m,  cmap='gray', vmin=0, vmax=vmax); axes[0].set_title('GT (mean)')
    axes[1].imshow(mh_m,  cmap='gray', vmin=0, vmax=vmax); axes[1].set_title('MH-MCD (mean)')
    axes[2].imshow(np.abs(gt_m - mh_m), cmap='YlGn', vmin=0, vmax=0.15)
    axes[2].set_title('Error (mean)')
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_dir / f'{prefix}_temporal_mean.png', dpi=150, bbox_inches='tight')
    plt.close()


def _save_xt_profiles(gt_proc, mean_img, out_dir, prefix):
    cr = gt_proc.shape[0] // 2
    for img_xt, label, cmap, vmax_val in [
        (gt_proc[cr, :, :],   'GT',    'gray', None),
        (mean_img[cr, :, :],  'MH_MCD', 'gray', None),
        (np.abs(gt_proc[cr, :, :] - mean_img[cr, :, :]), 'Error', 'YlGn', 0.1),
    ]:
        fig, ax = plt.subplots(figsize=(6, 1.5), dpi=300)
        vmax = vmax_val if vmax_val else float(np.percentile(img_xt, 99))
        ax.imshow(img_xt, cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_xt_{label}.png',
                    dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()


# Paper-figure constants (mirrors generate_figures.py)
_SATURATION    = 0.4
_DISPLAY_MARGIN = 10
_DPI           = 300


def _paper_vis(img_hwt, vmax_ref=None):
    """
    Convert (H, W, T) complex/real array → normalised float in [0,1]
    using SATURATION * global_vmax, then crop DISPLAY_MARGIN pixels.
    """
    mag = np.abs(img_hwt)
    if vmax_ref is None:
        vmax_ref = mag.max()
    vis = np.clip(mag / (_SATURATION * vmax_ref + 1e-8), 0, 1)
    m = _DISPLAY_MARGIN
    return vis[m:-m, m:-m, :]


def _save_paper_figures(gt_proc, mean_img, std_img,
                        n_decoders, n_passes, out_dir, prefix):
    """
    Save individual paper-ready PNG files (no axes, no titles, 300 dpi):
      - GT reconstruction (gray)
      - MH-MCD mean reconstruction (gray)
      - Error map (YlGn, 0–0.1 after vis normalisation)
      - Uncertainty map (Blues, 0–99th-pct of std)
      - x-t profiles: GT / MH-MCD / error / uncertainty
    """
    vmax_ref = np.abs(gt_proc).max()
    gt_vis   = _paper_vis(gt_proc,   vmax_ref)
    mcd_vis  = _paper_vis(mean_img,  vmax_ref)

    n_t      = gt_vis.shape[2]
    mid_frame = n_t // 2

    # ---- choose best & mid frame ----
    frame_mse  = [float(np.mean((gt_proc[:, :, t] - mean_img[:, :, t])**2))
                  for t in range(n_t)]
    best_frame = int(np.argmin(frame_mse))

    for fi, fl in [(mid_frame, 'mid'), (best_frame, 'best')]:
        # GT
        fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
        ax.imshow(gt_vis[:, :, fi], cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_GT_{fl}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

        # MH-MCD reconstruction
        fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
        ax.imshow(mcd_vis[:, :, fi], cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_recon_{fl}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Error map
        err = np.abs(gt_vis[:, :, fi] - mcd_vis[:, :, fi])
        fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
        ax.imshow(err, cmap='YlGn', vmin=0, vmax=0.1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_error_{fl}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Uncertainty map (std, cropped same as vis)
        m = _DISPLAY_MARGIN
        std_crop = std_img[m:-m, m:-m, fi]
        unc_vmax = float(np.percentile(std_img, 99))
        fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
        ax.imshow(std_crop, cmap='Blues', vmin=0, vmax=unc_vmax)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_uncertainty_{fl}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

    # ---- x-t profiles (middle row) ----
    m   = _DISPLAY_MARGIN
    cr  = gt_vis.shape[0] // 2   # centre row after crop

    for xt_img, label, cmap, vmax_val in [
        (gt_vis[cr,  :, :],  'GT',    'gray',  1.0),
        (mcd_vis[cr, :, :],  'recon', 'gray',  1.0),
        (np.abs(gt_vis[cr, :, :] - mcd_vis[cr, :, :]), 'error', 'YlGn', 0.1),
        (std_img[m:-m, :, :][cr, :, :], 'uncertainty', 'Blues',
         float(np.percentile(std_img, 99))),
    ]:
        fig, ax = plt.subplots(figsize=(6, 1.5), dpi=_DPI)
        ax.imshow(xt_img, cmap=cmap, vmin=0, vmax=vmax_val, aspect='auto')
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_xt_{label}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

    print(f'   Paper figures → {out_dir}')


def _save_uncertainty_error_scatter(gt_proc, mean_img, std_img, out_dir, prefix):
    """
    Scatter: per-pixel uncertainty (std) vs absolute error |GT - recon|.
    Sub-sampled for speed. Overlays Spearman ρ in the corner.
    """
    err_all = np.abs(np.abs(gt_proc) - np.abs(mean_img)).ravel()
    std_all = std_img.ravel()

    # Sub-sample to 5k points for a clean, uncluttered scatter
    rng    = np.random.default_rng(0)
    n_plot = min(5_000, len(err_all))
    idx    = rng.choice(len(err_all), size=n_plot, replace=False)
    x = std_all[idx]
    y = err_all[idx]

    # Spearman correlation on full data
    rho, pval = spearmanr(std_all, err_all)

    xmax = np.percentile(std_all, 99)
    ymax = np.percentile(err_all, 99)

    fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
    ax.scatter(x, y, s=10, color='#2196F3', alpha=0.3, linewidths=0)

    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.tick_params(labelleft=False, labelbottom=False,
                   left=False, bottom=False,
                   top=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.grid(True, alpha=0.2, linewidth=0.5)

    ax.set_title(f'ρ = {rho:.3f}', fontsize=16, fontweight='bold', pad=6)

    plt.tight_layout(pad=0.5)
    path = out_dir / f'{prefix}_uncertainty_error_scatter.png'
    plt.savefig(path, dpi=_DPI, bbox_inches='tight')
    plt.close()
    print(f'   Uncertainty-error scatter (ρ={rho:.3f}, p={pval:.2e}) → {path}')
    return rho


# ============================================================================
# MAIN
# ============================================================================

def run_multihead_mcd_experiment():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    data         = _load_data()
    gt_images    = data['gt_images']
    grasp_images = data['grasp_images']
    image_size   = data['image_size']
    n_frames     = data['n_frames']

    crop_ns    = PATIENTS_HEART_LOCATION.get(CHOSEN_PATIENT, [0, 0, 0, 0])
    needs_flip = CHOSEN_PATIENT in correctFlip and not correctFlip[CHOSEN_PATIENT]
    improc     = BeforeLinRegNormalizer(gt_images, crop_ns)
    if needs_flip:
        improc = Flipper(improc, axis=0)

    gt_proc    = improc.process(gt_images)
    grasp_proc = improc.process(grasp_images)
    metrics_grasp = calculate_all_metrics(gt_proc, grasp_proc, include_lpips=False)

    all_results = {}

    for n_decoders, mcd_passes_list in EXPERIMENTS:
        print(f'\n{"="*80}')
        print(f'  EXPERIMENT: N={n_decoders} heads')
        print(f'{"="*80}')

        # Train once per N
        model, nufft_ops, kspace_values_per_frame, coil_sens, loss_history = \
            train_multihead_mcd(data, n_decoders)

        for n_passes in mcd_passes_list:
            total_samples = n_passes * n_decoders
            print(f'\n{"="*70}')
            print(f'  MH-MCD Inference: N={n_decoders} heads × T={n_passes} passes'
                  f' = {total_samples} total samples')
            print(f'{"="*70}')

            prefix  = (f'mhmcd_N{n_decoders}_T{n_passes}'
                       f'_{CHOSEN_PATIENT}_{SUB_SPOKES_PER_FRAME}spf')
            out_dir = RESULTS_ROOT / f'mh_mcd_N{n_decoders}_T{n_passes}'
            out_dir.mkdir(parents=True, exist_ok=True)

            all_images  = mcd_inference_multihead(model, n_passes, image_size, n_frames)
            all_procs   = [improc.process(img) for img in all_images]
            stack       = np.stack(all_procs, axis=0)   # (total_samples, H, W, T)
            mean_img    = stack.mean(axis=0)
            std_img     = stack.std(axis=0)

            metrics = calculate_all_metrics(gt_proc, mean_img, include_lpips=False)
            print(f'\n  Reconstruction Metrics:')
            print(f'    PSNR: {metrics["psnr"]:.2f} dB')
            print(f'    SSIM: {metrics["ssim"]:.4f}')

            unc_metrics = calculate_uncertainty_metrics(
                gt_proc, mean_img, std_img,
                decoder_images_list=all_procs,
            )
            print(f'\n  Uncertainty Calibration Metrics:')
            print(f'    NLL:            {unc_metrics["nll"]:.4f}  (lower is better)')
            if 'ece_raw' in unc_metrics:
                print(f'    ECE (raw):      {unc_metrics["ece_raw"]:.4f}')
                print(f'    Temperature T*: {unc_metrics["temperature"]:.2f}')
                print(f'    ECE (calib):    {unc_metrics["ece_calibrated"]:.4f}')

            # Save figures
            n_t        = gt_proc.shape[2]
            mid_frame  = n_t // 2
            frame_mse  = [float(np.mean((gt_proc[:, :, t] - mean_img[:, :, t])**2))
                          for t in range(n_t)]
            best_frame = int(np.argmin(frame_mse))

            for fi, fl in [(mid_frame, 'mid'), (best_frame, 'best')]:
                _save_frame_panel(gt_proc, mean_img, std_img, metrics,
                                  n_decoders, n_passes, fi, fl, out_dir, prefix)

            _save_temporal_mean(gt_proc, mean_img, out_dir, prefix)
            _save_xt_profiles(gt_proc, mean_img, out_dir, prefix)
            _save_reliability_curve(gt_proc, all_procs, unc_metrics, out_dir, prefix)
            _save_paper_figures(gt_proc, mean_img, std_img,
                                n_decoders, n_passes, out_dir, prefix)
            rho = _save_uncertainty_error_scatter(
                gt_proc, mean_img, std_img, out_dir, prefix)

            print(f'\n  All outputs saved → {out_dir}')

            all_results[(n_decoders, n_passes)] = {
                'metrics': metrics,
                'unc_metrics': unc_metrics,
                'total_samples': total_samples,
            }
            _free_gpu()

        # Free model before next N
        del model
        _free_gpu()

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print(f'\n{"="*90}')
    print('  SUMMARY')
    print(f'  {"Method":<30}  {"Samples":>8}  {"PSNR":>8}  {"SSIM":>8}  '
          f'{"NLL":>8}  {"ECE(cal)":>10}')
    print(f'  {"-"*78}')
    print(f'  {"GRASP":<30}  {"—":>8}  {metrics_grasp["psnr"]:>8.2f}  '
          f'{metrics_grasp["ssim"]:>8.4f}  {"—":>8}  {"—":>10}')
    for (N, T_pass), res in all_results.items():
        m   = res['metrics']
        um  = res['unc_metrics']
        s   = res['total_samples']
        ece = f'{um["ece_calibrated"]:.4f}' if 'ece_calibrated' in um else '—'
        tag = f'MH-MCD N={N} T={T_pass}'
        print(f'  {tag:<30}  {s:>8}  {m["psnr"]:>8.2f}  {m["ssim"]:>8.4f}'
              f'  {um["nll"]:>8.4f}  {ece:>10}')
    print(f'{"="*90}')


if __name__ == '__main__':
    run_multihead_mcd_experiment()
