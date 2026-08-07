"""
Deep Ensemble (DE) Experiment
==============================
Train N independent INR models (each with 1 decoder head) and ensemble
their outputs to estimate uncertainty.

Two runs are performed back-to-back:
  - N_ENSEMBLE = 4
  - N_ENSEMBLE = 20

Each run saves results to:
  deep_ensemble_experiment/results/de_N{N}/

Outputs per run:
  - All standard reconstruction images (GT, GRASP, INR mean, error maps, x-t profiles)
  - Uncertainty map (std across ensemble members)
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
from scipy.stats import spearmanr

# Allow running from the deep_ensemble_experiment/ subdirectory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from quick_test_inr import quick_test_inr
from utils.metrics import (
    calculate_uncertainty_metrics,
    calculate_ece_curve,
)
from utils.image_processing import BeforeLinRegNormalizer, Flipper
from config.patient_config import correctFlip, PATIENTS_HEART_LOCATION

# ============================================================================
# CONFIGURATION — adjust as needed
# ============================================================================

CHOSEN_PATIENT        = 'P01'
SUB_SPOKES_PER_FRAME  = 64

N_EPOCHS              = 75
LEARNING_RATE         = 0.00898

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

# Loss weights
TV_WEIGHT       = 0.00355
TEMPORAL_WEIGHT = 0.1
LOW_RANK_WEIGHT = 4.346e-4
EPSILON         = 1e-5
HUBER_DELTA     = 4.755

# LR scheduler
USE_SCHEDULER          = True
SCHEDULER_ETA_MIN_RATIO = 0.356

# Curriculum
ENABLE_CURRICULUM              = True
CURRICULUM_STABILIZATION_END   = 30
CURRICULUM_TRANSITION_END      = 60
CURRICULUM_SCHEDULE            = 'cosine'
CURRICULUM_MIN_LEVELS          = 4

DEVICE = 'cuda'

# Deep Ensemble sizes to evaluate
ENSEMBLE_SIZES = [8]

# Output root
RESULTS_ROOT = Path(__file__).parent / 'results'

# ============================================================================
# HELPERS
# ============================================================================

def _free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


def _get_improc(gt_images, patient_name):
    """Build the same image processor used inside quick_test_inr."""
    crop_ns    = PATIENTS_HEART_LOCATION.get(patient_name, [0, 0, 0, 0])
    needs_flip = patient_name in correctFlip and not correctFlip[patient_name]
    improc = BeforeLinRegNormalizer(gt_images, crop_ns)
    if needs_flip:
        improc = Flipper(improc, axis=0)
    return improc


def _save_uncertainty_map(uncertainty_map, out_dir: Path, prefix: str):
    """Save a clean uncertainty heatmap (middle frame)."""
    # Pick middle frame
    if uncertainty_map.ndim == 3:
        frame = uncertainty_map[:, :, uncertainty_map.shape[2] // 2]
    else:
        frame = uncertainty_map

    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    im = ax.imshow(frame, cmap='hot', vmin=0, vmax=np.percentile(frame, 99))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title('Uncertainty (std)')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_dir / f'{prefix}_uncertainty_map.png', dpi=150, bbox_inches='tight')
    plt.close()


def _save_reliability_curve(gt_proc, decoder_procs, uncertainty_metrics, out_dir: Path, prefix: str):
    """Plot calibrated reliability curve (paper-ready: red, no labels)."""
    from utils.metrics import calculate_ece_curve

    if 'ece_raw' not in uncertainty_metrics:
        return

    T_opt = uncertainty_metrics['temperature']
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
    plt.savefig(out_dir / f'{prefix}_reliability_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'   Reliability curve saved → {out_dir / (prefix + "_reliability_curve.png")}')


# Paper-figure constants
_SATURATION    = 0.4
_DISPLAY_MARGIN = 10
_DPI           = 300


def _paper_vis(img_hwt, vmax_ref=None):
    """Convert (H,W,T) to normalized [0,1] with saturation + margin crop."""
    mag = np.abs(img_hwt)
    if vmax_ref is None:
        vmax_ref = mag.max()
    vis = np.clip(mag / (_SATURATION * vmax_ref + 1e-8), 0, 1)
    m = _DISPLAY_MARGIN
    return vis[m:-m, m:-m, :]


def _save_paper_figures(gt_proc, mean_img, std_img, n_ensemble, out_dir, prefix):
    """Save paper-ready figures: GT, recon, error, uncertainty, x-t profiles."""
    vmax_ref = np.abs(gt_proc).max()
    gt_vis   = _paper_vis(gt_proc,  vmax_ref)
    de_vis   = _paper_vis(mean_img, vmax_ref)

    n_t = gt_vis.shape[2]
    mid_frame = n_t // 2
    frame_mse = [float(np.mean((gt_proc[:, :, t] - mean_img[:, :, t])**2))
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

        # DE reconstruction
        fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
        ax.imshow(de_vis[:, :, fi], cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_recon_{fl}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Error map
        err = np.abs(gt_vis[:, :, fi] - de_vis[:, :, fi])
        fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
        ax.imshow(err, cmap='YlGn', vmin=0, vmax=0.2)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_error_{fl}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Uncertainty map
        m = _DISPLAY_MARGIN
        std_crop = std_img[m:-m, m:-m, fi]
        unc_vmax = float(np.percentile(std_img, 99)) * 2
        fig, ax = plt.subplots(figsize=(4, 4), dpi=_DPI)
        ax.imshow(std_crop, cmap='Blues', vmin=0, vmax=unc_vmax)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_paper_uncertainty_{fl}.png',
                    dpi=_DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

    # x-t profiles
    m  = _DISPLAY_MARGIN
    cr = gt_vis.shape[0] // 2
    for xt_img, label, cmap, vmax_val in [
        (gt_vis[cr, :, :],  'GT',    'gray',  1.0),
        (de_vis[cr, :, :],  'recon', 'gray',  1.0),
        (np.abs(gt_vis[cr, :, :] - de_vis[cr, :, :]), 'error', 'YlGn', 0.1),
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
    """Scatter plot: uncertainty vs error with Spearman ρ."""
    err_all = np.abs(np.abs(gt_proc) - np.abs(mean_img)).ravel()
    std_all = std_img.ravel()

    rng    = np.random.default_rng(0)
    n_plot = min(5_000, len(err_all))
    idx    = rng.choice(len(err_all), size=n_plot, replace=False)
    x = std_all[idx]
    y = err_all[idx]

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
# CORE: run one full Deep Ensemble experiment
# ============================================================================

def run_deep_ensemble(n_ensemble: int):
    """
    Train `n_ensemble` independent INR models (n_decoders=1 each),
    then ensemble their outputs for uncertainty estimation.
    """
    out_dir = RESULTS_ROOT / f'de_N{n_ensemble}'
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n{"="*80}')
    print(f'  Deep Ensemble  N={n_ensemble}  patient={CHOSEN_PATIENT}  spokes={SUB_SPOKES_PER_FRAME}')
    print(f'{"="*80}')

    member_outputs = []   # list of dicts returned by quick_test_inr

    for m in range(n_ensemble):
        seed = 42 + m
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f'\n--- Training member {m+1}/{n_ensemble}  (seed={seed}) ---')

        result = quick_test_inr(
            # Data
            chosen_patient=CHOSEN_PATIENT,
            sub_spokes_per_frame=SUB_SPOKES_PER_FRAME,
            # Training
            n_epochs=N_EPOCHS,
            learning_rate=LEARNING_RATE,
            # Hash encoding
            L=L, F=F, log2T=LOG2T, N_min=N_MIN, b=B,
            # MLP
            n_hidden_layers=N_HIDDEN_LAYERS,
            n_hidden_features=N_HIDDEN_FEATURES,
            output_scale=OUTPUT_SCALE,
            # Single decoder head — this is the key for DE
            n_decoders=1,
            diversity_weight=0.0,
            # Loss
            tv_weight=TV_WEIGHT,
            temporal_weight=TEMPORAL_WEIGHT,
            low_rank_weight=LOW_RANK_WEIGHT,
            epsilon=EPSILON,
            huber_delta=HUBER_DELTA,
            # Scheduler
            use_scheduler=USE_SCHEDULER,
            scheduler_eta_min_ratio=SCHEDULER_ETA_MIN_RATIO,
            # Curriculum
            enable_curriculum=ENABLE_CURRICULUM,
            curriculum_stabilization_end=CURRICULUM_STABILIZATION_END,
            curriculum_transition_end=CURRICULUM_TRANSITION_END,
            curriculum_schedule=CURRICULUM_SCHEDULE,
            curriculum_min_levels=CURRICULUM_MIN_LEVELS,
            # Output — save each member in its own subfolder
            exp_id=m + 1,
            device=DEVICE,
        )
        member_outputs.append(result)
        _free_gpu()

    # -----------------------------------------------------------------------
    # Ensemble: collect per-member reconstructions
    # -----------------------------------------------------------------------
    gt_proc      = member_outputs[0]['gt_images']    # (H, W, T)  — same for all
    grasp_proc   = member_outputs[0]['grasp_images']
    member_images = np.stack(
        [r['inr_images'] for r in member_outputs], axis=0
    )                                                 # (N, H, W, T)

    ensemble_mean = member_images.mean(axis=0)        # (H, W, T)
    ensemble_std  = member_images.std(axis=0)         # (H, W, T)

    # -----------------------------------------------------------------------
    # Image quality metrics on the ensemble mean
    # -----------------------------------------------------------------------
    from utils.metrics import calculate_all_metrics
    metrics_ensemble = calculate_all_metrics(gt_proc, ensemble_mean,
                                             include_lpips=False)
    metrics_grasp    = member_outputs[0]['metrics_grasp']

    print(f'\n{"="*60}')
    print(f'  GRASP Metrics:')
    print(f'    PSNR: {metrics_grasp["psnr"]:.2f} dB')
    print(f'    SSIM: {metrics_grasp["ssim"]:.4f}')
    print(f'  DE Ensemble (N={n_ensemble}) Metrics:')
    print(f'    PSNR: {metrics_ensemble["psnr"]:.2f} dB')
    print(f'    SSIM: {metrics_ensemble["ssim"]:.4f}')

    # -----------------------------------------------------------------------
    # Uncertainty / calibration metrics
    # -----------------------------------------------------------------------
    decoder_procs = [r['inr_images'] for r in member_outputs]   # list of (H,W,T)

    uncertainty_metrics = calculate_uncertainty_metrics(
        gt_proc, ensemble_mean, ensemble_std,
        decoder_images_list=decoder_procs,
    )
    print(f'\n  Uncertainty Calibration Metrics:')
    print(f'    NLL:            {uncertainty_metrics["nll"]:.4f}  (lower is better)')
    if 'ece_raw' in uncertainty_metrics:
        print(f'    ECE (raw):      {uncertainty_metrics["ece_raw"]:.4f}  (lower is better)')
        print(f'    Temperature T*: {uncertainty_metrics["temperature"]:.2f}')
        print(f'    ECE (calib):    {uncertainty_metrics["ece_calibrated"]:.4f}  (lower is better)')

    # -----------------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------------
    prefix = f'de_N{n_ensemble}_{CHOSEN_PATIENT}_{SUB_SPOKES_PER_FRAME}spf'

    # -- Ensemble mean reconstruction --
    # Pick representative frames: middle + best-PSNR
    n_frames   = gt_proc.shape[2]
    mid_frame  = n_frames // 2
    frame_psnr = [
        float(np.mean((gt_proc[:, :, t] - ensemble_mean[:, :, t]) ** 2))
        for t in range(n_frames)
    ]
    best_frame = int(np.argmin(frame_psnr))

    for frame_idx, frame_label in [(mid_frame, 'mid'), (best_frame, 'best')]:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=150)
        vmax = float(np.percentile(gt_proc[:, :, frame_idx], 99))
        axes[0].imshow(gt_proc[:, :, frame_idx],      cmap='gray', vmin=0, vmax=vmax)
        axes[0].set_title('GT')
        axes[1].imshow(ensemble_mean[:, :, frame_idx], cmap='gray', vmin=0, vmax=vmax)
        axes[1].set_title(f'DE Mean (N={n_ensemble})')
        err = np.abs(gt_proc[:, :, frame_idx] - ensemble_mean[:, :, frame_idx])
        axes[2].imshow(err, cmap='YlGn', vmin=0, vmax=0.15)
        axes[2].set_title('Error')
        axes[3].imshow(ensemble_std[:, :, frame_idx],  cmap='hot',
                       vmin=0, vmax=np.percentile(ensemble_std, 99))
        axes[3].set_title('Uncertainty (std)')
        for ax in axes:
            ax.axis('off')
        plt.suptitle(f'DE N={n_ensemble}  frame={frame_idx}  '
                     f'PSNR={metrics_ensemble["psnr"]:.2f} dB  '
                     f'SSIM={metrics_ensemble["ssim"]:.4f}', fontsize=10)
        plt.tight_layout()
        plt.savefig(out_dir / f'{prefix}_frame_{frame_label}.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f'   Saved frame panel ({frame_label}) → {out_dir}')

    # -- Temporal mean --
    gt_mean   = gt_proc.mean(axis=2)
    ens_mean_t = ensemble_mean.mean(axis=2)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=150)
    vmax = float(np.percentile(gt_mean, 99))
    axes[0].imshow(gt_mean,   cmap='gray', vmin=0, vmax=vmax); axes[0].set_title('GT (mean)')
    axes[1].imshow(ens_mean_t, cmap='gray', vmin=0, vmax=vmax); axes[1].set_title('DE Mean (mean)')
    axes[2].imshow(np.abs(gt_mean - ens_mean_t), cmap='YlGn', vmin=0, vmax=0.15)
    axes[2].set_title('Error (mean)')
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_dir / f'{prefix}_temporal_mean.png', dpi=150, bbox_inches='tight')
    plt.close()

    # -- Uncertainty map --
    _save_uncertainty_map(ensemble_std, out_dir, prefix)

    # -- Reliability curve --
    _save_reliability_curve(gt_proc, decoder_procs, uncertainty_metrics, out_dir, prefix)

    # -- Paper figures --
    _save_paper_figures(gt_proc, ensemble_mean, ensemble_std, n_ensemble, out_dir, prefix)

    # -- Uncertainty-error scatter --
    _save_uncertainty_error_scatter(gt_proc, ensemble_mean, ensemble_std, out_dir, prefix)

    # -- x-t profile --
    center_row = gt_proc.shape[0] // 2
    gt_xt   = gt_proc[center_row, :, :]          # (W, T)
    ens_xt  = ensemble_mean[center_row, :, :]
    err_xt  = np.abs(gt_xt - ens_xt)

    for img_xt, label, cmap, vmax_val in [
        (gt_xt,  'GT',    'gray', None),
        (ens_xt, 'DE',    'gray', None),
        (err_xt, 'Error', 'YlGn', 0.1),
    ]:
        fig, ax = plt.subplots(figsize=(6, 1.5), dpi=300)
        vmax_xt = vmax_val if vmax_val else float(np.percentile(img_xt, 99))
        ax.imshow(img_xt, cmap=cmap, vmin=0, vmax=vmax_xt, aspect='auto')
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        plt.tight_layout(pad=0)
        plt.savefig(out_dir / f'{prefix}_xt_{label}.png',
                    dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()

    print(f'\n  All outputs saved to: {out_dir}')
    print(f'{"="*80}')

    return {
        'metrics_ensemble': metrics_ensemble,
        'metrics_grasp':    metrics_grasp,
        'uncertainty_metrics': uncertainty_metrics,
    }


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for N in ENSEMBLE_SIZES:
        result = run_deep_ensemble(N)
        all_results[N] = result
        _free_gpu()

    # Final summary table
    print(f'\n{"="*80}')
    print('  SUMMARY')
    print(f'  {"Method":<20}  {"PSNR":>8}  {"SSIM":>8}  {"NLL":>8}  {"ECE(cal)":>10}')
    print(f'  {"-"*60}')
    # GRASP (same for both, just print once)
    g = list(all_results.values())[0]['metrics_grasp']
    print(f'  {"GRASP":<20}  {g["psnr"]:>8.2f}  {g["ssim"]:>8.4f}  {"—":>8}  {"—":>10}')
    for N, res in all_results.items():
        m  = res['metrics_ensemble']
        um = res['uncertainty_metrics']
        ece_str = f'{um["ece_calibrated"]:.4f}' if 'ece_calibrated' in um else '—'
        print(f'  {f"DE N={N}":<20}  {m["psnr"]:>8.2f}  {m["ssim"]:>8.4f}'
              f'  {um["nll"]:>8.4f}  {ece_str:>10}')
    print(f'{"="*80}')
