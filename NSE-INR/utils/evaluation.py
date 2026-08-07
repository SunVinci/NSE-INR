"""
Unified evaluation utilities for MRI reconstruction
Provides consistent metric calculation across all experiments
"""

import numpy as np
from typing import Dict, Optional
from .metrics import calculate_all_metrics, calculate_temporal_fsim
from .image_processing import BeforeLinRegNormalizer, AfterNormalizer, Flipper
from config.patient_config import correctFlip, PATIENTS_HEART_LOCATION


def evaluate_reconstruction(
    gt_images: np.ndarray,
    recon_images: np.ndarray,
    patient_name: str,
    method_name: str = "Reconstruction",
    verbose: bool = True
) -> Dict[str, float]:
    """
    Unified evaluation function for MRI reconstruction

    Calculates metrics with proper preprocessing:
    - PSNR, SSIM, LPIPS: on linearly aligned images (BeforeLinRegNormalizer)
    - Temporal FSIM: on normalized but NOT linearly aligned images (AfterNormalizer)

    Args:
        gt_images: Ground truth images (H, W, T)
        recon_images: Reconstructed images (H, W, T)
        patient_name: Patient ID (e.g., 'P01')
        method_name: Name of reconstruction method for display
        verbose: Whether to print metrics

    Returns:
        Dictionary containing all metrics and processed images:
        - psnr: Peak Signal-to-Noise Ratio (dB)
        - ssim: Structural Similarity Index
        - lpips: Learned Perceptual Image Patch Similarity (lower is better)
        - temporal_fsim: Temporal Feature Similarity (without linear alignment)
        - gt_processed: Processed GT images for visualization
        - recon_processed: Processed reconstruction images for visualization
    """

    # Get patient-specific parameters
    crop_ns = PATIENTS_HEART_LOCATION.get(patient_name, [0, 0, 0, 0])
    needs_flip = patient_name in correctFlip and not correctFlip[patient_name]

    # ========================================================================
    # Step 1: Process images with linear regression alignment
    # Used for PSNR, SSIM, LPIPS
    # ========================================================================
    improc_linreg = BeforeLinRegNormalizer(gt_images, crop_ns)
    if needs_flip:
        improc_linreg = Flipper(improc_linreg, axis=0)

    gt_linreg = improc_linreg.process(gt_images)
    recon_linreg = improc_linreg.process(recon_images)

    # Calculate PSNR, SSIM, LPIPS on linearly aligned images
    metrics = calculate_all_metrics(
        gt_linreg,
        recon_linreg,
        include_lpips=True,
        temporal_fsim_center_line_only=False  # Don't use this temporal FSIM
    )

    # Remove the temporal_fsim from linear alignment (too high, not discriminative)
    if 'temporal_fsim' in metrics:
        del metrics['temporal_fsim']

    # ========================================================================
    # Step 2: Process images WITHOUT linear regression alignment
    # Used for temporal FSIM (more discriminative)
    # ========================================================================
    improc_no_linreg = AfterNormalizer(crop_ns)
    if needs_flip:
        improc_no_linreg = Flipper(improc_no_linreg, axis=0)

    gt_no_linreg = improc_no_linreg.process(gt_images)
    recon_no_linreg = improc_no_linreg.process(recon_images)

    # Calculate temporal FSIM without linear alignment
    temporal_fsim = calculate_temporal_fsim(
        gt_no_linreg,
        recon_no_linreg,
        center_line_only=True  # Use center line for speed
    )

    metrics['temporal_fsim'] = temporal_fsim

    # Add processed images for visualization (use linearly aligned version)
    metrics['gt_processed'] = gt_linreg
    metrics['recon_processed'] = recon_linreg

    # ========================================================================
    # Print results
    # ========================================================================
    if verbose:
        print(f"\n{method_name} vs GT:")
        print(f"  PSNR: {metrics['psnr']:.2f} dB")
        print(f"  SSIM: {metrics['ssim']:.4f}")
        print(f"  Temporal FSIM: {metrics['temporal_fsim']:.4f}")
        if 'lpips' in metrics:
            print(f"  LPIPS: {metrics['lpips']:.4f} (lower is better)")

    return metrics


def evaluate_multiple_reconstructions(
    gt_images: np.ndarray,
    reconstructions: Dict[str, np.ndarray],
    patient_name: str,
    verbose: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate multiple reconstruction methods at once

    Args:
        gt_images: Ground truth images (H, W, T)
        reconstructions: Dictionary mapping method names to reconstructed images
        patient_name: Patient ID (e.g., 'P01')
        verbose: Whether to print metrics

    Returns:
        Dictionary mapping method names to their metrics

    Example:
        >>> results = evaluate_multiple_reconstructions(
        ...     gt_images=gt,
        ...     reconstructions={
        ...         'GRASP': grasp_images,
        ...         'INR': inr_images,
        ...         'U-Net': unet_images
        ...     },
        ...     patient_name='P01'
        ... )
        >>> print(f"INR PSNR: {results['INR']['psnr']:.2f} dB")
    """

    all_metrics = {}

    if verbose:
        print("=" * 80)
        print(f"Evaluating {len(reconstructions)} reconstruction methods for {patient_name}")
        print("=" * 80)

    for method_name, recon_images in reconstructions.items():
        metrics = evaluate_reconstruction(
            gt_images=gt_images,
            recon_images=recon_images,
            patient_name=patient_name,
            method_name=method_name,
            verbose=verbose
        )
        all_metrics[method_name] = metrics

    if verbose:
        print("=" * 80)

    return all_metrics
