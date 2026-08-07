"""
Quick Test for INR Reconstruction Pipeline
Fast validation with minimal epochs and small model
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from models.hash_inr_mri import HashINR_MRI, create_image_coordinate_grid
from models.nufft_operator import RadialNUFFTOperator
from models.bart_ground_truth import BARTGroundTruthGenerator
from models.loss_functions import CombinedLoss
from models.curriculum_scheduler import ProgressiveHashINR_MRI
from dataset.harvard.harvard_dataset import get_db_config
from dataset.harvard.harvard_preprocess_numpy import acquisition_from_harvard_data
from utils.image_processing import BeforeLinRegNormalizer, Flipper
from utils.metrics import calculate_all_metrics, print_metrics
from config.patient_config import correctFlip, PATIENTS_HEART_LOCATION


def _ssim_2d_simple(gt: np.ndarray, pred: np.ndarray, data_range: float,
                    win_size: int = 7, K1: float = 0.01, K2: float = 0.03) -> float:
    """Lightweight per-frame SSIM used only for best-frame selection."""
    from scipy.ndimage import convolve
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    win = np.ones((win_size, win_size)) / win_size ** 2
    mu1 = convolve(gt,      win, mode='reflect')
    mu2 = convolve(pred,    win, mode='reflect')
    mu1_sq, mu2_sq, mu1mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    s1 = convolve(gt   ** 2, win, mode='reflect') - mu1_sq
    s2 = convolve(pred ** 2, win, mode='reflect') - mu2_sq
    s12 = convolve(gt * pred, win, mode='reflect') - mu1mu2
    num = (2 * mu1mu2 + C1) * (2 * s12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (s1 + s2 + C2)
    return float(np.mean(num / den))


def load_or_generate_cmrxrecon_data(
    patient, view, slice_idx, sub_spokes_per_frame,
    n_full_spokes=360, device='cuda', cache_dir='./cache',
    grasp_lmbda=0.001, grasp_lagrangian=5.0, grasp_iters=100,
):
    """
    为 CMRxRecon 数据生成训练所需的全部数据，并缓存。

    返回与 Harvard 流程相同的字典格式：
      gt_images, grasp_images, coil_sens, kspace_data,
      kspace_coords, angles, image_size, n_frames
    """
    from dataset.cmrxrecon.cmrxrecon_radial import simulate_radial_from_cmrxrecon

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)
    tag = f'cmrx_{patient}_{view}_sl{slice_idx}_{sub_spokes_per_frame}spf'
    cache_file = cache_dir / f'{tag}_data.npz'

    if cache_file.exists():
        print(f"Loading cached CMRxRecon data from {cache_file}")
        d = np.load(cache_file, allow_pickle=True)
        return {
            'gt_images':    d['gt_images'],
            'grasp_images': d['grasp_images'],
            'coil_sens':    d['coil_sens'],
            'kspace_data':  d['kspace_data'],
            'kspace_coords': d['kspace_coords'],
            'angles':       d['angles'],
            'image_size':   tuple(d['image_size']),
            'n_frames':     int(d['n_frames']),
        }

    print(f"Generating CMRxRecon radial data for {patient} {view} slice={slice_idx} ...")

    # Step 1: 模拟径向采样
    full_acq, under_acq = simulate_radial_from_cmrxrecon(
        patient=patient, view=view, slice_idx=slice_idx,
        n_full_spokes=n_full_spokes,
        sub_spokes_per_frame=sub_spokes_per_frame,
        device=device,
    )
    C, T, S, R = under_acq.data.shape
    image_size = (R, R)

    # Step 2: BART GRASP 重建（作为初始化参考）
    print("Running BART GRASP reconstruction...")
    generator = BARTGroundTruthGenerator(output_dir='./bart_output')
    grasp_images_hwt = generator.generate_grasp_reconstruction(
        undersampled_acquisition=under_acq,
        patient_name=tag,
        lmbda=grasp_lmbda,
        lagrangian=grasp_lagrangian,
        iters=grasp_iters,
        image_size=image_size,
    )  # (H, W, T)

    # 统一为 (T, H, W)
    if grasp_images_hwt.ndim == 3 and grasp_images_hwt.shape[2] == T:
        grasp_images = np.transpose(grasp_images_hwt, (2, 0, 1)).astype(np.float32)
    else:
        grasp_images = grasp_images_hwt.astype(np.float32)

    gt_images   = full_acq.images_gt   # (T, H, W) float32
    coil_sens   = under_acq.coil_sens  # (C, H, W) complex64
    kspace_data = under_acq.data       # (C, T, S, R) complex64
    angles      = under_acq.angles     # (T, S)
    # kspace_coords: (T*S*R, 2)
    kspace_coords = under_acq.trajs.reshape(-1, 2)

    np.savez_compressed(
        cache_file,
        gt_images=gt_images,
        grasp_images=grasp_images,
        coil_sens=coil_sens,
        kspace_data=kspace_data,
        kspace_coords=kspace_coords,
        angles=angles,
        image_size=np.array(image_size),
        n_frames=T,
    )
    print(f"Cached to {cache_file}")

    return {
        'gt_images':    gt_images,
        'grasp_images': grasp_images,
        'coil_sens':    coil_sens,
        'kspace_data':  kspace_data,
        'kspace_coords': kspace_coords,
        'angles':       angles,
        'image_size':   image_size,
        'n_frames':     T,
    }


def load_or_generate_data(chosen_patient, sub_spokes_per_frame, cache_dir='./cache'):
    """Load cached GT and GRASP data or generate from scratch"""

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)

    cache_file = cache_dir / f'{chosen_patient}_{sub_spokes_per_frame}spf_data.npz'

    if cache_file.exists():
        print(f"✓ Loading cached data from {cache_file}")
        data = np.load(cache_file, allow_pickle=True)
        result = {
            'gt_images': data['gt_images'],
            'grasp_images': data['grasp_images'],
            'coil_sens': data['coil_sens'],
            'kspace_data': data['kspace_data'],
            'kspace_coords': data['kspace_coords'],
            'angles': data['angles'],
            'image_size': tuple(data['image_size']),
            'n_frames': int(data['n_frames'])
        }
        print(f"  GT shape: {result['gt_images'].shape}")
        print(f"  GRASP shape: {result['grasp_images'].shape}")
        print(f"  Coil sens shape: {result['coil_sens'].shape}")
        return result

    print("✗ Cache not found, generating data from scratch...")
    return None


def save_cache(chosen_patient, sub_spokes_per_frame, gt_images, grasp_images,
               coil_sens, kspace_data, kspace_coords, angles, image_size, n_frames,
               cache_dir='./cache'):
    """Save GT and GRASP data to cache"""

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(exist_ok=True)

    cache_file = cache_dir / f'{chosen_patient}_{sub_spokes_per_frame}spf_data.npz'

    cache_dict = {
        'gt_images': gt_images,
        'grasp_images': grasp_images,
        'coil_sens': coil_sens,
        'kspace_data': kspace_data,
        'kspace_coords': kspace_coords,
        'angles': angles,
        'image_size': np.array(image_size),
        'n_frames': n_frames
    }

    np.savez_compressed(cache_file, **cache_dict)
    print(f"✓ Cached data to {cache_file}")


def quick_test_inr(
    # Data parameters
    chosen_patient='P01',
    sub_spokes_per_frame=64,

    # Training parameters
    n_epochs=300,
    learning_rate=1e-4,

    # Hash encoding parameters (5 core parameters: L, F, log2T, N_min, b)
    L=12,                    # Number of levels
    F=8,                     # Features per level
    log2T=20,                # Log2 hash table size
    N_min=4,                 # Minimum resolution
    b=1.5,                   # Growth factor

    # MLP parameters
    n_hidden_layers=3,
    n_hidden_features=64,
    output_scale=0.1,

    # Multi-decoder parameters (for uncertainty estimation)
    n_decoders=1,            # Number of decoder heads (1=standard, >1=multi-decoder)

    # Loss function parameters
    tv_weight=0.0,           # Total Variation regularization weight (0 = disabled)
    temporal_weight=0.0,     # Temporal smoothness weight (0 = disabled)
    low_rank_weight=0.0,     # Temporal low-rank weight (0 = disabled)
    diversity_weight=0.0,    # Null-space diversity weight for multi-decoder (0 = disabled)
    diversity_type='variance',  # Diversity measure: 'variance', 'pairwise', 'determinant'
    epsilon=1e-8,            # Epsilon for numerical stability in loss computation
    huber_delta=1.0,         # Huber loss threshold (delta parameter)

    # Learning rate scheduler parameters
    use_scheduler=True,      # Whether to use learning rate scheduler
    scheduler_eta_min_ratio=0.01,  # Minimum LR as ratio of initial LR (e.g., 0.01 = 1%)

    # Curriculum learning parameters
    enable_curriculum=False,              # Enable curriculum learning (default: False)
    curriculum_stabilization_end=20,      # Stabilization stage ends at this % (default: 20)
    curriculum_transition_end=70,         # Transition stage ends at this % (default: 70)
    curriculum_schedule='linear',         # Schedule type: 'linear', 'exponential', 'cosine'
    curriculum_min_levels=1,              # Minimum levels during stabilization (default: 1)

    # System parameters
    device='cuda',

    # Output parameters
    exp_id=None              # Experiment ID for saving results (optional)
):
    """
    Quick test of INR reconstruction pipeline with configurable parameters

    Args:
        # Data parameters
        chosen_patient: Patient ID (e.g., 'P01', 'P02', ...)
        sub_spokes_per_frame: Undersampling factor (8, 16, 32, 64, 196)

        # Training parameters
        n_epochs: Number of training epochs
        learning_rate: Learning rate for Adam optimizer

        # Hash encoding parameters (5 core parameters)
        L: Number of hash table levels (higher = more detail)
        F: Features per level (higher = more capacity)
        log2T: Log2 of hash table size (higher = more memory)
        N_min: Minimum resolution (coarsest level)
        b: Growth factor between levels

        # MLP parameters
        n_hidden_layers: Number of hidden layers in MLP
        n_hidden_features: Hidden layer width
        output_scale: Output scaling factor (should match image magnitude)

        # Loss function parameters
        tv_weight: Total Variation regularization weight (0 = disabled)
        temporal_weight: Temporal smoothness regularization weight (0 = disabled)

        # Curriculum learning parameters
        enable_curriculum: Enable progressive hash encoding activation
        curriculum_stabilization_end: Stabilization stage ends at this % (e.g., 20)
        curriculum_transition_end: Transition stage ends at this % (e.g., 70)
        curriculum_schedule: Schedule type ('linear', 'exponential', 'cosine')
        curriculum_min_levels: Minimum levels during stabilization

        # System parameters
        device: 'cuda' or 'cpu'
    """

    print("=" * 80)
    print(f"Quick INR Test: {chosen_patient} with {sub_spokes_per_frame} spokes/frame")
    print(f"Training for {n_epochs} epochs")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Hash Encoding: L={L}, F={F}, log2T={log2T}, N_min={N_min}, b={b}")
    print(f"  MLP: {n_hidden_layers} layers × {n_hidden_features} neurons")
    print(f"  Output scale: {output_scale}")
    print(f"  TV weight: {tv_weight}, Temporal weight: {temporal_weight}, Low-rank weight: {low_rank_weight}")
    if enable_curriculum:
        print(f"  Curriculum Learning: ENABLED")
        print(f"    - Stabilization: 0-{curriculum_stabilization_end}%")
        print(f"    - Transition: {curriculum_stabilization_end}-{curriculum_transition_end}%")
        print(f"    - Fine-tuning: {curriculum_transition_end}-100%")
        print(f"    - Schedule: {curriculum_schedule}, Min levels: {curriculum_min_levels}")
    else:
        print(f"  Curriculum Learning: DISABLED")
    print("=" * 80)

    # Try to load cached data first
    cached_data = load_or_generate_data(chosen_patient, sub_spokes_per_frame)

    if cached_data is not None:
        # Use cached data
        gt_images = cached_data['gt_images']
        grasp_images = cached_data['grasp_images']
        coil_sens_np = cached_data['coil_sens']
        kspace_data = cached_data['kspace_data']
        kspace_coords = cached_data['kspace_coords']
        angles = cached_data['angles']
        image_size = cached_data['image_size']
        n_frames = cached_data['n_frames']

        # Get k-space shape from cached data
        C, T, S, R = kspace_data.shape
        print(f"Using cached k-space shape: (C={C}, T={T}, S={S}, R={R})")

        # Normalize GT images to [0, 1] for stable training
        gt_max = np.abs(gt_images).max()
        gt_images = gt_images / gt_max
        grasp_images = grasp_images / gt_max
        print(f"Normalized GT and GRASP by max value: {gt_max:.6f}")

    else:
        # Generate data from scratch
        # Step 1: Load fully-sampled data for ground truth
        print("\n[Step 1] Loading fully-sampled data for ground truth...")
        config_full = {
            'chosen_patient': chosen_patient,
            'hermitic_fill': True,
            'relaxed_pad_removal': False,
            'sub_spokes_per_frame': 196,  # Full sampling
            'tiny_number': 1,
            'sampling_mode': 'standard_grasp',
        }
        db_config_full = get_db_config(config_full)
        rad_full, _ = acquisition_from_harvard_data(**db_config_full)

        # Generate ground truth
        generator = BARTGroundTruthGenerator(output_dir='./bart_output')
        gt_images = generator.generate_fully_sampled_ground_truth(
            rad_acquisition=rad_full,
            patient_name=chosen_patient,
            image_size=None
        )
        print(f"Ground truth shape: {gt_images.shape}")

        # Step 2: Load undersampled data
        print("\n[Step 2] Loading undersampled data...")
        config_under = {
            'chosen_patient': chosen_patient,
            'hermitic_fill': True,
            'relaxed_pad_removal': False,
            'sub_spokes_per_frame': sub_spokes_per_frame,
            'tiny_number': 1,
            'sampling_mode': 'standard_grasp',
        }
        db_config_under = get_db_config(config_under)
        _, rad_under = acquisition_from_harvard_data(**db_config_under)

        C, T, S, R = rad_under.data.shape
        print(f"Undersampled k-space shape: (C={C}, T={T}, S={S}, R={R})")
        print(f"Trajectory shape: {rad_under.trajs.shape}")

        # Step 3: Load/generate GRASP and coil sensitivity maps
        print("\n[Step 3] Loading GRASP reconstruction and coil sensitivity maps...")
        grasp_path = Path('./bart_output') / f'{chosen_patient}_{sub_spokes_per_frame}spf-grasp.cfl'
        csmap_path = Path('./bart_output') / f'{chosen_patient}_{sub_spokes_per_frame}spf-csmap.cfl'

        if not csmap_path.exists() or not grasp_path.exists():
            print(f"GRASP/coil maps not found, generating...")
            # Generate GRASP to get coil maps
            GRASP_PARAMS = {'lmbda': 0.001, 'lagrangian': 5.0, 'iters': 100}
            grasp_images = generator.generate_grasp_reconstruction(
                undersampled_acquisition=rad_under,
                patient_name=f'{chosen_patient}_{sub_spokes_per_frame}spf',
                **GRASP_PARAMS
            )
            print(f"GRASP reconstruction completed")
        else:
            # Load existing GRASP
            import sys
            sys.path.insert(0, '/home/sunvinci/bart-0.7.00/python')
            import cfl
            grasp_images = cfl.readcfl(str(grasp_path.with_suffix('')))
            grasp_images = np.squeeze(grasp_images)
            print(f"Loaded existing GRASP reconstruction: {grasp_images.shape}")

        # Load coil sensitivity maps
        import sys
        sys.path.insert(0, '/home/sunvinci/bart-0.7.00/python')
        import cfl
        csmaps_bart = cfl.readcfl(str(csmap_path.with_suffix('')))
        coil_sens_np = np.squeeze(csmaps_bart)

        if coil_sens_np.ndim == 4:  # (H, W, C, 1)
            coil_sens_np = np.transpose(coil_sens_np[:, :, :, 0], (2, 0, 1))  # (C, H, W)
        elif coil_sens_np.ndim == 3:  # (H, W, C)
            coil_sens_np = np.transpose(coil_sens_np, (2, 0, 1))  # (C, H, W)

        print(f"Coil sensitivity maps shape: {coil_sens_np.shape}")

        # Extract k-space data
        kspace_data = rad_under.data  # (C, T, S, R)
        kspace_coords = rad_under.trajs.reshape(-1, 2)  # (T*S*R, 2)
        angles = rad_under.angles  # (T, S)

        image_size = (R, R)  # Assume square images
        n_frames = T

        # Save to cache
        save_cache(chosen_patient, sub_spokes_per_frame, gt_images, grasp_images,
                   coil_sens_np, kspace_data, kspace_coords, angles, image_size, n_frames)

        # Normalize GT images to [0, 1] for stable training
        gt_max = np.abs(gt_images).max()
        gt_images = gt_images / gt_max
        grasp_images = grasp_images / gt_max
        print(f"Normalized GT and GRASP by max value: {gt_max:.6f}")

    # Convert coil sens to torch tensor
    coil_sens = torch.from_numpy(coil_sens_np).to(device)
    print(f"\nCoil sensitivity maps loaded: {coil_sens.shape}")

    # Step 4: Prepare k-space data and trajectories
    print("\n[Step 4] Preparing k-space data...")
    print(f"Image size: {image_size}")
    print(f"Number of frames: {n_frames}")

    # Organize k-space data per frame
    kspace_values_per_frame = []
    for t in range(T):
        kspace_t = torch.from_numpy(kspace_data[:, t, :, :].reshape(C, -1)).to(device)
        kspace_values_per_frame.append(kspace_t)

    # Organize trajectory per frame
    trajs_per_frame = []
    samples_per_frame = S * R
    for t in range(T):
        start_idx = t * samples_per_frame
        end_idx = start_idx + samples_per_frame
        traj_t = kspace_coords[start_idx:end_idx, :]
        trajs_per_frame.append(traj_t)

    # Step 5: Create INR model
    print("\n[Step 5] Creating INR model...")

    if enable_curriculum:
        # Use curriculum learning model
        model = ProgressiveHashINR_MRI(
            # Hash encoding: 5 core parameters
            L=L, F=F, log2T=log2T, N_min=N_min, b=b,

            # MLP parameters
            n_hidden_layers=n_hidden_layers,
            n_hidden_features=n_hidden_features,

            # Multi-decoder parameters
            n_decoders=n_decoders,

            # Other parameters
            n_frames=n_frames,
            output_scale=output_scale,

            # Curriculum learning parameters
            enable_curriculum=True,
            stabilization_end_percent=curriculum_stabilization_end,
            transition_end_percent=curriculum_transition_end,
            curriculum_schedule=curriculum_schedule,
            curriculum_min_levels=curriculum_min_levels
        ).to(device)
        print("Using ProgressiveHashINR_MRI with curriculum learning")
    else:
        # Use standard model
        model = HashINR_MRI(
            # Hash encoding: 5 core parameters
            L=L, F=F, log2T=log2T, N_min=N_min, b=b,

            # MLP parameters
            n_hidden_layers=n_hidden_layers,
            n_hidden_features=n_hidden_features,

            # Multi-decoder parameters
            n_decoders=n_decoders,

            # Other parameters
            n_frames=n_frames,
            output_scale=output_scale
        ).to(device)
        print("Using standard HashINR_MRI")

    print(f"Model parameters: {model.get_parameters_count()}")

    # Print hash encoding configuration
    print("\nHash Encoding Configuration:")
    config = model.get_hash_config_summary()
    for key, value in config.items():
        print(f"  {key}: {value}")

    # Step 6: Create NUFFT operators
    print("\n[Step 6] Creating NUFFT operators...")
    nufft_ops = []
    for t in range(T):
        nufft_op = RadialNUFFTOperator(
            im_size=image_size,
            n_coils=C,
            device=device,
            readout_length=R
        )
        nufft_op.set_trajectory(trajs_per_frame[t], angles[t:t+1, :])
        nufft_ops.append(nufft_op)

    # Step 7: Training
    print(f"\n[Step 7] Training INR for {n_epochs} epochs...")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Add learning rate scheduler if enabled
    scheduler = None
    if use_scheduler:
        eta_min = learning_rate * scheduler_eta_min_ratio
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=n_epochs,
            eta_min=eta_min
        )
        print(f"Using CosineAnnealingLR: {learning_rate:.2e} → {eta_min:.2e} over {n_epochs} epochs")
    else:
        print(f"Using constant learning rate: {learning_rate:.2e}")

    # Create combined loss function
    loss_fn = CombinedLoss(
        tv_weight=tv_weight,
        temporal_weight=temporal_weight,
        low_rank_weight=low_rank_weight,
        diversity_weight=diversity_weight,
        diversity_type=diversity_type,
        epsilon=epsilon,
        huber_delta=huber_delta
    )
    print("Using standard CombinedLoss with Huber pointwise normalized loss")
    if diversity_weight > 0 and n_decoders > 1:
        print(f"  Diversity regularization enabled: weight={diversity_weight:.2e}, type={diversity_type}")

    all_coords = create_image_coordinate_grid(*image_size, n_frames, device=device)
    loss_history = []

    for epoch in tqdm(range(n_epochs), desc="Training"):
        model.train()

        # Update curriculum learning progress
        if enable_curriculum:
            progress_percent = (epoch / n_epochs) * 100
            model.set_curriculum_progress(progress_percent)

        # Forward pass
        full_output = model(all_coords).float()

        # Handle multi-decoder output
        if hasattr(model, 'n_decoders') and model.n_decoders > 1:
            # Multi-decoder: full_output shape is (n_decoders, N, 2)
            # Compute loss for each decoder separately and average
            total_loss = 0
            loss_dict_sum = {}
            decoder_losses = []  # Track individual decoder losses

            for decoder_idx in range(model.n_decoders):
                # Get output from this decoder
                decoder_output = full_output[decoder_idx]  # (N, 2)
                decoder_output_reshaped = decoder_output.reshape(n_frames, *image_size, 2)
                decoder_image = torch.view_as_complex(decoder_output_reshaped.contiguous())

                # Apply coil sensitivity
                decoder_multicoil = decoder_image.unsqueeze(1) * coil_sens.unsqueeze(0)

                # Compute k-space predictions frame by frame to save memory
                decoder_kspace_list = []
                for t in range(n_frames):
                    predicted_kspace_t = nufft_ops[t](decoder_multicoil[t])
                    decoder_kspace_list.append(predicted_kspace_t)

                # Compute loss for this decoder
                decoder_loss, decoder_loss_dict = loss_fn(
                    decoder_kspace_list, kspace_values_per_frame, decoder_image, decoder_outputs=None
                )

                total_loss += decoder_loss
                decoder_losses.append(decoder_loss.item())

                # Accumulate loss components
                for key, value in decoder_loss_dict.items():
                    if key not in loss_dict_sum:
                        loss_dict_sum[key] = 0
                    loss_dict_sum[key] += value

                # Free memory immediately after each decoder
                del decoder_output, decoder_output_reshaped, decoder_image
                del decoder_multicoil, decoder_kspace_list, decoder_loss
                torch.cuda.empty_cache()

            # Sum the losses across decoders (original behavior)
            loss = total_loss  # Sum instead of average
            loss_dict = {k: v / model.n_decoders for k, v in loss_dict_sum.items()}

            # Add diversity regularization (computed once for all decoders)
            if diversity_weight > 0:
                diversity_loss_val = loss_fn.diversity_loss(full_output)
                loss = loss + diversity_weight * diversity_loss_val
                loss_dict['diversity_loss'] = diversity_loss_val.item()
                loss_dict['total_loss'] = loss.item()

            # For visualization, use the mean of all decoders
            full_output_mean = full_output.mean(dim=0)  # (N, 2)
            full_output_reshaped = full_output_mean.reshape(n_frames, *image_size, 2)
            full_image = torch.view_as_complex(full_output_reshaped.contiguous())

        else:
            # Single decoder: original behavior
            full_output_reshaped = full_output.reshape(n_frames, *image_size, 2)
            full_image = torch.view_as_complex(full_output_reshaped.contiguous())

            # Apply coil sensitivity
            multicoil_images = full_image.unsqueeze(1) * coil_sens.unsqueeze(0)

            # Compute k-space predictions for all frames
            predicted_kspace_list = []

            for t in range(n_frames):
                predicted_kspace_t = nufft_ops[t](multicoil_images[t])
                predicted_kspace_list.append(predicted_kspace_t)

            # Compute loss using the combined loss function
            loss, loss_dict = loss_fn(predicted_kspace_list, kspace_values_per_frame, full_image, decoder_outputs=None)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()  # Update learning rate

        loss_history.append(loss.item())

        # Clear intermediate tensors to save memory
        del full_output
        if hasattr(model, 'n_decoders') and model.n_decoders > 1:
            if 'decoder_multicoil' in locals():
                del decoder_multicoil
            if 'decoder_kspace_list' in locals():
                del decoder_kspace_list
        torch.cuda.empty_cache()

        if (epoch + 1) % 10 == 0:
            # Print detailed loss breakdown
            loss_str = f"Epoch {epoch+1}/{n_epochs}, Total: {loss.item():.6e}"
            if 'data_loss' in loss_dict:
                loss_str += f", Data: {loss_dict['data_loss']:.6e}"
            if 'tv_loss' in loss_dict:
                loss_str += f", TV: {loss_dict['tv_loss']:.6e}"
            if 'temporal_loss' in loss_dict:
                loss_str += f", Temporal: {loss_dict['temporal_loss']:.6e}"
            if 'low_rank_loss' in loss_dict:
                loss_str += f", LowRank: {loss_dict['low_rank_loss']:.6e}"

            # Show per-head loss variance for multi-decoder
            if hasattr(model, 'n_decoders') and model.n_decoders > 1 and 'decoder_losses' in locals():
                loss_std = np.std(decoder_losses)
                loss_str += f" | Heads std: {loss_std:.6e}"
                if loss_std > loss.item() * 0.5:  # Warning if variance is too high
                    loss_str += " ⚠️"

            # Add curriculum learning info
            if enable_curriculum:
                curriculum_info = model.get_curriculum_info()
                active_levels = curriculum_info['active_levels']
                stage = model.curriculum_scheduler.get_current_stage(progress_percent)
                loss_str += f" | CL: {active_levels:.1f}/{L} levels ({stage})"

            print(loss_str)

    # Step 8: Generate reconstruction
    print("\n[Step 8] Generating final reconstruction...")
    model.eval()
    with torch.no_grad():
        full_output = model(all_coords).float()

        # Handle multi-decoder output
        if hasattr(model, 'n_decoders') and model.n_decoders > 1:
            # Multi-decoder: full_output shape is (n_decoders, N, 2)
            print(f"Multi-decoder mode: {model.n_decoders} heads")

            # Store individual decoder outputs
            decoder_images_list = []
            for decoder_idx in range(model.n_decoders):
                decoder_output = full_output[decoder_idx]  # (N, 2)
                decoder_output_reshaped = decoder_output.reshape(n_frames, *image_size, 2)
                decoder_image = torch.view_as_complex(decoder_output_reshaped.contiguous())
                decoder_images = decoder_image.cpu().numpy()
                # Transpose to match GT/GRASP format: (T, H, W) -> (H, W, T)
                decoder_images = np.transpose(decoder_images, (1, 2, 0))  # (H, W, T)
                decoder_images_list.append(decoder_images)

            # Ensemble strategy: 'mean', 'weighted', 'median', or 'topk'
            ensemble_strategy = 'mean'  # Change this to switch strategies
            top_k = 3  # For 'topk' strategy: use best K decoders

            if ensemble_strategy == 'topk':
                # Select top-K best decoders based on sharpness
                from scipy import ndimage
                decoder_scores = []
                for decoder_images in decoder_images_list:
                    laplacian = ndimage.laplace(np.abs(decoder_images))
                    sharpness = np.var(laplacian)
                    decoder_scores.append(sharpness)

                # Get indices of top-K decoders
                top_indices = np.argsort(decoder_scores)[-top_k:]
                selected_decoders = [decoder_images_list[i] for i in top_indices]
                inr_images = np.mean(selected_decoders, axis=0)
                print(f"Using top-{top_k} ensemble - selected heads: {top_indices.tolist()}")
                print(f"Scores: {[decoder_scores[i] for i in top_indices]}")

            elif ensemble_strategy == 'median':
                # Median is robust to outliers
                inr_images = np.median(decoder_images_list, axis=0)
                print(f"Using median ensemble (robust to outliers)")

            elif ensemble_strategy == 'weighted':
                # Quality-weighted ensemble using k-space consistency
                decoder_weights = []
                for decoder_idx, decoder_images in enumerate(decoder_images_list):
                    # Compute k-space consistency as quality metric
                    decoder_images_t = np.transpose(decoder_images, (2, 0, 1))  # (T, H, W)
                    decoder_tensor = torch.from_numpy(decoder_images_t).to(device)

                    # Apply coil sensitivity and compute k-space error
                    multicoil = decoder_tensor.unsqueeze(1) * coil_sens.unsqueeze(0)
                    kspace_error = 0
                    for t in range(n_frames):
                        pred_kspace = nufft_ops[t](multicoil[t])
                        error = torch.abs(pred_kspace - kspace_values_per_frame[t]).mean()
                        kspace_error += error.item()

                    # Lower error = higher quality = higher weight
                    quality_score = 1.0 / (kspace_error + 1e-6)
                    decoder_weights.append(quality_score)

                decoder_weights = np.array(decoder_weights)
                decoder_weights = decoder_weights / decoder_weights.sum()

                inr_images = np.zeros_like(decoder_images_list[0])
                for i, decoder_images in enumerate(decoder_images_list):
                    inr_images += decoder_weights[i] * decoder_images

                print(f"Using k-space weighted ensemble - weights: {decoder_weights}")

            else:  # 'mean'
                inr_images = np.mean(decoder_images_list, axis=0)
                print(f"Using mean ensemble")

            # Compute uncertainty (std)
            inr_uncertainty = np.std(decoder_images_list, axis=0)

            print(f"Ensemble reconstruction shape: {inr_images.shape}")
            print(f"Ensemble magnitude range: [{np.abs(inr_images).min():.4f}, {np.abs(inr_images).max():.4f}]")
            print(f"Uncertainty (std) range: [{np.abs(inr_uncertainty).min():.4f}, {np.abs(inr_uncertainty).max():.4f}]")

        else:
            # Single decoder: original behavior
            full_output_reshaped = full_output.reshape(n_frames, *image_size, 2)
            full_image = torch.view_as_complex(full_output_reshaped.contiguous())
            inr_images = full_image.cpu().numpy()
            # Transpose to match GT/GRASP format: (T, H, W) -> (H, W, T)
            inr_images = np.transpose(inr_images, (1, 2, 0))  # (H, W, T)
            decoder_images_list = None
            inr_uncertainty = None

            print(f"INR reconstruction shape: {inr_images.shape}")
            print(f"INR magnitude range: [{np.abs(inr_images).min():.4f}, {np.abs(inr_images).max():.4f}]")

    # Step 9: Apply post-processing (same as train_and_compare.py)
    print("\n[Step 9] Applying post-processing...")
    crop_ns = PATIENTS_HEART_LOCATION[chosen_patient]
    improc = BeforeLinRegNormalizer(gt_images, crop_ns)

    if chosen_patient in correctFlip and not correctFlip[chosen_patient]:
        improc = Flipper(improc, axis=0)

    gt_proc = improc.process(gt_images)
    grasp_proc = improc.process(grasp_images)
    inr_proc = improc.process(inr_images)

    print(f"Processed GT shape: {gt_proc.shape}")
    print(f"Processed GRASP shape: {grasp_proc.shape}")
    print(f"Processed INR shape: {inr_proc.shape}")

    # Step 10: Calculate metrics using unified evaluation
    print("\n[Step 10] Calculating metrics...")

    from utils.evaluation import evaluate_multiple_reconstructions

    # Prepare reconstructions dictionary
    reconstructions = {'GRASP': grasp_images}

    # Add individual decoder outputs if multi-decoder mode
    if decoder_images_list is not None and len(decoder_images_list) > 1:
        for decoder_idx, decoder_images in enumerate(decoder_images_list):
            reconstructions[f'INR_Head{decoder_idx+1}'] = decoder_images

    # Add ensemble reconstruction
    reconstructions['INR_Ensemble'] = inr_images

    all_metrics = evaluate_multiple_reconstructions(
        gt_images=gt_images,
        reconstructions=reconstructions,
        patient_name=chosen_patient,
        verbose=True
    )

    metrics_grasp = all_metrics['GRASP']

    # Print individual decoder metrics if multi-decoder mode
    if decoder_images_list is not None and len(decoder_images_list) > 1:
        print("\n" + "="*80)
        print("Individual Decoder Head Metrics:")
        print("="*80)
        for decoder_idx in range(len(decoder_images_list)):
            head_name = f'INR_Head{decoder_idx+1}'
            metrics_head = all_metrics[head_name]
            print(f"\n{head_name}:")
            print(f"  PSNR: {metrics_head['psnr']:.4f} dB")
            print(f"  SSIM: {metrics_head['ssim']:.4f}")
            if 'temporal_fsim' in metrics_head:
                print(f"  Temporal FSIM: {metrics_head['temporal_fsim']:.4f}")

        # Compute diversity metrics
        print("\n" + "="*80)
        print("Diversity Metrics:")
        print("="*80)
        psnr_values = [all_metrics[f'INR_Head{i+1}']['psnr'] for i in range(len(decoder_images_list))]
        ssim_values = [all_metrics[f'INR_Head{i+1}']['ssim'] for i in range(len(decoder_images_list))]
        print(f"  PSNR std: {np.std(psnr_values):.4f} dB")
        print(f"  SSIM std: {np.std(ssim_values):.4f}")
        print(f"  Mean uncertainty (std): {np.abs(inr_uncertainty).mean():.6f}")

    # Ensemble metrics
    print("\n" + "="*80)
    print("Ensemble Metrics (Final Result):")
    print("="*80)
    metrics_inr = all_metrics['INR_Ensemble']
    print(f"  PSNR: {metrics_inr['psnr']:.4f} dB")
    print(f"  SSIM: {metrics_inr['ssim']:.4f}")
    if 'temporal_fsim' in metrics_inr:
        print(f"  Temporal FSIM: {metrics_inr['temporal_fsim']:.4f}")
    print("="*80)

    # Step 11: Visualization with GT comparison
    print("\n[Step 11] Creating comparison visualization...")
    output_dir = Path('./quick_test_results')
    output_dir.mkdir(exist_ok=True)

    # Select 2 frames to visualize (systole and diastole)
    frame_indices = [6, 22]  # Frame 7 (systole) and Frame 23 (diastole)
    frame_labels = ['systole', 'diastole']

    # Normalize for visualization (same as train_and_compare.py)
    vmax = np.abs(gt_proc).max()
    saturation = 0.4
    DISPLAY_MARGIN = 10  # Crop margin to match generate_figures.py

    m = DISPLAY_MARGIN
    gt_vis = np.clip(np.abs(gt_proc) / (saturation * vmax), 0, 1)[m:-m, m:-m, :]
    grasp_vis = np.clip(np.abs(grasp_proc) / (saturation * vmax), 0, 1)[m:-m, m:-m, :]
    inr_vis = np.clip(np.abs(inr_proc) / (saturation * vmax), 0, 1)[m:-m, m:-m, :]

    # Process uncertainty if available
    if inr_uncertainty is not None:
        uncertainty_proc = improc.process(inr_uncertainty)
        uncertainty_vis = np.clip(np.abs(uncertainty_proc) / (saturation * vmax), 0, 1)[m:-m, m:-m, :]

    # -----------------------------------------------------------------------
    # Find best frames by per-frame PSNR and SSIM
    # -----------------------------------------------------------------------
    n_vis_frames = gt_proc.shape[2]
    data_range_vis = np.abs(gt_proc).max() - np.abs(gt_proc).min()
    if data_range_vis == 0:
        data_range_vis = 1.0

    per_frame_psnr = []
    per_frame_ssim = []
    for _t in range(n_vis_frames):
        gt_t   = np.abs(gt_proc[:, :, _t])
        inr_t  = np.abs(inr_proc[:, :, _t])
        mse_t  = np.mean((gt_t - inr_t) ** 2)
        psnr_t = 20 * np.log10(data_range_vis / np.sqrt(mse_t)) if mse_t > 0 else float('inf')
        per_frame_psnr.append(psnr_t)
        ssim_t = _ssim_2d_simple(gt_t, inr_t, data_range_vis)
        per_frame_ssim.append(ssim_t)

    best_psnr_idx = int(np.argmax(per_frame_psnr))
    best_ssim_idx = int(np.argmax(per_frame_ssim))

    print(f"\nPer-frame best results:")
    print(f"  Best PSNR: frame {best_psnr_idx + 1}  ({per_frame_psnr[best_psnr_idx]:.4f} dB)")
    print(f"  Best SSIM: frame {best_ssim_idx + 1}  ({per_frame_ssim[best_ssim_idx]:.4f})")

    # Append best-PSNR / best-SSIM frames to the visualisation list
    # (only if they are not already included)
    extra_indices = []
    extra_labels  = []
    if best_psnr_idx not in frame_indices:
        extra_indices.append(best_psnr_idx)
        extra_labels.append(f'best_psnr_frame{best_psnr_idx + 1}')
    if best_ssim_idx not in frame_indices and best_ssim_idx not in extra_indices:
        extra_indices.append(best_ssim_idx)
        extra_labels.append(f'best_ssim_frame{best_ssim_idx + 1}')

    frame_indices = frame_indices + extra_indices
    frame_labels  = frame_labels  + extra_labels
    # -----------------------------------------------------------------------

    # Save individual frames at high resolution (DPI=300)
    print(f"Saving individual frames at 300 DPI...")
    for frame_idx, phase_label in zip(frame_indices, frame_labels):
        frame_num = frame_idx + 1

        # Determine filename prefix
        if exp_id is not None:
            prefix = f'exp{exp_id:05d}'
        else:
            prefix = f'{chosen_patient}_{sub_spokes_per_frame}spf'

        # Save GT
        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        ax.imshow(gt_vis[:, :, frame_idx], cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_dir / f'{prefix}_frame{frame_num}_{phase_label}_GT.png',
                    dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Save INR
        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        ax.imshow(inr_vis[:, :, frame_idx], cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_dir / f'{prefix}_frame{frame_num}_{phase_label}_INR.png',
                    dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Save Error map
        error_map = np.abs(gt_vis[:, :, frame_idx] - inr_vis[:, :, frame_idx])
        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        ax.imshow(error_map, cmap='YlGn', vmin=0, vmax=0.1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_dir / f'{prefix}_frame{frame_num}_{phase_label}_error.png',
                    dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()

        # Save Uncertainty map (if available)
        if inr_uncertainty is not None:
            fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
            ax.imshow(uncertainty_vis[:, :, frame_idx], cmap='Blues', vmin=0, vmax=uncertainty_vis.max())
            ax.axis('off')
            plt.tight_layout(pad=0)
            plt.savefig(output_dir / f'{prefix}_frame{frame_num}_{phase_label}_uncertainty.png',
                        dpi=300, bbox_inches='tight', pad_inches=0)
            plt.close()

        print(f"  Saved frame {frame_num} ({phase_label}): GT, INR, Error" +
              (", Uncertainty" if inr_uncertainty is not None else ""))

    # -----------------------------------------------------------------------
    # Save temporal-mean images (reflects how global PSNR/SSIM are computed)
    # -----------------------------------------------------------------------
    print(f"\nSaving temporal-mean images (all-frame average)...")
    gt_mean_vis   = np.mean(gt_vis,   axis=2)   # (H, W)
    inr_mean_vis  = np.mean(inr_vis,  axis=2)
    error_mean_vis = np.abs(gt_mean_vis - inr_mean_vis)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    ax.imshow(gt_mean_vis, cmap='gray', vmin=0, vmax=1)
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(output_dir / f'{prefix}_mean_GT.png',
                dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    ax.imshow(inr_mean_vis, cmap='gray', vmin=0, vmax=1)
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(output_dir / f'{prefix}_mean_INR.png',
                dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    ax.imshow(error_mean_vis, cmap='YlGn', vmin=0, vmax=0.1)
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(output_dir / f'{prefix}_mean_error.png',
                dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    if inr_uncertainty is not None:
        uncertainty_mean_vis = np.mean(uncertainty_vis, axis=2)
        fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
        ax.imshow(uncertainty_mean_vis, cmap='Blues', vmin=0, vmax=uncertainty_vis.max())
        ax.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(output_dir / f'{prefix}_mean_uncertainty.png',
                    dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()

    print(f"  Saved temporal-mean: GT, INR, Error" +
          (", Uncertainty" if inr_uncertainty is not None else ""))
    # -----------------------------------------------------------------------

    # Save x-t profile (time-space profile)
    print(f"\nSaving x-t time-space profiles at 300 DPI...")
    # Define ROI for systole phase to determine cut position
    PAPILLARY_ROI = {
        'systole': [48, 70, 65, 65],  # [x, y, w, h]
        'diastole': [47, 68, 68, 68],
    }
    roi_s = PAPILLARY_ROI['systole']
    cut_col = roi_s[0] + int(roi_s[2] * 0.65)

    # Extract x-t profiles
    gt_xt = gt_vis[:, cut_col, :].T
    inr_xt = inr_vis[:, cut_col, :].T
    error_xt = np.abs(gt_xt - inr_xt)

    # Determine filename prefix
    if exp_id is not None:
        prefix = f'exp{exp_id:05d}'
    else:
        prefix = f'{chosen_patient}_{sub_spokes_per_frame}spf'

    # Save GT x-t profile
    fig, ax = plt.subplots(figsize=(6, 1.5), dpi=300)
    ax.imshow(gt_xt, cmap='gray', vmin=0, vmax=1, aspect='auto')
    for spine in ax.spines.values():
        spine.set_edgecolor('skyblue')
        spine.set_linestyle('--')
        spine.set_linewidth(5)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    plt.tight_layout(pad=0)
    plt.savefig(output_dir / f'{prefix}_xt_profile_GT.png',
                dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    # Save INR x-t profile
    fig, ax = plt.subplots(figsize=(6, 1.5), dpi=300)
    ax.imshow(inr_xt, cmap='gray', vmin=0, vmax=1, aspect='auto')
    for spine in ax.spines.values():
        spine.set_edgecolor('skyblue')
        spine.set_linestyle('--')
        spine.set_linewidth(5)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    plt.tight_layout(pad=0)
    plt.savefig(output_dir / f'{prefix}_xt_profile_INR.png',
                dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    # Save x-t error profile
    fig, ax = plt.subplots(figsize=(6, 1.5), dpi=300)
    ax.imshow(error_xt, cmap='YlGn', vmin=0, vmax=0.1, aspect='auto')
    for spine in ax.spines.values():
        spine.set_edgecolor('skyblue')
        spine.set_linestyle('--')
        spine.set_linewidth(7)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    plt.tight_layout(pad=0)
    plt.savefig(output_dir / f'{prefix}_xt_profile_error.png',
                dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    print(f"  Saved x-t profiles: GT, INR, Error")

    # Plot loss curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(loss_history)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'Training Loss - {chosen_patient} ({sub_spokes_per_frame} spokes/frame)')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # Generate filename with exp_id if provided
    if exp_id is not None:
        loss_path = output_dir / f'exp{exp_id:05d}_loss.png'
    else:
        loss_path = output_dir / f'quick_test_loss_{chosen_patient}_{sub_spokes_per_frame}spf_{n_epochs}epochs.png'
    plt.savefig(loss_path, dpi=150, bbox_inches='tight')
    print(f"Saved loss curve to {loss_path}")
    plt.close()

    # Summary
    print("\n" + "=" * 80)
    print("Quick Test Summary")
    print("=" * 80)
    print(f"✓ Patient: {chosen_patient}")
    print(f"✓ Undersampling: {sub_spokes_per_frame} spokes/frame ({sub_spokes_per_frame/196*100:.1f}% of full sampling)")
    print(f"✓ Training epochs: {n_epochs}")
    print(f"✓ Final loss: {loss_history[-1]:.6e}")
    print(f"✓ Reconstruction shape: {inr_proc.shape}")

    if decoder_images_list is not None and len(decoder_images_list) > 1:
        print(f"\n✓ Multi-Decoder: {len(decoder_images_list)} heads")
        print(f"   Mean uncertainty: {np.abs(inr_uncertainty).mean():.6f}")

        # Process uncertainty the same way as images
        uncertainty_proc = improc.process(inr_uncertainty)

        # Calculate uncertainty calibration metrics
        from utils.metrics import calculate_uncertainty_metrics, calculate_ece_curve
        # Apply the same post-processing to each decoder sample so they are
        # aligned with gt_proc before computing ECE
        decoder_images_proc = [improc.process(img) for img in decoder_images_list]
        uncertainty_metrics = calculate_uncertainty_metrics(
            gt_proc, inr_proc, uncertainty_proc,
            decoder_images_list=decoder_images_proc
        )
        print(f"\n✓ Uncertainty Calibration Metrics:")
        print(f"   NLL:            {uncertainty_metrics['nll']:.4f} (lower is better)")
        if 'ece_raw' in uncertainty_metrics:
            print(f"   ECE (raw):      {uncertainty_metrics['ece_raw']:.4f} (lower is better)")
            print(f"   Temperature T*: {uncertainty_metrics['temperature']:.2f}")
            print(f"   ECE (calib):    {uncertainty_metrics['ece_calibrated']:.4f} (lower is better)")

        # Plot reliability curve (paper-ready)
        if len(decoder_images_proc) > 1 and 'ece_raw' in uncertainty_metrics:
            T_opt = uncertainty_metrics['temperature']
            _, tc, ac_cal  = calculate_ece_curve(gt_proc, decoder_images_proc, temperature=T_opt)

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
            reliability_path = output_dir / f'{prefix}_reliability_curve.png'
            plt.savefig(reliability_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   Reliability curve saved to {reliability_path}")

        # Uncertainty-error scatter (paper-ready)
        if uncertainty_proc is not None:
            from scipy.stats import spearmanr
            err_all = np.abs(np.abs(gt_proc) - np.abs(inr_proc)).ravel()
            std_all = np.abs(uncertainty_proc).ravel()

            rng    = np.random.default_rng(0)
            n_plot = min(5_000, len(err_all))
            idx    = rng.choice(len(err_all), size=n_plot, replace=False)
            x = std_all[idx];  y = err_all[idx]

            rho, pval = spearmanr(std_all, err_all)
            xmax = np.percentile(std_all, 99)
            ymax = np.percentile(err_all, 99)

            fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
            ax.scatter(x, y, s=10, color='#2196F3', alpha=0.3, linewidths=0)
            ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
            ax.tick_params(labelleft=False, labelbottom=False,
                           left=False, bottom=False, top=False, right=False)
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.grid(True, alpha=0.2, linewidth=0.5)
            ax.set_title(f'ρ = {rho:.3f}', fontsize=16, fontweight='bold', pad=6)
            plt.tight_layout(pad=0.5)
            scatter_path = output_dir / f'{prefix}_uncertainty_error_scatter.png'
            plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   Uncertainty-error scatter (ρ={rho:.3f}) saved to {scatter_path}")

    print(f"\n✓ GRASP Metrics:")
    print(f"   PSNR: {metrics_grasp['psnr']:.2f} dB")
    print(f"   SSIM: {metrics_grasp['ssim']:.4f}")
    print(f"\n✓ INR Ensemble Metrics:")
    print(f"   PSNR: {metrics_inr['psnr']:.2f} dB")
    print(f"   SSIM: {metrics_inr['ssim']:.4f}")
    print(f"\n✓ Output saved to: {output_dir}")
    print("=" * 80)

    # Prepare return dictionary
    return_dict = {
        'gt_images': gt_proc,
        'grasp_images': grasp_proc,
        'inr_images': inr_proc,
        'loss_history': loss_history,
        'model': model,
        'metrics_grasp': metrics_grasp,
        'metrics_inr': metrics_inr
    }

    # Add multi-decoder specific outputs
    if decoder_images_list is not None and len(decoder_images_list) > 1:
        return_dict['decoder_images_list'] = decoder_images_list
        return_dict['inr_uncertainty'] = inr_uncertainty
        return_dict['decoder_metrics'] = {
            f'head{i+1}': all_metrics[f'INR_Head{i+1}']
            for i in range(len(decoder_images_list))
        }
        # Add uncertainty calibration metrics (use processed uncertainty)
        from utils.metrics import calculate_uncertainty_metrics
        uncertainty_proc = improc.process(inr_uncertainty)
        decoder_images_proc = [improc.process(img) for img in decoder_images_list]
        return_dict['uncertainty_metrics'] = calculate_uncertainty_metrics(
            gt_proc, inr_proc, uncertainty_proc,
            decoder_images_list=decoder_images_proc
        )

    return return_dict


