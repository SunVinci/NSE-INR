"""
Main Training Script for INR-based MRI Reconstruction
=====================================================

All tunable parameters are centralized here for easy adjustment.
"""

from quick_test_inr import quick_test_inr

# ============================================================================
# MAIN CONFIGURATION - Adjust these parameters for your experiments
# ============================================================================

# ----------------------------------------------------------------------------
# Data Configuration
# ----------------------------------------------------------------------------
CHOSEN_PATIENT = 'P01'              # Patient ID: 'P01', 'P02', 'P03', etc.
SUB_SPOKES_PER_FRAME = 64           # Undersampling: 8, 16, 32, 64, 196

# ----------------------------------------------------------------------------
# Training Configuration
# ----------------------------------------------------------------------------
N_EPOCHS = 75                      # Total training epochs
LEARNING_RATE = 0.00898                # Learning rate for Adam optimizer

# ----------------------------------------------------------------------------
# Hash Encoding Configuration (5 core parameters)
# ----------------------------------------------------------------------------
L = 12                              # Number of levels (higher = more detail)
F = 4                               # Features per level (higher = more capacity)
LOG2T = 21                          # Log2 hash table size (higher = more memory)
N_MIN = 4                           # Minimum resolution (coarsest level)
B = 1.6                             # Growth factor between levels

# ----------------------------------------------------------------------------
# MLP Configuration
# ----------------------------------------------------------------------------
N_HIDDEN_LAYERS = 2                 # Number of hidden layers
N_HIDDEN_FEATURES = 128              # Hidden layer width
OUTPUT_SCALE = 1.0                   # Output scaling factor (1.0 for normalized data)

# ----------------------------------------------------------------------------
# Multi-Decoder Configuration (for uncertainty estimation)
# ----------------------------------------------------------------------------
N_DECODERS = 4                      # Number of decoder heads (1=standard, >1=multi-decoder)
DIVERSITY_WEIGHT = 1e-5              # Null-space diversity weight for multi-decoder (0 = disabled)
DIVERSITY_TYPE = 'variance'         # Diversity measure: 'variance', 'pairwise', 'determinant'

# ----------------------------------------------------------------------------
# Loss Function Configuration
# ----------------------------------------------------------------------------
TV_WEIGHT = 0.00355                        # Total Variation weight (0 = disabled)
TEMPORAL_WEIGHT = 0.1                  # Temporal smoothness (关闭以保留高频细节)
LOW_RANK_WEIGHT = 4.346e-4                  # Temporal low-rank (关闭以保留高频细节)
EPSILON = 1e-5                       # Epsilon for numerical stability in loss
HUBER_DELTA = 4.755                    # Huber loss threshold 
# ----------------------------------------------------------------------------
# Curriculum Learning Configuration
# ----------------------------------------------------------------------------
ENABLE_CURRICULUM = True             # Enable curriculum learning (True/False)

# Curriculum parameters (only used if ENABLE_CURRICULUM = True)
CURRICULUM_STABILIZATION_END = 30    # Stabilization stage ends at this % (0-100)
CURRICULUM_TRANSITION_END = 60       # Transition stage ends at this % (延长过渡期)
CURRICULUM_SCHEDULE = 'cosine'       # Schedule: 'linear', 'exponential', 'cosine'
CURRICULUM_MIN_LEVELS = 4            # Minimum levels during stabilization (1-L)

# ----------------------------------------------------------------------------
# Learning Rate Scheduler Configuration
# ----------------------------------------------------------------------------
USE_SCHEDULER = True                 # Enable learning rate scheduler (True/False)
SCHEDULER_ETA_MIN_RATIO = 0.356       # Minimum LR ratio (e.g., 0.01 = 1% of initial LR)

# ----------------------------------------------------------------------------
# Experiment Configuration
# ----------------------------------------------------------------------------
EXP_ID = None                        # Experiment ID for file naming (None or integer)

# ----------------------------------------------------------------------------
# System Configuration
# ----------------------------------------------------------------------------
DEVICE = 'cuda'                     # Device: 'cuda' or 'cpu'

# ============================================================================
# RUN TRAINING
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("INR-based MRI Reconstruction - Training")
    print("="*80)

    # Print configuration summary
    print("\n📋 Configuration Summary:")
    print(f"  Patient: {CHOSEN_PATIENT}")
    print(f"  Undersampling: {SUB_SPOKES_PER_FRAME} spokes/frame")
    print(f"  Epochs: {N_EPOCHS}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Hash Encoding: L={L}, F={F}, log2T={LOG2T}, N_min={N_MIN}, b={B}")
    print(f"  MLP: {N_HIDDEN_LAYERS} layers × {N_HIDDEN_FEATURES} neurons")
    print(f"  Multi-Decoder: {N_DECODERS} head(s)")
    if N_DECODERS > 1 and DIVERSITY_WEIGHT > 0:
        print(f"    └─ Diversity: weight={DIVERSITY_WEIGHT:.2e}, type={DIVERSITY_TYPE}")
    print(f"  LR Scheduler: {'ENABLED' if USE_SCHEDULER else 'DISABLED'}")
    if USE_SCHEDULER:
        print(f"    └─ CosineAnnealingLR: {LEARNING_RATE:.2e} → {LEARNING_RATE * SCHEDULER_ETA_MIN_RATIO:.2e}")
    print(f"  Curriculum Learning: {'ENABLED' if ENABLE_CURRICULUM else 'DISABLED'}")
    if ENABLE_CURRICULUM:
        print(f"    └─ Stages: 0-{CURRICULUM_STABILIZATION_END}% (stab), "
              f"{CURRICULUM_STABILIZATION_END}-{CURRICULUM_TRANSITION_END}% (trans), "
              f"{CURRICULUM_TRANSITION_END}-100% (fine-tune)")
    print("="*80 + "\n")

    # Run training
    quick_test_inr(
        # Data parameters
        chosen_patient=CHOSEN_PATIENT,
        sub_spokes_per_frame=SUB_SPOKES_PER_FRAME,

        # Training parameters
        n_epochs=N_EPOCHS,
        learning_rate=LEARNING_RATE,

        # Hash encoding parameters
        L=L,
        F=F,
        log2T=LOG2T,
        N_min=N_MIN,
        b=B,

        # MLP parameters
        n_hidden_layers=N_HIDDEN_LAYERS,
        n_hidden_features=N_HIDDEN_FEATURES,
        output_scale=OUTPUT_SCALE,

        # Multi-decoder parameters
        n_decoders=N_DECODERS,

        # Loss function parameters
        tv_weight=TV_WEIGHT,
        temporal_weight=TEMPORAL_WEIGHT,
        low_rank_weight=LOW_RANK_WEIGHT,
        diversity_weight=DIVERSITY_WEIGHT,
        diversity_type=DIVERSITY_TYPE,
        epsilon=EPSILON,
        huber_delta=HUBER_DELTA,

        # Learning rate scheduler parameters
        use_scheduler=USE_SCHEDULER,
        scheduler_eta_min_ratio=SCHEDULER_ETA_MIN_RATIO,

        # Curriculum learning parameters
        enable_curriculum=ENABLE_CURRICULUM,
        curriculum_stabilization_end=CURRICULUM_STABILIZATION_END,
        curriculum_transition_end=CURRICULUM_TRANSITION_END,
        curriculum_schedule=CURRICULUM_SCHEDULE,
        curriculum_min_levels=CURRICULUM_MIN_LEVELS,

        # Experiment parameters
        exp_id=EXP_ID,

        # System parameters
        device=DEVICE
    )

    print("\n" + "="*80)
    print("✓ Training completed!")
    print("="*80)
