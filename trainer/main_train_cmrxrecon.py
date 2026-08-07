"""
INR MRI Reconstruction - CMRxRecon2023 入口

与 main_train.py 结构相同，数据来源改为 CMRxRecon 模拟径向采样。
"""

from quick_test_inr import quick_test_inr_cmrxrecon

# ============================================================================
# 数据配置
# ============================================================================
PATIENT          = 'P112'
VIEW             = 'cine_sax'   # 'cine_sax' 或 'cine_lax'
SLICE_IDX        = 0
N_FULL_SPOKES    = 360          # 全密度径向 spoke 数（模拟采样基础）
SUB_SPOKES_PER_FRAME = 34       # 欠采样 spoke 数（加速倍数 ≈ 10x）

# ============================================================================
# 训练配置
# ============================================================================
N_EPOCHS      = 100
LEARNING_RATE = 0.001

# ============================================================================
# Hash Encoding 配置
# ============================================================================
L      = 12
F      = 4
LOG2T  = 21
N_MIN  = 4
B      = 1.5

# ============================================================================
# MLP 配置
# ============================================================================
N_HIDDEN_LAYERS   = 2
N_HIDDEN_FEATURES = 128
OUTPUT_SCALE      = 1.0

# ============================================================================
# Multi-Decoder 配置
# ============================================================================
N_DECODERS      = 4
DIVERSITY_WEIGHT = 3.6e-6
DIVERSITY_TYPE   = 'variance'

# ============================================================================
# 损失函数配置
# ============================================================================
TV_WEIGHT       = 2.6e-9
TEMPORAL_WEIGHT = 3.6e-5
LOW_RANK_WEIGHT = 1.8e-4
EPSILON         = 5e-6
HUBER_DELTA     = 2.7

# ============================================================================
# Curriculum Learning 配置
# ============================================================================
ENABLE_CURRICULUM          = True
CURRICULUM_STABILIZATION_END = 15
CURRICULUM_TRANSITION_END    = 80
CURRICULUM_SCHEDULE          = 'cosine'
CURRICULUM_MIN_LEVELS        = 4

# ============================================================================
# 学习率调度
# ============================================================================
USE_SCHEDULER           = True
SCHEDULER_ETA_MIN_RATIO = 0.07

# ============================================================================
# 系统配置
# ============================================================================
DEVICE = 'cuda'
EXP_ID = None

# ============================================================================
# 运行
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("INR MRI Reconstruction - CMRxRecon2023")
    print("=" * 80)
    print(f"  Patient:  {PATIENT}  |  View: {VIEW}  |  Slice: {SLICE_IDX}")
    print(f"  Radial:   {N_FULL_SPOKES} full spokes -> {SUB_SPOKES_PER_FRAME} spokes/frame")
    print(f"  Epochs:   {N_EPOCHS}  |  LR: {LEARNING_RATE}")
    print(f"  Hash:     L={L}, F={F}, log2T={LOG2T}, N_min={N_MIN}, b={B}")
    print(f"  MLP:      {N_HIDDEN_LAYERS} x {N_HIDDEN_FEATURES}")
    print("=" * 80 + "\n")

    quick_test_inr_cmrxrecon(
        # 数据参数
        patient=PATIENT,
        view=VIEW,
        slice_idx=SLICE_IDX,
        n_full_spokes=N_FULL_SPOKES,
        sub_spokes_per_frame=SUB_SPOKES_PER_FRAME,

        # 训练参数
        n_epochs=N_EPOCHS,
        learning_rate=LEARNING_RATE,

        # Hash encoding
        L=L, F=F, log2T=LOG2T, N_min=N_MIN, b=B,

        # MLP
        n_hidden_layers=N_HIDDEN_LAYERS,
        n_hidden_features=N_HIDDEN_FEATURES,
        output_scale=OUTPUT_SCALE,

        # Multi-decoder
        n_decoders=N_DECODERS,

        # 损失函数
        tv_weight=TV_WEIGHT,
        temporal_weight=TEMPORAL_WEIGHT,
        low_rank_weight=LOW_RANK_WEIGHT,
        diversity_weight=DIVERSITY_WEIGHT,
        diversity_type=DIVERSITY_TYPE,
        epsilon=EPSILON,
        huber_delta=HUBER_DELTA,

        # 学习率调度
        use_scheduler=USE_SCHEDULER,
        scheduler_eta_min_ratio=SCHEDULER_ETA_MIN_RATIO,

        # Curriculum learning
        enable_curriculum=ENABLE_CURRICULUM,
        curriculum_stabilization_end=CURRICULUM_STABILIZATION_END,
        curriculum_transition_end=CURRICULUM_TRANSITION_END,
        curriculum_schedule=CURRICULUM_SCHEDULE,
        curriculum_min_levels=CURRICULUM_MIN_LEVELS,

        # 系统
        exp_id=EXP_ID,
        device=DEVICE,
    )

    print("\n" + "=" * 80)
    print("Training completed!")
    print("=" * 80)
