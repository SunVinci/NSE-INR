"""
Bayesian Optimization for Hyperparameter Tuning
================================================
.cursorOnly tune the most critical parameters for efficiency.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import torch
import gc
import json

try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer, Categorical
    from skopt.utils import use_named_args
except ImportError:
    print("ERROR: scikit-optimize not installed!")
    print("Install with: pip install scikit-optimize")
    exit(1)

from quick_test_inr import quick_test_inr

# ============================================================================
# 配置
# ============================================================================

# 固定参数（不需要调的）
FIXED = {
    'chosen_patient': 'P01',
    'sub_spokes_per_frame': 64,
    'enable_curriculum': True,

    # Hash encoding - 固定架构
    'L': 12,
    'F': 4,
    'log2T': 21,
    'N_min': 4,
    'b': 1.6,

    # MLP - 固定架构
    'n_hidden_layers': 2,
    'n_hidden_features': 128,
    'output_scale': 1.0,

    # Multi-decoder - 固定架构
    'n_decoders': 4,  
    'diversity_type': 'variance',

    # 固定的小参数
    'epsilon': 5e-6,
    'use_scheduler': True,
    'curriculum_schedule': 'cosine',
    'curriculum_min_levels': 4,
}

# 贝叶斯优化搜索空间（只调最重要的）
SPACE = [
    # 训练核心
    Real(1e-3, 1e-2, prior='log-uniform', name='learning_rate'),
    Integer(50, 350,                       name='n_epochs'),
    Real(0.3, 0.8, prior='log-uniform',   name='scheduler_eta_min_ratio'),

    # 正则化权重
    Real(1e-4, 1e-1, prior='log-uniform',  name='tv_weight'),
    Real(1e-8, 1e-1, prior='log-uniform',  name='temporal_weight'),
    Real(1e-6, 1e-1, prior='log-uniform',  name='low_rank_weight'),
    Real(1e-5, 5e-2, prior='log-uniform',  name='diversity_weight'),

    # 损失函数
    Real(0.1, 8.0,  prior='log-uniform',  name='huber_delta'),

    # 课程学习
    Integer(15,  30,                        name='curriculum_stabilization_end'),
    Integer(30, 80,                        name='curriculum_transition_end'),
]

N_CALLS          = 400   # 总实验次数
N_INITIAL_POINTS = 120   # 前 N 次随机探索（冷启动）

# ============================================================================
# 目标函数
# ============================================================================

results_log = []
best_psnr   = -float('inf')
best_config = None
results_dir = Path('./search_results')
timestamp   = datetime.now().strftime('%Y%m%d_%H%M%S')
results_file = results_dir / f'bayes_results_{timestamp}.csv'


@use_named_args(SPACE)
def objective(**params):
    global best_psnr, best_config

    call_id = len(results_log) + 1

    # 合并参数
    config = {**FIXED, **params}
    config['n_epochs']                    = int(config['n_epochs'])
    config['curriculum_stabilization_end'] = int(config['curriculum_stabilization_end'])
    config['curriculum_transition_end']    = int(config['curriculum_transition_end'])

    # 约束：stabilization < transition
    if config['curriculum_stabilization_end'] >= config['curriculum_transition_end']:
        results_log.append({'exp_id': call_id, 'status': 'skipped', **params})
        return 1e6

    print(f"\n{'='*70}")
    print(f"实验 {call_id}/{N_CALLS}")
    print(f"  LR={config['learning_rate']:.2e}  Epochs={config['n_epochs']}"
          f"  eta_min={config['scheduler_eta_min_ratio']:.2e}")
    print(f"  TV={config['tv_weight']:.2e}  Temporal={config['temporal_weight']:.2e}"
          f"  LowRank={config['low_rank_weight']:.2e}")
    print(f"  Diversity={config['diversity_weight']:.2e}  Huber={config['huber_delta']:.3f}")
    print(f"  Curriculum: stab={config['curriculum_stabilization_end']}"
          f"  trans={config['curriculum_transition_end']}")

    try:
        output = quick_test_inr(**config, device='cuda', exp_id=call_id)
        metrics = output['metrics_inr']
        psnr    = metrics['psnr']
        ssim    = metrics['ssim']

        record = {
            'exp_id': call_id, 'status': 'success',
            'ensemble_psnr': psnr, 'ensemble_ssim': ssim,
            **params
        }

        # 多 decoder 指标
        if 'decoder_metrics' in output and output['decoder_metrics']:
            psnr_vals = [v['psnr'] for v in output['decoder_metrics'].values()]
            record['psnr_std'] = float(np.std(psnr_vals))

        results_log.append(record)
        pd.DataFrame(results_log).to_csv(results_file, index=False)

        # 更新最佳
        if psnr > best_psnr:
            best_psnr   = psnr
            best_config = config.copy()
            print(f"  *** 新最佳 PSNR: {best_psnr:.4f} ***")
            _save_best(output, metrics, params, call_id)

        print(f"  PSNR={psnr:.4f}  SSIM={ssim:.4f}")
        del output
        if not np.isfinite(psnr):
            print(f"  警告: PSNR 为 {psnr}，视为失败")
            return 1e6
        return -psnr  # skopt 最小化，取负

    except Exception as e:
        import traceback
        traceback.print_exc()
        results_log.append({'exp_id': call_id, 'status': 'failed', 'error': str(e), **params})
        pd.DataFrame(results_log).to_csv(results_file, index=False)
        return 1e6

    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
        if torch.cuda.is_available():
            alloc   = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"  GPU: {alloc:.2f}GB alloc / {reserved:.2f}GB reserved")


def _save_best(output, metrics, params, call_id):
    def _to_py(obj):
        if isinstance(obj, dict):   return {k: _to_py(v) for k, v in obj.items()}
        if isinstance(obj, list):   return [_to_py(i) for i in obj]
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        if isinstance(obj, (bool, np.bool_)): return bool(obj)
        return obj

    payload = {
        'exp_id': call_id,
        'ensemble_psnr': float(metrics['psnr']),
        'ensemble_ssim': float(metrics['ssim']),
        'config': _to_py({**FIXED, **params}),
    }
    if 'decoder_metrics' in output and output['decoder_metrics']:
        payload['decoder_metrics'] = _to_py({
            k: {m: v for m, v in vv.items() if m in ['psnr', 'ssim']}
            for k, vv in output['decoder_metrics'].items()
        })

    path = results_dir / f'best_config_{timestamp}.json'
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"  已保存最佳配置: {path}")


# ============================================================================
# 主程序
# ============================================================================

if __name__ == '__main__':
    results_dir.mkdir(exist_ok=True)

    print(f"\n开始贝叶斯优化: {N_CALLS} 次实验 (前 {N_INITIAL_POINTS} 次随机探索)")
    print(f"结果将保存到: {results_file}\n")

    result = gp_minimize(
        objective,
        SPACE,
        n_calls=N_CALLS,
        n_initial_points=N_INITIAL_POINTS,
        acq_func='EI',       # Expected Improvement
        random_state=42,
        verbose=False,
    )

    print(f"\n{'='*70}")
    print(f"优化完成！最佳 PSNR: {-result.fun:.4f}")
    print(f"最佳参数:")
    for dim, val in zip(SPACE, result.x):
        print(f"  {dim.name}: {val}")

