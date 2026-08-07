"""
Simple Random Grid Search for Hyperparameter Tuning
===================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import torch
import gc

from quick_test_inr import quick_test_inr

# ============================================================================
# 配置
# ============================================================================

# 搜索空间
# 注意：
# - 列表 [a, b, c] 表示离散选择
# - 元组 (min, max) 表示连续范围，会使用 uniform 采样
# - 元组 (min, max, 'log') 表示对数均匀采样，适用于跨数量级的参数
SEARCH_SPACE = {
    # Training parameters
    'learning_rate': (1e-3, 1e-2, 'log'),
    'n_epochs': [50, 100, 150],

    # Learning rate scheduler parameters
    'use_scheduler': [True],  # Whether to use scheduler
    'scheduler_eta_min_ratio': (0.1, 0.3, 'log'),

    # Hash encoding parameters
    'L': [12],
    'F': [4],
    'log2T': [21],
    'N_min': [4],
    'b': [1.5],

    # MLP parameters
    'n_hidden_layers': [2],
    'n_hidden_features': [128],
    'output_scale': [1.0],  # 1.0 for normalized data

    # Multi-decoder parameters
    'n_decoders': [4],  # Number of decoder heads
    'diversity_weight': (1e-6, 1e-3, 'log'),  # Diversity regularization weight
    'diversity_type': ['variance'],  # Diversity measure type

    # Loss function parameters
    'tv_weight': (1e-4, 1e-2, 'log'),
    'temporal_weight': (1e-9, 1e-5, 'log'),
    'low_rank_weight': (1e-6, 1e-3, 'log'),
    'epsilon': [5e-6],
    'huber_delta': (0.01, 5, 'log'),     # Huber阈值，越大越不平滑

    # Curriculum learning
    'curriculum_stabilization_end': [10 ],
    'curriculum_transition_end': [50],
    'curriculum_schedule': ['cosine'],
    'curriculum_min_levels': [4],
}

# 固定参数
FIXED = {
    'chosen_patient': 'P01',
    'sub_spokes_per_frame': 32,
    'enable_curriculum': True,  # 固定开启课程学习
}

N_SAMPLES = 66666  # 随机采样次数（建议从小开始）

# ============================================================================
# 主程序
# ============================================================================

if __name__ == '__main__':
    results_dir = Path('./search_results')
    results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = results_dir / f'results_{timestamp}.csv'

    results = []
    best_psnr = -float('inf')
    best_output = None
    best_config = None

    print(f"\n开始随机网格搜索: {N_SAMPLES} 个配置")
    print(f"结果将保存到: {results_file}\n")

    for i in range(N_SAMPLES):
        # 随机采样配置
        config = {}
        for k, v in SEARCH_SPACE.items():
            if isinstance(v, tuple):
                if len(v) == 3 and v[2] == 'log':
                    # 对数均匀采样：log-uniform
                    log_min, log_max = np.log10(v[0]), np.log10(v[1])
                    config[k] = 10 ** np.random.uniform(log_min, log_max)
                elif len(v) == 2:
                    # 线性均匀采样：uniform
                    config[k] = np.random.uniform(v[0], v[1])
                else:
                    raise ValueError(f"Invalid tuple format for {k}: {v}")
            elif isinstance(v, list):
                # 离散选择：使用 choice 采样
                config[k] = np.random.choice(v)
            else:
                # 单个固定值：直接使用
                config[k] = v

        # 转换numpy类型为Python原生类型（tinycudann要求）
        for k, v in config.items():
            if isinstance(v, np.integer):
                config[k] = int(v)
            elif isinstance(v, np.floating):
                config[k] = float(v)

        config.update(FIXED)

        # 验证配置
        if config['enable_curriculum']:
            if config['curriculum_stabilization_end'] >= config['curriculum_transition_end']:
                continue

        # 如果是单 decoder，禁用 diversity_weight
        if config['n_decoders'] == 1:
            config['diversity_weight'] = 0.0

        # 如果不使用 scheduler，scheduler_eta_min_ratio 无效
        if not config['use_scheduler']:
            config['scheduler_eta_min_ratio'] = 0.0  # 占位值，不会被使用

        print(f"\n{'='*80}")
        print(f"实验 {i+1}/{N_SAMPLES}")
        print(f"{'='*80}")
        print(f"LR={config['learning_rate']:.4e}, Epochs={config['n_epochs']}")
        if config['use_scheduler']:
            print(f"  Scheduler: CosineAnnealingLR, eta_min_ratio={config['scheduler_eta_min_ratio']:.4e}")
        else:
            print(f"  Scheduler: Disabled (constant LR)")
        print(f"L={config['L']}, F={config['F']}, Hidden={config['n_hidden_layers']}x{config['n_hidden_features']}")
        print(f"Decoders={config['n_decoders']}, Diversity={config['diversity_weight']:.2e} ({config['diversity_type']})")
        print(f"TV={config['tv_weight']:.2e}, Temporal={config['temporal_weight']:.2e}")
        print(f"Curriculum={config['enable_curriculum']}")

        try:
            # 运行训练，传入exp_id用于文件命名
            output = quick_test_inr(**config, device='cuda', exp_id=i+1)

            # 提取集成指标
            metrics_inr = output['metrics_inr']

            # 基础结果
            result = {
                'exp_id': i+1,
                'status': 'success',
                'ensemble_psnr': metrics_inr['psnr'],
                'ensemble_ssim': metrics_inr['ssim'],
                **config
            }

            # 如果是多 decoder，添加每个头的指标和多样性指标
            if 'decoder_metrics' in output and output['decoder_metrics']:
                n_heads = len(output['decoder_metrics'])

                # 添加每个头的指标
                for head_idx in range(1, n_heads + 1):
                    head_key = f'head{head_idx}'
                    if head_key in output['decoder_metrics']:
                        head_metrics = output['decoder_metrics'][head_key]
                        result[f'head{head_idx}_psnr'] = head_metrics['psnr']
                        result[f'head{head_idx}_ssim'] = head_metrics['ssim']

                # 计算多样性指标
                psnr_values = [output['decoder_metrics'][f'head{i}']['psnr'] for i in range(1, n_heads + 1)]
                ssim_values = [output['decoder_metrics'][f'head{i}']['ssim'] for i in range(1, n_heads + 1)]

                result['psnr_std'] = np.std(psnr_values)
                result['ssim_std'] = np.std(ssim_values)

                if 'inr_uncertainty' in output:
                    result['mean_uncertainty'] = np.abs(output['inr_uncertainty']).mean()

                # Add uncertainty calibration metrics
                if 'uncertainty_metrics' in output:
                    result['pcc'] = output['uncertainty_metrics']['pcc']
                    result['nll'] = output['uncertainty_metrics']['nll']
                    result['ji_st'] = output['uncertainty_metrics']['ji_st']

            results.append(result)

            # 检查是否是最佳结果
            if metrics_inr['psnr'] > best_psnr:
                best_psnr = metrics_inr['psnr']
                best_output = output
                best_config = config.copy()
                print(f"  🌟 新的最佳PSNR: {best_psnr:.4f}")

                # 立即保存最佳配置到JSON
                import json
                best_config_file = results_dir / f'best_config_{timestamp}.json'

                # 转换配置中的 numpy 类型为 Python 原生类型
                def convert_to_serializable(obj):
                    """递归转换对象为 JSON 可序列化的类型"""
                    if isinstance(obj, dict):
                        return {k: convert_to_serializable(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert_to_serializable(item) for item in obj]
                    elif isinstance(obj, (np.integer, np.int64, np.int32)):
                        return int(obj)
                    elif isinstance(obj, (np.floating, np.float64, np.float32)):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, (bool, np.bool_)):
                        return bool(obj)
                    else:
                        return obj

                best_result = {
                    'ensemble_psnr': float(best_psnr),
                    'ensemble_ssim': float(metrics_inr['ssim']),
                    'config': convert_to_serializable(best_config)
                }

                # 添加多 decoder 信息（只保存指标，不保存图像数据）
                if 'decoder_metrics' in output and output['decoder_metrics']:
                    # 过滤掉图像数据和不需要的指标，只保留psnr和ssim
                    filtered_decoder_metrics = {}
                    for head_name, head_data in output['decoder_metrics'].items():
                        filtered_decoder_metrics[head_name] = {
                            k: v for k, v in head_data.items()
                            if k in ['psnr', 'ssim']
                        }
                    best_result['decoder_metrics'] = convert_to_serializable(filtered_decoder_metrics)
                    best_result['psnr_std'] = float(result.get('psnr_std', 0)) if result.get('psnr_std') is not None else None
                    best_result['ssim_std'] = float(result.get('ssim_std', 0)) if result.get('ssim_std') is not None else None
                    best_result['mean_uncertainty'] = float(result.get('mean_uncertainty', 0)) if result.get('mean_uncertainty') is not None else None
                    # Add uncertainty calibration metrics
                    best_result['pcc'] = float(result.get('pcc', 0)) if result.get('pcc') is not None else None
                    best_result['nll'] = float(result.get('nll', 0)) if result.get('nll') is not None else None
                    best_result['ji_st'] = float(result.get('ji_st', 0)) if result.get('ji_st') is not None else None

                with open(best_config_file, 'w') as f:
                    json.dump(best_result, f, indent=2)
                print(f"  ✓ 最佳配置已保存: {best_config_file}")

            # 实时保存
            pd.DataFrame(results).to_csv(results_file, index=False)
            print(f"✓ 实验 {i+1} 完成")

            # 显式删除 output 以释放显存
            del output

        except Exception as e:
            print(f"✗ 实验 {i+1} 失败: {e}")
            import traceback
            traceback.print_exc()  # 打印完整错误堆栈
            results.append({'exp_id': i+1, 'status': 'failed', 'error': str(e), **config})
            pd.DataFrame(results).to_csv(results_file, index=False)

        finally:
            # 强制清理显存，确保下次实验能正常运行
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()  # 等待所有 CUDA 操作完成
            gc.collect()

            # 打印当前显存使用情况
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                print(f"  GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

