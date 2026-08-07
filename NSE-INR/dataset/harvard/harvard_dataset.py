# harvard_dataset.py
"""
对外的数据加载接口，基于 harvard_preprocess_numpy.py

目标：
- 给用户一个简单函数：load_data_without_bart(...)
- 返回：
    train_X: (N_samples, 2) k-space 坐标
    train_Y: (N_samples,) 复数采样值（先做单 coil）
    以及一些辅助信息（csmap, im, hollow_mask 等，暂时可为空或保留占位）
"""

import numpy as np
from os.path import join

from .harvard_preprocess_numpy import (
    acquisition_from_harvard_data,
    SimpleRadialAcquisition,
    TDIM, RODIM, SPKDIM, CDIM,
)


def radial_acquisition_generate_dataset(acq: SimpleRadialAcquisition, use_single_coil=True, coil_idx=0):
    """
    将 SimpleRadialAcquisition (coils, frames, spokes, ro) 展开为 (train_X, train_Y).

    - acq.data: complex, shape = (C, T, S, R)
    - acq.trajs: float, shape = (T, S, R, 2), k-space trajectory coordinates (kx, ky)

    返回：
    - train_X: (N_samples, 2)  实数坐标 (kx, ky)
    - train_Y: (N_samples,)    复数采样
    """
    data = acq.data   # (C, T, S, R)
    trajs = acq.trajs  # (T, S, R, 2) - 使用正确的FFT频率生成的trajectory

    C, T, S, R = data.shape

    if use_single_coil:
        kspace = data[coil_idx]  # (T, S, R)
    else:
        # 多 coil 情况可以reshape成 (N_samples, C) 再返回
        raise NotImplementedError("multi-coil generate_dataset 暂未实现")

    # 直接使用acq.trajs中已经生成的正确trajectory
    # 这确保了INR和GRASP使用完全相同的k-space坐标
    # trajs: (T, S, R, 2) where trajs[..., 0] = kx, trajs[..., 1] = ky

    # 展开所有 (frame, spoke, ro) 的组合
    # shape: (T, S, R) -> (T*S*R,)
    kx_list = []
    ky_list = []
    y_list = []

    for t in range(T):
        for s in range(S):
            # 直接使用预计算的trajectory（使用FFT频率生成）
            kx = trajs[t, s, :, 0]  # (R,) - 正确的k-space坐标
            ky = trajs[t, s, :, 1]  # (R,) - 正确的k-space坐标
            vals = kspace[t, s]      # (R,) complex

            kx_list.append(kx)
            ky_list.append(ky)
            y_list.append(vals)

    kx_arr = np.stack(kx_list, axis=0).reshape(-1)  # (T*S*R,)
    ky_arr = np.stack(ky_list, axis=0).reshape(-1)
    y_arr = np.stack(y_list, axis=0).reshape(-1)    # complex

    train_X = np.stack([kx_arr, ky_arr], axis=-1)   # (N, 2)
    train_Y = y_arr                                 # (N,)

    # 可选：归一化坐标
    max_abs = np.max(np.abs(train_X))
    if max_abs > 0:
        train_X = train_X / max_abs

    return train_X.astype(np.float32), train_Y.astype(np.complex64)


def get_db_config(config):
    """
    从一个大的 config dict 中抽取跟数据库相关的配置，用于调用 acquisition_from_harvard_data。
    """
    db_config = {
        'chosen_patient': config['chosen_patient'],
        'pad_removal_mode': 'relaxed' if config['relaxed_pad_removal'] else 'aggressive',
        'hermitic_fill': config['hermitic_fill'],
        'sub_spokes_per_frame': config['sub_spokes_per_frame'],
        'tiny_number': config['tiny_number'],
        'sampling_mode': config.get('sampling_mode', 'standard_grasp'),  # 默认使用标准GRASP
    }
    return db_config


def load_data_without_bart(chosen_patient: str, sub_spokes_per_frame: int):
    """
    对外主接口（简化版，不依赖 BART / csmap）：

    - 输入:
        chosen_patient: 'P01', 'P02', ...
        sub_spokes_per_frame: 8, 12, 16 等
    - 输出:
        train_X, train_Y, csmap, im, hollow_mask
        其中：
            csmap, im, hollow_mask 暂时用 None 占位
    """
    config_data = {
        'chosen_patient': chosen_patient,
        'hermitic_fill': True,
        'relaxed_pad_removal': False,
        'sub_spokes_per_frame': sub_spokes_per_frame,
        'tiny_number': 1,
    }
    db_config = get_db_config(config_data)

    rad_full, rad_undersampled = acquisition_from_harvard_data(**db_config)

    # 用 undersampled 采集来训练 INR
    train_X, train_Y = radial_acquisition_generate_dataset(rad_undersampled)

    csmap = None
    im = None
    hollow_mask = None

    return train_X, train_Y, csmap, im, hollow_mask