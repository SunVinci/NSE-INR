# cmrxrecon_dataset.py
"""
CMRxRecon2023 多线圈 Cine MRI 数据集加载接口。

数据格式（h5py/mat v7.3）：
  kspace_full in MATLAB: (kx, ky, coils, slices, frames)
  h5py reads transposed: (frames, slices, coils, kx, ky)
  复数以 structured dtype (real, imag) 存储

GT 生成：kspace -> 2D IFFT -> RSS 合并 (官方标准)

对外接口：
  load_cmrxrecon_data(patient, view, slice_idx) -> CMRxReconAcquisition
"""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

CMRXRECON_ROOT = Path('/mnt/4tb/CMRxRecon2023/RAWdata/ChallengeData/MultiCoil/Cine/TrainingSet/FullSample')


@dataclass
class CMRxReconAcquisition:
    """
    Attributes:
        kspace:     (C, T, Ro, Pe) complex64  — 多线圈 k-space
        images_gt:  (T, Ro, Pe)   float32     — GT 图像（IFFT + RSS）
        patient:    患者 ID，如 'P001'
        view:       'cine_sax' 或 'cine_lax'
        slice_idx:  切片索引
    """
    kspace: np.ndarray
    images_gt: np.ndarray
    patient: str
    view: str
    slice_idx: int

    @property
    def n_coils(self):  return self.kspace.shape[0]
    @property
    def n_frames(self): return self.kspace.shape[1]
    @property
    def ro_size(self):  return self.kspace.shape[2]
    @property
    def pe_size(self):  return self.kspace.shape[3]


def _load_kspace_h5(path: Path) -> np.ndarray:
    """读取 mat v7.3，返回 (coils, slices, frames, ro, pe) complex64。"""
    with h5py.File(path, 'r') as f:
        raw = f['kspace_full'][()]
    return (raw['real'] + 1j * raw['imag']).astype(np.complex64)


def _ifft2c(kspace: np.ndarray) -> np.ndarray:
    """中心化 2D IFFT，作用于最后两个维度。"""
    return np.fft.ifftshift(
        np.fft.ifft2(
            np.fft.ifftshift(kspace, axes=(-2, -1)),
            axes=(-2, -1)
        ),
        axes=(-2, -1)
    )


def _rss(images: np.ndarray, coil_axis=0) -> np.ndarray:
    """Root-Sum-of-Squares 线圈合并。"""
    return np.sqrt(np.sum(np.abs(images) ** 2, axis=coil_axis)).astype(np.float32)


def load_cmrxrecon_data(
    patient: str = 'P001',
    view: str = 'cine_sax',
    slice_idx: int = 0,
) -> CMRxReconAcquisition:
    """
    加载 CMRxRecon2023 单切片数据，GT = IFFT + RSS。

    Args:
        patient:   患者文件夹名，如 'P001'
        view:      'cine_sax' 或 'cine_lax'
        slice_idx: 切片索引（sax: 0-9，lax: 0-2）
    """
    mat_path = CMRXRECON_ROOT / patient / f'{view}.mat'
    if not mat_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {mat_path}")

    kspace_raw = _load_kspace_h5(mat_path)          # h5py: (frames, slices, coils, kx, ky)
    n_frames, n_slices, n_coils, kx, ky = kspace_raw.shape

    if slice_idx >= n_slices:
        raise ValueError(f"slice_idx={slice_idx} 超出范围，该视图共 {n_slices} 个切片")

    # 取单切片并转为 (C, T, kx, ky)
    kspace = kspace_raw[:, slice_idx, :, :, :]       # (T, C, kx, ky)
    kspace = kspace.transpose(1, 0, 2, 3)            # (C, T, kx, ky)
    images_gt = _rss(_ifft2c(kspace), coil_axis=0)  # (T, Ro, Pe)

    return CMRxReconAcquisition(
        kspace=kspace,
        images_gt=images_gt,
        patient=patient,
        view=view,
        slice_idx=slice_idx,
    )
