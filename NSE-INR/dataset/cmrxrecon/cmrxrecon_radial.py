# cmrxrecon_radial.py
"""
CMRxRecon 笛卡尔全采样 k-space -> 模拟径向采样

流程：
  1. 加载 CMRxRecon 笛卡尔全采样 k-space  (C, T, Ro, Pe)
  2. IFFT -> 多线圈复数图像
  3. 用 torchkbnufft adjoint NUFFT，将图像重投影到全密度径向 k-space
     (全采样径向：每帧 N_FULL_SPOKES 条 spoke，Golden Angle 排布)
  4. 子采样：从全密度径向 k-space 中按 Golden Angle 策略挑选若干 spoke
  5. 返回 SimpleRadialAcquisition，与 quick_test_inr.py 完全兼容

对外接口：
  simulate_radial_from_cmrxrecon(
      patient, view, slice_idx,
      n_full_spokes=360,
      sub_spokes_per_frame=None,   # None -> 返回全采样
      tiny_number=1,
      sampling_mode='golden_angle',
      device='cuda',
  ) -> (full_acq, under_acq)  # SimpleRadialAcquisition, 或 (full_acq, None)

  每个 SimpleRadialAcquisition 携带：
    .data    (C, T, S, R)  complex64   -- k-space
    .angles  (T, S)        float32     -- spoke 角度 [0, π)
    .trajs   (T, S, R, 2)  float32     -- (kx, ky) 轨迹坐标，范围 [-R/2, R/2]
    .images_gt (T, Ro, Pe) float32     -- RSS ground truth（笛卡尔 IFFT+RSS）
    .coil_sens (C, H, W)   complex64   -- 线圈灵敏度（ESPIRiT-like，均值归一化）
    .image_size (H, W)
    .n_frames   T
"""

from __future__ import annotations

import numpy as np
import torch
from torchkbnufft import KbNufft, KbNufftAdjoint

from dataset.cmrxrecon.cmrxrecon_dataset import load_cmrxrecon_data


def _generate_radial_gt_rss(
    full_radial_kspace: np.ndarray,
    full_trajs: np.ndarray,
    image_size: tuple,
    bart_output_dir: str = '/tmp/cmrxrecon_radial_gt',
) -> np.ndarray:
    """
    用 BART inverse NUFFT + RSS 从全密度径向 k-space 重建 GT。

    Args:
        full_radial_kspace: (C, T, S, R)
        full_trajs:         (T, S, R, 2)
        image_size:         (H, W)

    Returns:
        images_gt: (T, H, W) float32
    """
    import sys, os
    from pathlib import Path
    sys.path.insert(0, '/home/sunvinci/bart-0.7.00/python')
    import cfl
    from models.bart_ground_truth import BARTGroundTruthGenerator

    Path(bart_output_dir).mkdir(parents=True, exist_ok=True)
    generator = BARTGroundTruthGenerator(output_dir=bart_output_dir)

    C, T, S, R = full_radial_kspace.shape
    bart_traj = generator.prepare_bart_trajectory(full_trajs)   # (T, S, R, 2)
    bart_data = generator.prepare_bart_data(full_radial_kspace) # (C, T, S, R)

    traj_path = os.path.join(bart_output_dir, 'full_gt_traj')
    data_path = os.path.join(bart_output_dir, 'full_gt_data')
    reco_path = os.path.join(bart_output_dir, 'full_gt_inufft')

    cfl.writecfl(traj_path, bart_traj)
    cfl.writecfl(data_path, bart_data)

    H, W = image_size
    cmd = f'bart nufft -i -d{H}:{W}:1 -t {traj_path} {data_path} {reco_path}'
    os.system(cmd)

    multicoil = cfl.readcfl(reco_path)  # (H, W, 1, C, ..., T, ...)
    im = np.squeeze(multicoil)
    # 形状可能是 (H, W, C, T) 或 (H, W, T)
    if im.ndim == 4:   # (H, W, C, T)
        rss = np.sqrt(np.sum(np.abs(im) ** 2, axis=2))  # (H, W, T)
    elif im.ndim == 3:
        rss = np.abs(im)  # (H, W, T)
    else:
        raise ValueError(f"意外的重建形状: {im.shape}")

    # 转为 (T, H, W)
    images_gt = np.transpose(rss, (2, 0, 1)).astype(np.float32)
    return images_gt


# ---------------------------------------------------------------------------
# 角度生成
# ---------------------------------------------------------------------------

GOLDEN_RATIO = (1 + np.sqrt(5)) / 2


def _tiny_golden_angle(tiny_number: int = 1) -> float:
    return np.pi / (GOLDEN_RATIO + tiny_number - 1)


def generate_golden_angle_spokes(
    n_frames: int,
    spokes_per_frame: int,
    tiny_number: int = 1,
    start_idx: int = 0,
) -> np.ndarray:
    """
    生成 Golden Angle 径向 spoke 角度。

    Returns:
        angles: (n_frames, spokes_per_frame)  float32, 范围 [0, π)
    """
    ga = _tiny_golden_angle(tiny_number)
    total = n_frames * spokes_per_frame
    idx = np.arange(start_idx, start_idx + total)
    angles = np.mod(idx * ga, np.pi).astype(np.float32)
    return angles.reshape(n_frames, spokes_per_frame)


def generate_uniform_spokes(
    n_frames: int,
    spokes_per_frame: int,
) -> np.ndarray:
    """
    每帧均匀分布 spoke（全采样参考用）。

    Returns:
        angles: (n_frames, spokes_per_frame)  float32, 范围 [0, π)
    """
    base = np.linspace(0, np.pi, spokes_per_frame, endpoint=False).astype(np.float32)
    return np.tile(base, (n_frames, 1))


# ---------------------------------------------------------------------------
# 轨迹坐标生成
# ---------------------------------------------------------------------------

def angles_to_trajectories(angles: np.ndarray, readout_length: int) -> np.ndarray:
    """
    角度 -> (kx, ky) k-space 轨迹坐标。

    Args:
        angles:         (T, S)  spoke 角度，单位 rad
        readout_length: R，readout 点数（图像在该方向的尺寸）

    Returns:
        trajs: (T, S, R, 2)  float32，坐标范围 [-R/2, R/2]
    """
    T, S = angles.shape
    R = readout_length
    # 对称径向坐标 [-R/2, R/2]
    r = np.linspace(-R / 2, R / 2, R, endpoint=False).astype(np.float32)

    trajs = np.zeros((T, S, R, 2), dtype=np.float32)
    for t in range(T):
        for s in range(S):
            theta = angles[t, s]
            trajs[t, s, :, 0] = r * np.cos(theta)  # kx
            trajs[t, s, :, 1] = r * np.sin(theta)  # ky
    return trajs


# ---------------------------------------------------------------------------
# 笛卡尔 k-space 工具
# ---------------------------------------------------------------------------

def _ifft2c(kspace: np.ndarray) -> np.ndarray:
    """中心化 2D IFFT，作用于最后两个维度。"""
    return np.fft.ifftshift(
        np.fft.ifft2(
            np.fft.ifftshift(kspace, axes=(-2, -1)),
            axes=(-2, -1),
        ),
        axes=(-2, -1),
    )


def _fft2c(image: np.ndarray) -> np.ndarray:
    """中心化 2D FFT，作用于最后两个维度。"""
    return np.fft.fftshift(
        np.fft.fft2(
            np.fft.fftshift(image, axes=(-2, -1)),
            axes=(-2, -1),
        ),
        axes=(-2, -1),
    )


def _rss(images: np.ndarray, coil_axis: int = 0) -> np.ndarray:
    """Root-Sum-of-Squares 线圈合并。"""
    return np.sqrt(np.sum(np.abs(images) ** 2, axis=coil_axis)).astype(np.float32)


# ---------------------------------------------------------------------------
# 线圈灵敏度估计（简化 ESPIRiT-like）
# ---------------------------------------------------------------------------

def estimate_coil_sensitivity(kspace: np.ndarray, calib_width: int = 24) -> np.ndarray:
    """
    从笛卡尔 k-space 估计线圈灵敏度图（低分辨率直接法）。

    Args:
        kspace: (C, T, Ro, Pe)  complex64，笛卡尔全采样
        calib_width: 中心校准区域的宽度（单边），像素数

    Returns:
        coil_sens: (C, Ro, Pe)  complex64
    """
    C, T, Ro, Pe = kspace.shape

    # 对所有帧取平均（提高 SNR）
    kspace_avg = kspace.mean(axis=1)  # (C, Ro, Pe)

    # 低通滤波：仅保留中心 calib_width x calib_width 区域
    kspace_calib = np.zeros_like(kspace_avg)
    ro_c, pe_c = Ro // 2, Pe // 2
    r0 = max(0, ro_c - calib_width)
    r1 = min(Ro, ro_c + calib_width)
    p0 = max(0, pe_c - calib_width)
    p1 = min(Pe, pe_c + calib_width)
    kspace_calib[:, r0:r1, p0:p1] = kspace_avg[:, r0:r1, p0:p1]

    # IFFT -> 低分辨率线圈图像
    coil_images = _ifft2c(kspace_calib)  # (C, Ro, Pe)

    # RSS 归一化：|coil_i| / RSS
    rss = _rss(coil_images, coil_axis=0)  # (Ro, Pe)
    rss = np.where(rss < 1e-10, 1e-10, rss)
    coil_sens = coil_images / rss[np.newaxis, :, :]  # (C, Ro, Pe)

    return coil_sens.astype(np.complex64)


# ---------------------------------------------------------------------------
# 核心：笛卡尔 -> 径向 NUFFT 重投影
# ---------------------------------------------------------------------------

def cartesian_to_radial_nufft(
    coil_images: np.ndarray,
    trajs: np.ndarray,
    device: str = 'cuda',
) -> np.ndarray:
    """
    将多线圈复数图像通过 NUFFT 投影到径向 k-space。

    Args:
        coil_images: (C, T, H, W)  complex64，多线圈图像（笛卡尔 IFFT 结果）
        trajs:       (T, S, R, 2)  float32，径向轨迹坐标，范围 [-R/2, R/2]
        device:      'cuda' 或 'cpu'

    Returns:
        radial_kspace: (C, T, S, R)  complex64，径向 k-space
    """
    C, T, H, W = coil_images.shape
    T2, S, R, _ = trajs.shape
    assert T == T2, f"帧数不一致：coil_images T={T}, trajs T={T2}"

    im_size = (H, W)
    readout_length = R
    norm_factor = 1.0 / np.sqrt(H * W)

    nufft_op = KbNufft(im_size=im_size).to(device)

    radial_kspace = np.zeros((C, T, S, R), dtype=np.complex64)

    # 逐帧处理，节省显存
    for t in range(T):
        # 轨迹归一化到 [-π, π]
        traj_t = trajs[t].reshape(-1, 2)  # (S*R, 2)
        kx = torch.from_numpy(traj_t[:, 0]).float() * (2 * np.pi / readout_length)
        ky = torch.from_numpy(traj_t[:, 1]).float() * (2 * np.pi / readout_length)
        ktraj = torch.stack([kx, ky], dim=0).to(device)  # (2, S*R)

        # 图像: (C, H, W) -> (1, C, H, W)
        img_t = torch.from_numpy(coil_images[:, t, :, :]).to(device)  # (C, H, W)
        img_t = img_t.unsqueeze(0)  # (1, C, H, W)

        # NUFFT 前向：(1, C, S*R)
        with torch.no_grad():
            ksp_t = nufft_op(img_t, ktraj) * norm_factor  # (1, C, S*R)

        ksp_t_np = ksp_t.squeeze(0).cpu().numpy()  # (C, S*R)
        radial_kspace[:, t, :, :] = ksp_t_np.reshape(C, S, R)

    return radial_kspace


# ---------------------------------------------------------------------------
# 子采样
# ---------------------------------------------------------------------------

def subsample_radial(
    full_kspace: np.ndarray,
    full_angles: np.ndarray,
    sub_spokes_per_frame: int,
    tiny_number: int = 1,
    sampling_mode: str = 'golden_angle',
) -> tuple[np.ndarray, np.ndarray]:
    """
    从全密度径向 k-space 中按采样模式挑选 spoke。

    Args:
        full_kspace:          (C, T, S_full, R)  全密度径向 k-space
        full_angles:          (T, S_full)         全密度 spoke 角度
        sub_spokes_per_frame: 每帧保留的 spoke 数
        tiny_number:          Golden Angle 参数
        sampling_mode:        'golden_angle' | 'uniform'

    Returns:
        sub_kspace:  (C, T, sub_spokes_per_frame, R)
        sub_angles:  (T, sub_spokes_per_frame)
    """
    C, T, S_full, R = full_kspace.shape
    assert sub_spokes_per_frame <= S_full, (
        f"sub_spokes_per_frame={sub_spokes_per_frame} 超过全采样 spoke 数 {S_full}"
    )

    if sampling_mode == 'golden_angle':
        # 生成理想的 Golden Angle 角度序列
        ideal_angles = generate_golden_angle_spokes(T, sub_spokes_per_frame, tiny_number)
    elif sampling_mode == 'uniform':
        ideal_angles = generate_uniform_spokes(T, sub_spokes_per_frame)
    else:
        raise ValueError(f"未知采样模式: {sampling_mode}")

    # 找最近的全采样 spoke 索引
    idxs = _closest_angle_indices(ideal_angles, full_angles)

    sub_kspace = np.stack(
        [full_kspace[:, t, idxs[t], :] for t in range(T)], axis=1
    )  # (C, T, sub_spokes_per_frame, R)

    sub_angles = np.stack(
        [full_angles[t, idxs[t]] for t in range(T)], axis=0
    )  # (T, sub_spokes_per_frame)

    return sub_kspace, sub_angles


def _angle_dist(a: float, b: float) -> float:
    """[0, π) 上的角度距离。"""
    d = abs(a - b) % np.pi
    return min(d, np.pi - d)


def _closest_angle_indices(
    ideal: np.ndarray,
    full: np.ndarray,
) -> np.ndarray:
    """
    为每个理想角度在 full 中找最近的 spoke 索引。

    Args:
        ideal: (T, S_sub)
        full:  (T, S_full)

    Returns:
        idxs: (T, S_sub)  int
    """
    T, S_sub = ideal.shape
    S_full = full.shape[1]
    idxs = np.zeros((T, S_sub), dtype=int)
    for t in range(T):
        for s in range(S_sub):
            dists = np.array([_angle_dist(ideal[t, s], full[t, j]) for j in range(S_full)])
            idxs[t, s] = np.argmin(dists)
    return idxs


# ---------------------------------------------------------------------------
# SimpleRadialAcquisition（与 Harvard 版本兼容）
# ---------------------------------------------------------------------------

class SimpleRadialAcquisition:
    """
    径向采集数据容器，与 harvard_preprocess_numpy.SimpleRadialAcquisition 接口一致，
    并额外携带 images_gt、coil_sens、image_size、n_frames。

    Attributes:
        data:       (C, T, S, R)  complex64  — 径向 k-space
        angles:     (T, S)        float32    — spoke 角度 [0, π)
        trajs:      (T, S, R, 2)  float32    — (kx, ky) 坐标，范围 [-R/2, R/2]
        images_gt:  (T, H, W)     float32    — GT 图像（全密度径向 BART inverse NUFFT + RSS）
        coil_sens:  (C, H, W)     complex64  — 线圈灵敏度
        image_size: (H, W)
        n_frames:   T
    """

    def __init__(
        self,
        data: np.ndarray,
        angles: np.ndarray,
        trajs: np.ndarray,
        images_gt: np.ndarray,
        coil_sens: np.ndarray,
    ):
        self.data = data
        self.angles = angles
        self.trajs = trajs
        self.images_gt = images_gt
        self.coil_sens = coil_sens

    @property
    def image_size(self):
        return (self.data.shape[3], self.data.shape[3])  # (R, R) 假设正方形

    @property
    def n_frames(self):
        return self.data.shape[1]


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def simulate_radial_from_cmrxrecon(
    patient: str = 'P112',
    view: str = 'cine_sax',
    slice_idx: int = 0,
    n_full_spokes: int = 360,
    sub_spokes_per_frame: int | None = None,
    tiny_number: int = 1,
    sampling_mode: str = 'golden_angle',
    device: str = 'cuda',
) -> tuple['SimpleRadialAcquisition', 'SimpleRadialAcquisition | None']:
    """
    从 CMRxRecon 笛卡尔全采样数据模拟径向采样。

    Args:
        patient:              患者 ID，如 'P112'
        view:                 'cine_sax' 或 'cine_lax'
        slice_idx:            切片索引
        n_full_spokes:        全密度径向采样的 spoke 总数（每帧）
        sub_spokes_per_frame: 欠采样时每帧保留的 spoke 数；
                              None 表示只返回全采样，不做子采样
        tiny_number:          Tiny Golden Angle 参数
        sampling_mode:        子采样策略，'golden_angle' 或 'uniform'
        device:               'cuda' 或 'cpu'

    Returns:
        full_acq:   全密度径向采集（SimpleRadialAcquisition）
        under_acq:  欠采样径向采集（SimpleRadialAcquisition），
                    若 sub_spokes_per_frame is None 则为 None
    """
    # 1. 加载笛卡尔数据
    print(f"[CMRxRecon Radial] 加载 {patient} {view} slice={slice_idx} ...")
    acq = load_cmrxrecon_data(patient=patient, view=view, slice_idx=slice_idx)
    kspace_cart = acq.kspace   # (C, T, Ro, Pe)
    images_gt   = acq.images_gt  # (T, Ro, Pe)
    C, T, Ro, Pe = kspace_cart.shape
    print(f"  笛卡尔 k-space: C={C}, T={T}, Ro={Ro}, Pe={Pe}")

    # 2. 估计线圈灵敏度
    print("[CMRxRecon Radial] 估计线圈灵敏度 ...")
    coil_sens = estimate_coil_sensitivity(kspace_cart)  # (C, Ro, Pe)

    # 3. 笛卡尔 k-space -> 多线圈图像
    print("[CMRxRecon Radial] 笛卡尔 IFFT -> 多线圈图像 ...")
    coil_images = _ifft2c(kspace_cart)  # (C, T, Ro, Pe)

    # readout 长度取较小边（用于径向轨迹），使图像为正方形
    R = min(Ro, Pe)
    if Ro != Pe:
        print(f"  图像非正方形 ({Ro}x{Pe})，裁剪至 {R}x{R}")
        ro_s = (Ro - R) // 2
        pe_s = (Pe - R) // 2
        coil_images = coil_images[:, :, ro_s:ro_s+R, pe_s:pe_s+R]
        images_gt   = images_gt[:, ro_s:ro_s+R, pe_s:pe_s+R]
        coil_sens   = coil_sens[:, ro_s:ro_s+R, pe_s:pe_s+R]

    # 4. 生成全密度径向轨迹（Golden Angle，每帧 n_full_spokes 条 spoke）
    print(f"[CMRxRecon Radial] 生成全密度径向轨迹：{n_full_spokes} spokes/frame ...")
    full_angles = generate_golden_angle_spokes(T, n_full_spokes, tiny_number=tiny_number)
    full_trajs  = angles_to_trajectories(full_angles, readout_length=R)  # (T, S, R, 2)

    # 5. 通过 NUFFT 将多线圈图像投影到径向 k-space
    print("[CMRxRecon Radial] NUFFT 前向：图像 -> 径向 k-space ...")
    full_radial_kspace = cartesian_to_radial_nufft(
        coil_images, full_trajs, device=device
    )  # (C, T, n_full_spokes, R)
    print(f"  全密度径向 k-space: {full_radial_kspace.shape}")

    # 6. 用全密度径向数据通过 BART inverse NUFFT + RSS 重建 GT
    print("[CMRxRecon Radial] BART inverse NUFFT 重建全密度径向 GT ...")
    images_gt = _generate_radial_gt_rss(
        full_radial_kspace, full_trajs,
        image_size=(R, R),
        bart_output_dir='/tmp/cmrxrecon_radial_gt',
    )  # (T, H, W)
    print(f"  径向 GT: {images_gt.shape}, range=[{images_gt.min():.4f}, {images_gt.max():.4f}]")

    full_acq = SimpleRadialAcquisition(
        data=full_radial_kspace,
        angles=full_angles,
        trajs=full_trajs,
        images_gt=images_gt,
        coil_sens=coil_sens,
    )

    # 6. 子采样（可选）
    if sub_spokes_per_frame is None:
        return full_acq, None

    print(f"[CMRxRecon Radial] 子采样：{n_full_spokes} -> {sub_spokes_per_frame} spokes/frame "
          f"(模式={sampling_mode}) ...")
    sub_kspace, sub_angles = subsample_radial(
        full_radial_kspace, full_angles,
        sub_spokes_per_frame=sub_spokes_per_frame,
        tiny_number=tiny_number,
        sampling_mode=sampling_mode,
    )
    sub_trajs = angles_to_trajectories(sub_angles, readout_length=R)

    under_acq = SimpleRadialAcquisition(
        data=sub_kspace,
        angles=sub_angles,
        trajs=sub_trajs,
        images_gt=images_gt,
        coil_sens=coil_sens,
    )
    print(f"  欠采样径向 k-space: {sub_kspace.shape}")

    return full_acq, under_acq