# harvard_preprocess_numpy.py
"""
Harvard 动态心脏 MRI 数据的预处理（numpy 版本，不含 JAX、不含训练逻辑）。

主要功能：
- 下载/加载 Harvard 数据 (.mat)
- padding 去除、partial echo 处理
- 生成 radial 角度、伪黄金角下采样
- 将 Harvard 格式转换为 (coils, frames, spokes, ro) 标准格式
- 构造 full / undersampled 采集对象（占位），供上层使用
"""

import numpy as np
import scipy.io
from os import system as system_call
from os.path import join
from pathlib import Path

# =========================
# 基本路径 & 配置
# =========================

HARVARD_FOLDER = '/mnt/4tb/NF-cMRI/harvardDB'
# BART_DIRECTORY 等和 GRASP 相关内容，你如果暂时不用 BART，可先不管
BART_DIRECTORY = '/mnt/4tb/NF-cMRI/data_bart'

# patient number -> database id
HARVARD_DB_IDs = {
    "P01": "XS8ZVS",
    "P02": "SAZBU4",
    # ...（此处省略，直接拷贝你原来的 HARVARD_DB_IDs 即可）
    "P108": "PBG1VN",
}


def get_patient_datapath(folder, patient):
    return join(folder, patient, patient + '.mat')


def safe_mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def download_patient_data_if_not_local(chosen_patient, download_folder=HARVARD_FOLDER):
    datapath = get_patient_datapath(download_folder, chosen_patient)
    if not Path(datapath).is_file():
        safe_mkdir(join(download_folder, chosen_patient))
        harvard_url = (
            'https://dataverse.harvard.edu/api/access/datafile/'
            f':persistentId?persistentId=doi:10.7910/DVN/CI3WB6/{HARVARD_DB_IDs[chosen_patient]}'
        )
        print(f'Downloading Harvard dataset for patient {chosen_patient}...')
        system_call(f'wget --no-check-certificate "{harvard_url}" -O "{datapath}"')


def load_patient_data(chosen_patient, folder=HARVARD_FOLDER):
    """返回原始患者数据，numpy array，形状类似 (1, frame, ro, spokes, coils, 2)"""
    datapath = get_patient_datapath(folder, chosen_patient)
    download_patient_data_if_not_local(chosen_patient, folder)
    mat = scipy.io.loadmat(datapath)
    # data: (1, 25, 832, 196, 16, 2)  (slice, frame, ro, spokes/frame, coils, real-imag)
    patient_data = np.array(mat['data'])
    return patient_data


# =========================
# 维度常量 & padding 处理
# =========================

TDIM = 1   # time / frame
RODIM = 2  # read-out
SPKDIM = 3 # spokes
CDIM = 4   # coils


def count_left_padding_per_spoke(data, read_out_axis=RODIM):
    return (data != 0).argmax(axis=read_out_axis)


def count_right_padding_per_spoke(data, read_out_axis=RODIM):
    return np.flip(data != 0, axis=read_out_axis).argmax(axis=read_out_axis)


def are_all_equal(array, value):
    return np.all(array == value)


def remove_index_from_ntuple(ntuple, idx):
    return ntuple[:idx] + ntuple[idx+1:]


def are_shapes_compatible(data_shape, padding_shape, axis):
    return remove_index_from_ntuple(data_shape, axis) == padding_shape


def padding_removal(data, read_out_axis, mode='relaxed'):
    """
    删除 read_out_axis 方向上的零 padding.
    mode = 'relaxed' or 'aggressive'（与原 JAX 代码等价）
    """
    left_padding_vector = count_left_padding_per_spoke(data, read_out_axis)
    right_padding_vector = count_right_padding_per_spoke(data, read_out_axis)
    index_function = {'relaxed': np.min, 'aggressive': np.max}
    left_pad = index_function[mode](left_padding_vector)
    right_pad = index_function[mode](right_padding_vector)
    pad = index_function[mode](np.array([left_pad, right_pad]))
    left_idx = pad
    right_idx = data.shape[read_out_axis] - pad
    idxs = np.arange(left_idx, right_idx)
    return np.take(data, idxs, axis=read_out_axis)


def is_even(x):
    return x % 2 == 0


def make_even_dim_at_axis(data, axis):
    if is_even(data.shape[axis]):
        return data
    idxs = np.arange(0, data.shape[axis] - 1)
    return np.take(data, idxs, axis=axis)


def make_symetric_kspace(data, read_out_axis):
    """
    如果 read_out_axis 方向长度是偶数，则在末尾 pad 一个 0，
    保证频率轴关于 0 对称。
    """
    if not is_even(data.shape[read_out_axis]):
        return data
    npad = [(0, 0)] * data.ndim
    npad[read_out_axis] = (0, 1)
    return np.pad(data, pad_width=npad, mode='constant', constant_values=0)


def extract_first_element(data):
    idx = (0,) * data.ndim
    return data[idx]


def hermitic_filling_left_padding(data, read_out_axis):
    """
    Hermitian 填充左侧 padding（partial echo 情况）。
    """
    left_padding_vector = count_left_padding_per_spoke(data, read_out_axis)
    sym_data = make_symetric_kspace(data, read_out_axis)
    hermitian_fill_data = np.conjugate(np.flip(sym_data, axis=read_out_axis))
    replaced_elements_per_spoke = extract_first_element(left_padding_vector)
    if are_all_equal(left_padding_vector, replaced_elements_per_spoke):
        # 将 sym_data 前 replaced_elements_per_spoke 个元素替换成 hermitian_fill_data
        base = np.moveaxis(sym_data, read_out_axis, -1)
        fill = np.moveaxis(hermitian_fill_data, read_out_axis, -1)
        # base, fill: (..., N)
        N = replaced_elements_per_spoke
        base[..., :N] = fill[..., :N]
        return np.moveaxis(base, -1, read_out_axis)
    else:
        print("Can't make hermitic filling, different left padding")
        return sym_data


def is_partial_echo(data, read_out_axis=RODIM):
    left_padding = count_left_padding_per_spoke(data, read_out_axis)
    right_padding = count_right_padding_per_spoke(data, read_out_axis)
    left_idx = extract_first_element(left_padding)
    right_idx = extract_first_element(right_padding)
    same_left_idx = are_all_equal(left_padding, left_idx)
    same_right_idx = are_all_equal(right_padding, right_idx)
    return same_left_idx and same_right_idx and left_idx != right_idx


# =========================
# Harvard 格式 → 标准 radial
# =========================

def generate_uniform_radial_angles(nframes, spokes_per_frame, maxangle=np.pi):
    """
    返回 shape = (frames, spokes_per_frame) 的角度数组
    """
    angles = np.array([
        np.linspace(0, maxangle, spokes_per_frame, endpoint=False)
        for _ in range(nframes)
    ])  # (frames, spokes)
    return angles


def harvard_format_to_standard_radial_acquisitions(complexdata):
    """
    输入:
      complexdata: array(complex), shape (1, frame, ro, spokes, coil)
    输出:
      array(complex), shape (coils, frame, spokes, ro)
    """
    complexdata = complexdata[0]                      # (frame, ro, spokes, coils)
    complexdata = np.moveaxis(complexdata, -1, 0)    # (coils, frame, ro, spokes)
    complexdata = np.moveaxis(complexdata, -1, -2)   # (coils, frame, spokes, ro)
    return complexdata


# =========================
# 角度距离 & 伪黄金角子采样
# =========================

def angle_distance(angle1, angle2):
    """
    角度距离，输入 / 输出都是标量（numpy float）。
    """
    minval = min(angle1, angle2)
    phi1, phi2 = angle1 - minval, angle2 - minval
    phimax = max(phi1, phi2)
    phimax = np.mod(phimax, 2 * np.pi)
    if phimax > np.pi:
        return 2 * np.pi - phimax
    else:
        return phimax


def find_idx_closer_angle_from_list(angle, comparison_angles):
    """
    找 comparison_angles 中与 angle 距离最近的元素索引。
    """
    # comparison_angles: 1D array
    dists = np.array([angle_distance(angle, a) for a in comparison_angles])
    return np.argmin(dists)


def closest_subsampling_indexs(ideal_angles, acquired_angles):
    """
    ideal_angles: (frames, K_sub)
    acquired_angles: (frames, K_total)
    返回: (frames, K_sub)，每个 frame 对应的最近索引。
    """
    frames, K_sub = ideal_angles.shape
    idxs = np.zeros_like(ideal_angles, dtype=int)
    for i in range(frames):
        for j in range(K_sub):
            idxs[i, j] = find_idx_closer_angle_from_list(
                ideal_angles[i, j],
                acquired_angles[i]
            )
    return idxs


def closest_subsampling_idxs_with_inversion(ideal_angles, acquired_angles):
    """
    允许角度 +pi 作为等价（inversion）。
    acquired_angles: in [0, pi)
    """
    assert np.all(0 <= acquired_angles) and np.all(acquired_angles < np.pi)
    full_acquired_angles = np.concatenate(
        (acquired_angles, acquired_angles + np.pi), axis=1
    )  # (frames, 2*K_total)
    raw_idxs = closest_subsampling_indexs(ideal_angles, full_acquired_angles)
    max_valid_idx = acquired_angles.shape[1]
    corrected = np.where(raw_idxs >= max_valid_idx,
                         raw_idxs - max_valid_idx,
                         raw_idxs)
    return corrected


def tiny_golden_angles_in_time(nframes, spokes_per_frame, tiny_number):
    """
    生成tiny golden angle采样序列（回顾性欠采样用）

    从0开始，每次增加tiny_golden_angle(N)，其中N = tiny_number
    将samples_per_frame个角度分组到每一帧，总共nframes帧

    注意：由于radial MRI的Hermitian对称性，角度范围限制在 [0, π)
    这样可以与全采样数据（也在 [0, π) 范围）进行匹配

    Args:
        nframes: 时间帧数
        spokes_per_frame: 每帧的spoke数量
        tiny_number: tiny golden angle的参数N

    Returns:
        angles: shape (nframes, spokes_per_frame) 的角度数组，范围 [0, π)
    """
    # Tiny golden angle定义
    golden_ratio = (1 + np.sqrt(5)) / 2
    tiny_ga = np.pi / (golden_ratio + tiny_number - 1)

    # 生成连续的角度序列
    total_spokes = nframes * spokes_per_frame
    n_indices = np.arange(total_spokes)
    # 使用 mod π 而不是 mod 2π，因为radial MRI只需要 [0, π) 范围
    angles = np.mod(n_indices * tiny_ga, np.pi)

    # 重塑为 (nframes, spokes_per_frame)
    angles = angles.reshape(nframes, spokes_per_frame)

    return angles


def pseudo_golden_subsampling_indexs(acquired_angles, subsampled_spokes_per_frame, tiny_number):
    """
    回顾性伪黄金角欠采样：连续黄金角序列分组

    策略（按照参考实现）：
    1. 生成连续的黄金角序列：0, θ, 2θ, 3θ, ... (mod 2π)
    2. 将序列分组到每帧（每帧 subsampled_spokes_per_frame 个连续角度）
    3. 将 [π, 2π) 范围的角度映射到 [0, π)（Hermitian对称性）
    4. 从全采样中选择最接近的spokes

    这样可以保证：
    - 每帧内的spokes是连续的黄金角
    - 帧与帧之间自然形成交错（因为黄金角的性质）

    Args:
        acquired_angles: (frames, K_total) 全采样角度，范围 [0, π)
        subsampled_spokes_per_frame: 每帧的欠采样spokes数
        tiny_number: tiny golden angle参数

    Returns:
        idxs: (frames, subsampled_spokes_per_frame) 选中的索引
    """
    frames = acquired_angles.shape[0]
    total_spokes = frames * subsampled_spokes_per_frame

    # 计算tiny golden angle
    golden_ratio = (1 + np.sqrt(5)) / 2
    tiny_ga = np.pi / (golden_ratio + tiny_number - 1)

    # 生成连续的黄金角序列 (mod 2π)
    n_indices = np.arange(total_spokes)
    angles_2pi = np.mod(n_indices * tiny_ga, 2 * np.pi)

    # 重塑为 (frames, subsampled_spokes_per_frame)
    angles_2pi = angles_2pi.reshape(frames, subsampled_spokes_per_frame)

    # 将 [π, 2π) 映射到 [0, π)（Hermitian对称性）
    ideal_angles = np.where(angles_2pi >= np.pi, angles_2pi - np.pi, angles_2pi)

    # 从全采样中选择最接近的spokes
    return closest_subsampling_idxs_with_inversion(ideal_angles, acquired_angles)


def standard_grasp_subsampling_indexs(acquired_angles, subsampled_spokes_per_frame, tiny_number):
    """
    标准GRASP采样：帧内均匀分布 + 帧间黄金角旋转

    这是标准GRASP论文中使用的采样模式：
    1. 每帧内的spokes均匀分布在圆周上
    2. 每帧整体旋转一个黄金角偏移
    3. 从全采样数据中选择最接近理想模式的spokes

    相比 pseudo_golden_subsampling_indexs：
    - 优点：帧内分布更均匀，单帧重建质量更好
    - 缺点：实现稍复杂

    Args:
        acquired_angles: (frames, K_total) 全采样角度，范围 [0, π)
        subsampled_spokes_per_frame: 每帧的欠采样spokes数
        tiny_number: tiny golden angle参数

    Returns:
        idxs: (frames, subsampled_spokes_per_frame) 选中的索引
    """
    frames = acquired_angles.shape[0]

    # 计算tiny golden angle
    golden_ratio = (1 + np.sqrt(5)) / 2
    tiny_ga = np.pi / (golden_ratio + tiny_number - 1)

    # 生成理想的标准GRASP角度
    # 步骤1: 帧内均匀分布的基础角度
    base_angles = np.linspace(0, np.pi, subsampled_spokes_per_frame, endpoint=False)

    # 步骤2: 每帧旋转一个黄金角
    ideal_angles = np.zeros((frames, subsampled_spokes_per_frame))
    for i in range(frames):
        rotation = (i * tiny_ga) % np.pi
        ideal_angles[i] = (base_angles + rotation) % np.pi

    # 步骤3: 从全采样中选择最接近的spokes
    return closest_subsampling_idxs_with_inversion(ideal_angles, acquired_angles)


def subsampling_framespoke_array_with_per_frame_pattern(data, idxs):
    """
    data: (frames, spokes)
    idxs: (frames, K_sub)
    返回: (frames, K_sub)
    """
    return np.array([data[i, idxs[i]] for i in range(data.shape[0])])


def subsampling_standard_array_with_per_frame_pattern(data, idxs):
    """
    numpy 版，完全对应原 JAX 代码：

    原注释：
    assert TDIM == 1 and SPKDIM == 3 
    assert data.ndim == 5 
    assert idxs.ndim == 2 
    assert data.shape[TDIM] == idxs.shape[0]
    
    subsampled = np.stack([data[:,i][:,:,idxs[i]] for i in range(data.shape[1])], axis = 1)

    含义：
    - data: (slice, frame, ro, spokes, coils)
    - 对每个 frame i，用 idxs[i] 子采样 spokes 维度
    - 结果: (slice, frame, ro, sub_spokes, coils)
    """
    assert TDIM == 1 and SPKDIM == 3
    assert data.ndim == 5
    assert idxs.ndim == 2
    assert data.shape[TDIM] == idxs.shape[0]

    frames = data.shape[TDIM]  # 等于 idxs.shape[0]

    subsampled_list = []
    for i in range(frames):
        # data[:, i] : (slice, ro, spokes, coils)
        # data[:, i][:, :, idxs[i]] : (slice, ro, K_sub, coils)
        subsampled_list.append(data[:, i][:, :, idxs[i]])
    subsampled = np.stack(subsampled_list, axis=1)  # (slice, frame, ro, K_sub, coils)
    return subsampled

# =========================
# Full pipeline: acquisition_from_harvard_data
# =========================

class SimpleRadialAcquisition:
    """
    一个非常简化的采集类，只保存：
    - data: (coils, frames, spokes, ro), complex
    - angles: (frames, spokes)
    - trajs: (frames, spokes, ro, 2) - k-space trajectory coordinates
    后续你可以在别的文件中把它扩展为带 generate_dataset() 等方法的类。
    """
    def __init__(self, data, angles, trajs=None):
        self.data = data
        self.angles = angles
        self.trajs = trajs if trajs is not None else self._generate_trajectories()

    def _generate_trajectories(self):
        """
        从angles生成k-space trajectory坐标
        使用FFT频率（与备份版本一致）

        Returns:
            trajs: (frames, spokes, ro, 2) - k-space coordinates (kx, ky)
        """
        frames, spokes = self.angles.shape
        ro = self.data.shape[-1]  # readout points

        # 使用FFT频率生成径向坐标（与备份版本的get_freqs一致）
        # fftfreq(n) 返回 [0, 1, ..., n/2-1, -n/2, ..., -1] / n
        # fftshift 将其变为 [-n/2, ..., -1, 0, 1, ..., n/2-1] / n
        # 乘以 n 得到 [-n/2, ..., -1, 0, 1, ..., n/2-1]
        # 取负得到 [n/2, ..., 1, 0, -1, ..., -n/2+1]
        from numpy.fft import fftfreq, fftshift
        t = -fftshift(fftfreq(ro) * ro)  # 径向频率坐标

        # 为每个spoke生成trajectory
        trajs = np.zeros((frames, spokes, ro, 2))
        for f in range(frames):
            for s in range(spokes):
                theta = self.angles[f, s]
                trajs[f, s, :, 0] = t * np.cos(theta)  # kx
                trajs[f, s, :, 1] = t * np.sin(theta)  # ky

        return trajs

    def generate_dataset(self):
        """
        占位方法：返回 (train_X, train_Y)
        这里只是示例，方便你以后对接 INR。
        你可以在这里实现把 (coils, frames, spokes, ro)
        展开成 (N_samples, 2) 的 k-space 坐标 + 复数采样。
        """
        raise NotImplementedError("generate_dataset() 请在 SimpleRadialAcquisition 里自行实现")


def acquisition_from_harvard_data(
    chosen_patient='P01',
    pad_removal_mode='aggressive',
    sub_spokes_per_frame=14,
    hermitic_fill=None,
    tiny_number=1,
    sampling_mode='standard_grasp'
):
    """
    主入口：
    - 输入 patient id、是否 hermitic 填充、子采样 spokes 数量等
    - 输出:
        rad_full_acq: SimpleRadialAcquisition（full）
        rad_undersampled_acq: SimpleRadialAcquisition（子采样）

    Args:
        sampling_mode: 采样模式选择
            - 'standard_grasp': 标准GRASP（帧内均匀+帧间旋转）【推荐】
            - 'pseudo_golden': 伪黄金角（连续黄金角分组）【旧版本】
    """
    patient_data = load_patient_data(chosen_patient)
    # (1, frame, ro, spokes, coils, 2) -> complex
    complexdata = patient_data[..., 0] + 1j * patient_data[..., 1]
    print(f"Complex data is{'' if is_partial_echo(complexdata) else ' not'} a partial echo")

    if hermitic_fill is not None:
        print("Hermitic filling of partial echo...")
        complexdata = hermitic_filling_left_padding(complexdata, RODIM)

    print(f"Applying {pad_removal_mode} padding removal")
    complexdata = padding_removal(complexdata, RODIM, pad_removal_mode)
    complexdata = make_even_dim_at_axis(complexdata, RODIM)
    print(f"Processed complex data is{'' if is_partial_echo(complexdata) else ' not'} a partial echo. Shape {complexdata.shape}")

    spokes_per_frame = complexdata.shape[SPKDIM]
    nframes = complexdata.shape[TDIM]

    full_time_angles = generate_uniform_radial_angles(nframes, spokes_per_frame)
    full_acquisitions = harvard_format_to_standard_radial_acquisitions(complexdata)  # (coils, frames, spokes, ro)

    # 选择采样模式
    if sampling_mode == 'standard_grasp':
        print(f"Using standard GRASP sampling (intra-frame uniform + inter-frame golden angle rotation)")
        sub_idxs = standard_grasp_subsampling_indexs(full_time_angles, sub_spokes_per_frame, tiny_number)
    elif sampling_mode == 'pseudo_golden':
        print(f"Using pseudo golden angle sampling (consecutive golden angles grouped)")
        sub_idxs = pseudo_golden_subsampling_indexs(full_time_angles, sub_spokes_per_frame, tiny_number)
    else:
        raise ValueError(f"Unknown sampling_mode: {sampling_mode}. Choose 'standard_grasp' or 'pseudo_golden'.")
    time_angles = subsampling_framespoke_array_with_per_frame_pattern(full_time_angles, sub_idxs)
    subsampled_complexdata = subsampling_standard_array_with_per_frame_pattern(complexdata, sub_idxs)
    undersampled_acquisitions = harvard_format_to_standard_radial_acquisitions(subsampled_complexdata)

    rad_full_acq = SimpleRadialAcquisition(full_acquisitions, full_time_angles)
    rad_undersampled_acq = SimpleRadialAcquisition(undersampled_acquisitions, time_angles)

    return rad_full_acq, rad_undersampled_acq