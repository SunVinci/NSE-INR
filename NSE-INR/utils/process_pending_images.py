"""处理等待处理文件夹中的图像：生成细节图和误差图"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import sys

sys.path.append(str(Path(__file__).parent))
sys.path.insert(0, '/home/sunvinci/bart-0.7.00/python')

from quick_test_inr import load_or_generate_data
from utils.image_processing import BeforeLinRegNormalizer, Flipper
from config.patient_config import correctFlip, PATIENTS_HEART_LOCATION

# ========== 配置 ==========
PATIENT = 'P01'
PENDING_DIR = Path('./结果/等待处理')
OUTPUT_DIR = Path('./结果/已处理')
DPI = 300
SATURATION = 0.4
DISPLAY_MARGIN = 10

# ROI配置（与generate_figures.py保持一致）
PAPILLARY_ROI = {
    'systole': [48, 70, 65, 65],  # [x, y, w, h]
    'diastole': [47, 68, 68, 68],
}

OUTPUT_DIR.mkdir(exist_ok=True)

# ========== 加载GT数据 ==========
print("加载GT数据...")
gt_data = load_or_generate_data(PATIENT, sub_spokes_per_frame=64)
gt_raw = gt_data['gt_images']
crop_ns = PATIENTS_HEART_LOCATION[PATIENT]

improc = BeforeLinRegNormalizer(gt_raw, crop_ns)
if PATIENT in correctFlip and not correctFlip[PATIENT]:
    improc = Flipper(improc, axis=0)

gt_proc = improc.process(gt_raw)
vmax = np.abs(gt_proc).max()
m = DISPLAY_MARGIN
gt_vis = np.clip(np.abs(gt_proc) / (SATURATION * vmax), 0, 1)[m:-m, m:-m, :]

# ========== 辅助函数 ==========
def load_image_as_normalized(img_path):
    """加载PNG图像并转换为归一化数组"""
    img = Image.open(img_path).convert('L')  # 转为灰度
    arr = np.array(img).astype(np.float32) / 255.0  # 归一化到[0,1]
    return arr

def save_annotated(vis_2d, label, phase):
    """保存标注图（带ROI框和切线）"""
    roi = PAPILLARY_ROI[phase]
    x, y, w, h = roi

    fig, ax = plt.subplots(figsize=(6, 6), dpi=DPI)
    ax.imshow(vis_2d, cmap='gray', vmin=0, vmax=1)
    rect = plt.Rectangle((x, y), w, h, linewidth=6, edgecolor='orange',
                          facecolor='none', linestyle='--')
    ax.add_patch(rect)
    cut_x = int(w * 0.65)
    ax.axvline(x=x + cut_x, color='skyblue', linestyle='--', linewidth=6)
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(OUTPUT_DIR / f'{label}_{phase}_annotated.png',
                dpi=DPI, bbox_inches='tight', pad_inches=0)
    plt.close()

def save_zoom(vis_2d, label, phase):
    """保存ROI放大图"""
    roi = PAPILLARY_ROI[phase]
    x, y, w, h = roi

    fig, ax = plt.subplots(figsize=(6, 6), dpi=DPI)
    ax.imshow(vis_2d[y:y+h, x:x+w], cmap='gray', vmin=0, vmax=1)
    for spine in ax.spines.values():
        spine.set_edgecolor('orange')
        spine.set_linestyle('--')
        spine.set_linewidth(7)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    plt.tight_layout(pad=0)
    plt.savefig(OUTPUT_DIR / f'{label}_{phase}_zoom.png',
                dpi=DPI, bbox_inches='tight', pad_inches=0)
    plt.close()

def save_error_zoom(pred_2d, gt_2d, label, phase):
    """保存ROI误差图"""
    roi = PAPILLARY_ROI[phase]
    x, y, w, h = roi

    gt_roi = gt_2d[y:y+h, x:x+w]
    pred_roi = pred_2d[y:y+h, x:x+w]
    err = np.abs(pred_roi - gt_roi)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=DPI)
    ax.imshow(err, cmap='YlGn', vmin=0, vmax=0.1)
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(OUTPUT_DIR / f'{label}_{phase}_error.png',
                dpi=DPI, bbox_inches='tight', pad_inches=0)
    plt.close()

def compute_metrics(pred_2d, gt_2d, phase):
    """计算ROI评估指标"""
    roi = PAPILLARY_ROI[phase]
    x, y, w, h = roi

    gt_roi = gt_2d[y:y+h, x:x+w]
    pred_roi = pred_2d[y:y+h, x:x+w]

    mae = np.mean(np.abs(pred_roi - gt_roi))
    rmse = np.sqrt(np.mean((pred_roi - gt_roi)**2))
    psnr = 20 * np.log10(1.0 / rmse) if rmse > 0 else float('inf')

    return {'MAE': mae, 'RMSE': rmse, 'PSNR': psnr}

def save_xt_profile(vis_3d, label, save_error=False):
    """保存x-t时空剖面"""
    roi_s = PAPILLARY_ROI['systole']
    cut_col = roi_s[0] + int(roi_s[2] * 0.65)
    xt = vis_3d[:, cut_col, :].T

    fig, ax = plt.subplots(figsize=(6, 1.5), dpi=DPI)
    ax.imshow(xt, cmap='gray', vmin=0, vmax=1, aspect='auto')
    for spine in ax.spines.values():
        spine.set_edgecolor('skyblue')
        spine.set_linestyle('--')
        spine.set_linewidth(5)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    plt.tight_layout(pad=0)
    plt.savefig(OUTPUT_DIR / f'{label}_xt_profile.png',
                dpi=DPI, bbox_inches='tight', pad_inches=0)
    plt.close()

    if save_error:
        gt_xt = gt_vis[:, cut_col, :].T
        err_xt = np.abs(xt - gt_xt)

        fig, ax = plt.subplots(figsize=(6, 1.5), dpi=DPI)
        ax.imshow(err_xt, cmap='YlGn', vmin=0, vmax=0.1, aspect='auto')
        for spine in ax.spines.values():
            spine.set_edgecolor('skyblue')
            spine.set_linestyle('--')
            spine.set_linewidth(7)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        plt.tight_layout(pad=0)
        plt.savefig(OUTPUT_DIR / f'{label}_xt_profile_error.png',
                    dpi=DPI, bbox_inches='tight', pad_inches=0)
        plt.close()

def compute_xt_metrics(vis_3d):
    """计算x-t profile评估指标"""
    roi_s = PAPILLARY_ROI['systole']
    cut_col = roi_s[0] + int(roi_s[2] * 0.65)

    gt_xt = gt_vis[:, cut_col, :].T
    pred_xt = vis_3d[:, cut_col, :].T

    mae = np.mean(np.abs(pred_xt - gt_xt))
    rmse = np.sqrt(np.mean((pred_xt - gt_xt)**2))
    psnr = 20 * np.log10(1.0 / rmse) if rmse > 0 else float('inf')

    return {'MAE': mae, 'RMSE': rmse, 'PSNR': psnr}

# ========== 处理图像 ==========
print("扫描等待处理文件夹...")
image_files = sorted(PENDING_DIR.glob('*.png'))

if not image_files:
    print("未找到待处理图像！")
    sys.exit(1)

print(f"找到 {len(image_files)} 张图像")

# 映射文件名到phase
phase_map = {}
pred_frames = {}  # 存储每个phase的预测帧
for img_path in image_files:
    name = img_path.stem.upper()
    if 'SYSTOLE' in name:
        phase = 'systole'
        phase_map[img_path] = phase
        pred_frames[phase] = img_path
    elif 'DIASTOLE' in name:
        phase = 'diastole'
        phase_map[img_path] = phase
        pred_frames[phase] = img_path
    else:
        print(f"警告：无法识别 {img_path.name} 的phase，跳过")

# 获取对应的GT帧
frame_indices = {'systole': 6, 'diastole': 22}

# 检查是否有两个phase的图像（用于生成x-t profile）
has_both_phases = 'systole' in pred_frames and 'diastole' in pred_frames

# 如果有两个phase，构建完整的3D体积用于x-t profile
if has_both_phases:
    print("\n检测到两个phase，将生成x-t时空剖面...")
    # 加载两个预测帧
    pred_systole = load_image_as_normalized(pred_frames['systole'])
    pred_diastole = load_image_as_normalized(pred_frames['diastole'])

    # 调整尺寸以匹配GT
    gt_shape = gt_vis.shape[:2]
    if pred_systole.shape != gt_shape:
        from scipy.ndimage import zoom
        scale_y = gt_shape[0] / pred_systole.shape[0]
        scale_x = gt_shape[1] / pred_systole.shape[1]
        pred_systole = zoom(pred_systole, (scale_y, scale_x), order=1)
        pred_diastole = zoom(pred_diastole, (scale_y, scale_x), order=1)

    # 构建3D体积：将预测帧插入到对应的时间位置
    pred_3d = np.zeros_like(gt_vis)
    pred_3d[:, :, frame_indices['systole']] = pred_systole
    pred_3d[:, :, frame_indices['diastole']] = pred_diastole

    # 对其他帧进行线性插值（简单处理）
    for t in range(gt_vis.shape[2]):
        if t < frame_indices['systole']:
            pred_3d[:, :, t] = pred_systole
        elif t > frame_indices['diastole']:
            pred_3d[:, :, t] = pred_diastole
        elif frame_indices['systole'] < t < frame_indices['diastole']:
            alpha = (t - frame_indices['systole']) / (frame_indices['diastole'] - frame_indices['systole'])
            pred_3d[:, :, t] = (1 - alpha) * pred_systole + alpha * pred_diastole

# 生成文档
doc = [f"# 误差图评估指标\n\n**患者**: {PATIENT}\n**方法**: 待处理图像\n\n---\n\n"]

for img_path, phase in phase_map.items():
    label = img_path.stem  # 使用原文件名作为标签
    print(f"\n处理 {img_path.name} ({phase})...")

    # 加载预测图像
    pred_2d = load_image_as_normalized(img_path)

    # 获取对应的GT帧
    frame_idx = frame_indices[phase]
    gt_2d = gt_vis[:, :, frame_idx]

    # 检查尺寸是否匹配
    if pred_2d.shape != gt_2d.shape:
        print(f"  警告：尺寸不匹配 pred={pred_2d.shape} vs gt={gt_2d.shape}")
        # 尝试调整大小
        from scipy.ndimage import zoom
        scale_y = gt_2d.shape[0] / pred_2d.shape[0]
        scale_x = gt_2d.shape[1] / pred_2d.shape[1]
        pred_2d = zoom(pred_2d, (scale_y, scale_x), order=1)
        print(f"  已调整为 {pred_2d.shape}")

    # 生成图像
    save_annotated(pred_2d, label, phase)
    save_zoom(pred_2d, label, phase)
    save_error_zoom(pred_2d, gt_2d, label, phase)

    # 计算指标
    metrics = compute_metrics(pred_2d, gt_2d, phase)

    doc.append(f"## {label}\n\n")
    doc.append(f"### {label}_{phase}_error.png\n")
    doc.append(f"- **阶段**: {phase}\n")
    doc.append(f"- **MAE**: {metrics['MAE']:.6f}\n")
    doc.append(f"- **RMSE**: {metrics['RMSE']:.6f}\n")
    doc.append(f"- **PSNR**: {metrics['PSNR']:.2f} dB\n\n")

    print(f"  ✓ 已生成：标注图、放大图、误差图")
    print(f"  指标：MAE={metrics['MAE']:.6f}, PSNR={metrics['PSNR']:.2f}dB")

# 生成x-t profile（如果有两个phase）
if has_both_phases:
    print("\n生成x-t时空剖面...")
    method_label = "1"  # 使用通用标签
    save_xt_profile(pred_3d, method_label, save_error=True)

    # 计算x-t指标
    xt_metrics = compute_xt_metrics(pred_3d)
    doc.append(f"## x-t时空剖面\n\n")
    doc.append(f"### {method_label}_xt_profile_error.png\n")
    doc.append(f"- **类型**: x-t时空剖面\n")
    doc.append(f"- **MAE**: {xt_metrics['MAE']:.6f}\n")
    doc.append(f"- **RMSE**: {xt_metrics['RMSE']:.6f}\n")
    doc.append(f"- **PSNR**: {xt_metrics['PSNR']:.2f} dB\n\n")

    print(f"  ✓ 已生成：x-t剖面图、x-t误差图")
    print(f"  指标：MAE={xt_metrics['MAE']:.6f}, PSNR={xt_metrics['PSNR']:.2f}dB")

# 保存文档
doc_path = OUTPUT_DIR / '误差图评估指标.md'
with open(doc_path, 'w', encoding='utf-8') as f:
    f.writelines(doc)

print(f"\n✓ 完成！所有图像和文档已保存到 {OUTPUT_DIR}")
print(f"✓ 指标文档：{doc_path}")
