"""可视化 Gabor 处理过程，并对比干净样本与对抗样本。

在项目根目录运行（默认取 cw / resnet18 / 最大 ε 的一次运行）：
    python scripts/visualize_gabor_process.py
    python scripts/visualize_gabor_process.py --attack pgd --epsilon 4 --model vgg16
    python scripts/visualize_gabor_process.py --attack cw-l2 --sample 00003
    python scripts/visualize_gabor_process.py --num-samples 128 --device cpu

脚本按项目的推理流程逐级展开同一对（干净，对抗）图像：

    输入像素 → 反射填充 → FFT × Gabor 频域掩膜 → IFFT 取模
             → 同尺度方向能量合并（Gabor 视图）
             → 竞争编码（compete_orientation，默认 real_min）
             → Gabor 引导滤波输出（防御变换）

输出图（默认 results/gabor_visualization/<攻击>_<模型>_<强度>_session<N>/）：
    01_gabor_filterbank.png/pdf   6×6 滤波器组逐滤波器响应，干净/对抗两块
    02_gabor_views.png/pdf        逐尺度 Gabor 能量视图及差异（相关/dB）
    03_orientation_codes.png/pdf  逐尺度竞争方向码及编码变化图（一致率）
    04_guided_output.png/pdf      Gabor 引导滤波输出及残余扰动
    05_statistics.png/pdf         N 对样本的分尺度统计曲线与 S×O 热图
    metrics.csv                   逐图、逐尺度的相关/能量比/一致率/角度误差
    run_info.json                 本次运行的参数与汇总

注意：Gabor 视图在展示时逐图线性归一化到 [0, 1]（与 defense.guided 一致），
所以不同图像、不同尺度的亮度不能直接横向比较；响应相关与能量比使用未归一化
的解析幅度计算。滤波器组图也按每个滤波器自身的幅度归一化。
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from data.dataset import IMAGE_SIZE  # noqa: E402
from defense.gabor import (  # noqa: E402
    DEFAULT_ORIENTATIONS, DEFAULT_WAVELENGTHS, REAL_DOMINANCE,
    angular_error_deg, code_agreement, compete_orientation, dominant_orientation,
    energy_ratio_db, gabor_magnitude, magnitude_correlation, make_gabor_bank,
)
from defense.identity_anchor import ANCHOR_RULES, DEFAULT_DOMINANCE  # noqa: E402
from defense.guided import gabor_views, guided_filter  # noqa: E402
from models.manager import (  # noqa: E402
    DEFAULT_CONFIG, load_config, resolve_path, select_device,
)
from utils.attack_runs import epsilon_of  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--attack', default='cw',
                        choices=['pgd', 'bim', 'cw', 'cw-l2', 'apgd'],
                        help='对抗样本的攻击方法，默认 cw（L∞ 版本）')
    parser.add_argument('--model', default='resnet18',
                        help='生成对抗样本所用的模型，默认 resnet18')
    parser.add_argument('--epsilon', type=float,
                        help='epsN 预算（单位 1/255）；默认取该次攻击下最大的 ε')
    parser.add_argument('--session', type=int, help='同济采集批次，1 或 2')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='模型登记与数据集配置文件')
    parser.add_argument('--data-root', type=Path, help='包含 Tongji/ROI 的数据根目录')
    parser.add_argument('--adv-root', type=Path,
                        help='对抗样本根目录，默认读取 attacks.output_dir')
    parser.add_argument('--sample', help='用于定性图的样本编号，如 00001')
    parser.add_argument('--num-samples', type=int, default=64,
                        help='统计图的配对样本数，默认 64（优先取攻击成功的样本）')

    parser.add_argument('--wavelengths', type=float, nargs='+',
                        default=list(DEFAULT_WAVELENGTHS),
                        help='Gabor 载波波长 λ（像素），默认 4 6 8 12 16 24')
    parser.add_argument('--orientations', type=int, default=DEFAULT_ORIENTATIONS,
                        help='等分 180° 的方向数，默认 6')
    parser.add_argument('--sigma-ratio', type=float, default=0.56,
                        help='空间包络标准差 / λ，默认 0.56')
    parser.add_argument('--gamma', type=float, default=0.5,
                        help='包络长宽比，默认 0.5')
    parser.add_argument('--pad-ratio', type=float, default=3.0,
                        help='反射填充宽度 = pad_ratio × 最大包络标准差，默认 3')
    parser.add_argument('--dominance', default=DEFAULT_DOMINANCE, choices=ANCHOR_RULES,
                        help='方向码竞争规则，默认 real_min（实部最小）')

    parser.add_argument('--guide-wavelengths', type=float, nargs='+',
                        default=[12.0, 16.0, 24.0],
                        help='引导滤波展示的尺度，默认 12 16 24')
    parser.add_argument('--guide-radius', type=int, default=1,
                        help='引导滤波窗口半径，默认 1（实验脚本默认值）')
    parser.add_argument('--guide-eps', type=float, default=1e-5,
                        help='引导滤波正则项，掌纹默认 1e-5')
    parser.add_argument('--guide-pool', default='energy',
                        choices=['energy', 'mean', 'max'],
                        help='同尺度方向合并方式，默认 energy')

    parser.add_argument('--device', default='auto', help='auto、cpu 或 cuda[:编号]')
    parser.add_argument('--batch-size', type=int, default=8, help='统计时的图像批量')
    parser.add_argument('--filter-chunk', type=int, default=8,
                        help='一次逆变换的滤波器数量，仅影响显存占用')
    parser.add_argument('--output', type=Path, help='结果输出目录')
    return parser.parse_args()


def setup_matplotlib():
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def save_figure(figure, prefix):
    png_path = prefix.with_suffix('.png')
    figure.savefig(png_path, dpi=220, bbox_inches='tight')
    figure.savefig(prefix.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(figure)
    return png_path


def find_run_dir(adv_root, attack, model, session, epsilon):
    """定位一次攻击的 session 目录，返回 (运行目录, session 目录, ε)。"""
    base = Path(adv_root) / attack / model
    if not base.is_dir():
        raise SystemExit(f'找不到对抗样本目录：{base}')
    runs = sorted(directory for directory in base.iterdir()
                  if directory.is_dir() and (directory / f'session{session}').is_dir())
    if not runs:
        raise SystemExit(f'{base} 下没有 session{session} 的运行')
    eps_runs = {epsilon_of(directory.name): directory for directory in runs
                if epsilon_of(directory.name) is not None}

    if epsilon is not None:
        if float(epsilon) not in eps_runs:
            choices = '、'.join(sorted(f'{value:g}' for value in eps_runs)) or '无'
            raise SystemExit(f'{base} 下没有 ε={epsilon:g}/255 的运行；可选 ε={choices}')
        run = eps_runs[float(epsilon)]
    elif eps_runs:
        run = eps_runs[max(eps_runs)]
    elif len(runs) == 1:
        run = runs[0]
    else:
        names = '、'.join(directory.name for directory in runs)
        raise SystemExit(f'{base} 下有多个运行（{names}），请用 --epsilon 指定')
    return run, run / f'session{session}', epsilon_of(run.name)


def read_metadata(session_dir):
    """读取逐图 metadata.csv，返回 filename stem → 行字典。"""
    path = Path(session_dir) / 'metadata.csv'
    if not path.is_file():
        raise SystemExit(f'缺少 {path}')
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            rows[Path(row['filename']).stem] = row
    return rows


def normalize_sample(value):
    text = str(value).strip()
    text = Path(text).stem
    return text.zfill(5) if text.isdigit() else text


def choose_pairs(metadata, data_root, session, sample, num_samples):
    """挑选定性图样本与统计样本，返回 [(stem, 干净路径, 对抗路径), ...]。"""
    directory = Path(data_root).resolve() / 'Tongji' / 'ROI' / f'session{session}'
    stems = sorted(metadata)
    success = [stem for stem in stems if metadata[stem].get('success') == '1']
    pool = success if len(success) >= num_samples else stems

    primary = normalize_sample(sample) if sample else None
    if primary is not None and primary not in metadata:
        raise SystemExit(f'样本 {primary} 不在 metadata.csv 中；可选 {stems[0]}–{stems[-1]}')
    if primary is None:
        primary = pool[0]

    count = max(1, int(num_samples))
    if count >= len(pool):
        selected = list(pool)
    else:
        # 在全体（优先成功）样本上等距抽样，避免只看前几十张。
        indices = np.linspace(0, len(pool) - 1, count).round().astype(int)
        selected = [pool[index] for index in sorted(set(indices.tolist()))]
    if primary not in selected:
        selected = [primary] + selected

    return primary, selected, directory


# 与 scripts/generate_adv.py 完全一致：先对 PIL 图做双线性缩放，再转张量。
# 若改成“先转张量再缩放”，干净图会与对抗图出现最多 1/255 的重采样偏差。
PIXEL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def load_gray(path):
    """读取灰度图并缩放到 224×224，返回 [1, 1, H, W]、取值 [0, 1]。"""
    with Image.open(path) as image:
        image = image.convert('L')
        tensor = PIXEL_TRANSFORM(image)
    return tensor.unsqueeze(0)


def load_pairs(pairs, directory, adv_dir):
    """把样本 stem 列表读成批量的干净/对抗张量。"""
    clean, adv, found = [], [], []
    for stem in pairs:
        clean_path = Path(directory) / f'{stem}.bmp'
        adv_path = Path(adv_dir) / f'{stem}.png'
        if not clean_path.is_file() or not adv_path.is_file():
            print(f'  [跳过] {stem}：缺少干净或对抗图片')
            continue
        clean.append(load_gray(clean_path))
        adv.append(load_gray(adv_path))
        found.append(stem)
    if not clean:
        raise SystemExit('没有可用的配对样本')
    return torch.cat(clean), torch.cat(adv), found


def pair_metrics(clean, adv, bank, dominance, filter_chunk):
    """计算一对（或一批）图像的逐滤波器与逐尺度指标。"""
    with torch.no_grad():
        magnitude = gabor_magnitude(torch.cat([clean, adv], dim=0), bank,
                                   filter_chunk=filter_chunk)
        clean_mag = magnitude[:clean.shape[0]]
        adv_mag = magnitude[clean.shape[0]:]
        corr = magnitude_correlation(clean_mag, adv_mag)       # [N, S*O]
        energy = energy_ratio_db(clean_mag, adv_mag)           # [N, S*O]
        if dominance == REAL_DOMINANCE:
            codes = compete_orientation(torch.cat([clean, adv]), bank,
                                        dominance, filter_chunk)
        else:
            # max / min 直接复用已算好的幅值，避免重复一次 FFT。
            codes = dominant_orientation(magnitude, bank, dominance)
        clean_codes = codes[:clean.shape[0]]
        adv_codes = codes[clean.shape[0]:]
        agree = code_agreement(clean_codes, adv_codes)         # [N, S]
        angle = angular_error_deg(clean_codes, adv_codes, bank)  # [N, S]
    scales = bank.num_scales
    orientations = bank.num_orientations
    corr = corr.reshape(-1, scales, orientations)
    energy = energy.reshape(-1, scales, orientations)
    # 同一尺度内对方向取均值；NaN（能量极小、相关无定义）用 nan 忽略。
    return {
        'corr': corr.cpu().numpy(),
        'energy': energy.cpu().numpy(),
        'corr_scale': np.nanmean(corr.cpu().numpy(), axis=2),
        'energy_scale': np.nanmean(energy.cpu().numpy(), axis=2),
        'agree': agree.cpu().numpy(),
        'angle': angle.cpu().numpy(),
        'codes': codes.cpu(),
    }


def scale_list(bank):
    return [float(value) for value in bank.wavelengths.reshape(
        bank.num_scales, bank.num_orientations)[:, 0]]


def angle_list(bank):
    return [float(value) for value in bank.scale_angles]


def structure_of(wavelength):
    if wavelength < 8:
        return '细粒度纹理'
    if wavelength < 16:
        return '褶皱'
    return '掌纹主线'


def image_of(tensor):
    """[1, 1, H, W] → [H, W] numpy。"""
    return tensor.detach().cpu()[0, 0].numpy()


def draw_context_row(figure, spec, clean, adv, metadata_row, columns=6):
    """在网格顶部画输入、对抗与归一化扰动三张图。

    columns 是 GridSpec 的列数：6 列时每张图跨 2 列，3 列时各占 1 列。
    """
    if columns == 13:
        # 逐滤波器对比图：6 干净 + 1 间隔列 + 6 对抗。
        positions = [spec[0, 0:4], spec[0, 4:8], spec[0, 9:13]]
    else:
        span = columns // 3
        positions = [spec[0, index * span:(index + 1) * span]
                     for index in range(3)]
    axes = [figure.add_subplot(position) for position in positions]
    residual = image_of(adv) - image_of(clean)
    peak = float(np.abs(residual).max())
    linf = peak * 255.0

    axes[0].imshow(image_of(clean), cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('干净样本', fontsize=11)
    axes[1].imshow(image_of(adv), cmap='gray', vmin=0, vmax=1)
    limit = peak if peak > 0 else 1.0
    image = axes[2].imshow(residual, cmap='RdBu_r', vmin=-limit, vmax=limit)
    axes[2].set_title(f'扰动（对称归一化）\nL∞ = {linf:.2f}/255', fontsize=10)
    figure.colorbar(image, ax=axes[2], fraction=0.046, pad=0.02)

    title = '对抗样本'
    if metadata_row:
        note = (f'标签 {metadata_row.get("label", "?")}，预测 '
                f'{metadata_row.get("clean_pred", "?")} → '
                f'{metadata_row.get("adv_pred", "?")}')
        if metadata_row.get('success') == '1':
            note += '（攻击成功）'
        title += f'\n{note}'
    axes[1].set_title(title, fontsize=9)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    return axes


def plot_filterbank(clean, adv, bank, metadata_row, prefix, filter_chunk):
    """图 1：逐尺度 × 方向的滤波器组响应，每行左干净、右对抗。"""
    with torch.no_grad():
        magnitude = gabor_magnitude(torch.cat([clean, adv], dim=0), bank,
                                   filter_chunk=filter_chunk).cpu().numpy()
    clean_mag, adv_mag = magnitude[0], magnitude[1]
    scales, orientations = bank.num_scales, bank.num_orientations
    wavelengths = scale_list(bank)
    angles = angle_list(bank)
    columns = 2 * orientations + 1      # 中间留一列间隔，区分干净/对抗块

    figure = plt.figure(figsize=(1.5 * columns, 1.8 * (scales + 1) + 1.2))
    spec = GridSpec(scales + 1, columns, figure=figure,
                    top=0.93, bottom=0.02, hspace=0.36, wspace=0.06)
    draw_context_row(figure, spec, clean, adv, metadata_row, columns=columns)

    for scale in range(scales):
        # 每个滤波器用自身干净响应的 99.5 分位归一化，干净/对抗共用同一色标。
        base = clean_mag[scale * orientations:(scale + 1) * orientations]
        limits = np.percentile(base, 99.5, axis=(1, 2))
        limits = np.maximum(limits, 1e-8)
        for block, (label, data) in enumerate((
                ('干净', clean_mag), ('对抗', adv_mag))):
            offset = block * (orientations + 1)
            for orientation in range(orientations):
                axis = figure.add_subplot(spec[scale + 1, offset + orientation])
                index = scale * orientations + orientation
                filtered = data[index] / limits[orientation]
                axis.imshow(np.clip(filtered, 0, 1), cmap='gray', vmin=0, vmax=1)
                axis.set_xticks([])
                axis.set_yticks([])
                if scale == 0:
                    axis.set_title(f'θ={angles[orientation]:g}°', fontsize=9)
                if orientation == 0:
                    axis.set_ylabel(f'{label}\nλ={wavelengths[scale]:g}',
                                    labelpad=3, fontsize=9)

    figure.suptitle(
        f'Gabor 滤波器组响应：干净 vs 对抗（{metadata_row.get("filename", "")}）\n'
        f'每行左侧 {orientations} 列为干净响应、右侧 {orientations} 列为对抗响应；'
        '每个滤波器按自身 99.5 分位归一化',
        fontsize=13, y=0.99)
    return save_figure(figure, prefix)


def plot_views(clean, adv, bank, metrics, metadata_row, prefix):
    """图 2：多尺度 Gabor 能量视图及干净/对抗差异。"""
    views = gabor_views(torch.cat([clean, adv], dim=0), bank,
                        pool='energy').cpu().numpy()
    clean_view, adv_view = views[0], views[1]
    scales = bank.num_scales
    wavelengths = scale_list(bank)
    angles = angle_list(bank)

    figure = plt.figure(figsize=(10.5, 1.9 * (scales + 1) + 1.2))
    spec = GridSpec(scales + 1, 3, figure=figure, top=0.94, bottom=0.02,
                    hspace=0.34, wspace=0.08)
    draw_context_row(figure, spec, clean, adv, metadata_row, columns=3)

    for scale in range(scales):
        difference = np.abs(adv_view[scale] - clean_view[scale])
        peak = float(difference.max()) if difference.size else 0.0
        limit = peak if peak > 1e-8 else 1.0
        corr = metrics['corr_scale'][0, scale]
        energy = metrics['energy_scale'][0, scale]
        panel = (
            (clean_view[scale], 'gray', {}),
            (adv_view[scale], 'gray', {}),
            (difference, 'magma', {'vmin': 0, 'vmax': limit}),
        )
        for column, (data, cmap, limits) in enumerate(panel):
            axis = figure.add_subplot(spec[scale + 1, column])
            image = axis.imshow(data, cmap=cmap, **limits)
            axis.set_xticks([])
            axis.set_yticks([])
            if scale == 0:
                axis.set_title(['干净 Gabor 视图', '对抗 Gabor 视图', '绝对差异'][column],
                               fontsize=11)
            if column == 0:
                axis.set_ylabel(f'λ={wavelengths[scale]:g}\n'
                                f'{structure_of(wavelengths[scale])}', fontsize=9)
                axis.set_xlabel(f'响应相关 {corr:+.3f}　'
                                f'能量比 {energy:+.2f} dB', fontsize=9)
            if column == 2:
                figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)

    figure.suptitle(
        f'多尺度 Gabor 能量视图（λ, {len(angles)} 个方向取能量）\n'
        '视图逐图归一化到 [0, 1]；相关与能量比用未归一化解析幅度计算',
        fontsize=13, y=0.995)
    return save_figure(figure, prefix)


def plot_codes(clean, adv, bank, metrics, metadata_row, dominance, prefix):
    """图 3：逐尺度竞争方向码，以及编码变化图。"""
    codes = metrics['codes'].numpy()
    clean_codes, adv_codes = codes[0], codes[1]
    scales, orientations = bank.num_scales, bank.num_orientations
    wavelengths = scale_list(bank)
    angles = angle_list(bank)
    changed_cmap = ListedColormap(['white', 'crimson'])

    figure = plt.figure(figsize=(11.5, 1.9 * (scales + 1) + 1.2))
    spec = GridSpec(scales + 1, 3, figure=figure, top=0.94, bottom=0.02,
                    hspace=0.34, wspace=0.08)
    draw_context_row(figure, spec, clean, adv, metadata_row, columns=3)

    for scale in range(scales):
        agreement = metrics['agree'][0, scale] * 100.0
        angle = metrics['angle'][0, scale]
        panels = (
            (clean_codes[scale], 'hsv', {'vmin': 0, 'vmax': orientations},
             '干净方向码'),
            (adv_codes[scale], 'hsv', {'vmin': 0, 'vmax': orientations},
             '对抗方向码'),
            ((clean_codes[scale] != adv_codes[scale]).astype(np.float32),
             changed_cmap, {'vmin': 0, 'vmax': 1}, '编码变化（红）'),
        )
        for column, (data, cmap, limits, caption) in enumerate(panels):
            axis = figure.add_subplot(spec[scale + 1, column])
            axis.imshow(data, cmap=cmap, interpolation='nearest', **limits)
            axis.set_xticks([])
            axis.set_yticks([])
            if scale == 0:
                axis.set_title(caption, fontsize=11)
            if column == 0:
                axis.set_ylabel(f'λ={wavelengths[scale]:g}', fontsize=10)
                axis.set_xlabel(f'一致率 {agreement:.1f}%　'
                                f'角度误差 {angle:.2f}°', fontsize=9)

    rule = {'max': '最大幅值', 'min': '最小幅值',
            REAL_DOMINANCE: '最小实部（CompCode 判决）'}[dominance]
    figure.suptitle(
        f'竞争方向码（{len(angles)} 个方向，竞争规则 = {rule}）\n'
        '方向码按 180° 周期以 hsv 色相显示；红色表示该像素编码发生改变',
        fontsize=13, y=0.995)
    return save_figure(figure, prefix)


def plot_guided(clean, adv, bank, metadata_row, args, prefix):
    """图 4：不同尺度 Gabor 引导滤波的输出及残余扰动。"""
    images = torch.cat([clean, adv], dim=0)
    views = gabor_views(images, bank, pool=args.guide_pool,
                        filter_chunk=args.filter_chunk)
    scales = bank.num_scales
    wavelengths = scale_list(bank)
    indices = []
    for value in args.guide_wavelengths:
        matches = [index for index in range(scales)
                   if abs(wavelengths[index] - float(value)) < 1e-6]
        if not matches:
            raise SystemExit(f'滤波器组不含 λ={value:g}；可选 {wavelengths}')
        indices.append(matches[0])

    outputs = []
    for index in indices:
        filtered = guided_filter(views[:, index:index + 1], images,
                                 args.guide_radius, eps=args.guide_eps)
        outputs.append(filtered.clamp(0, 1))
    rows = [(f'λ={float(value):g}', output) for value, output in
            zip(args.guide_wavelengths, outputs)]
    if len(rows) > 1:
        rows.append(('多尺度平均',
                     torch.stack(outputs, dim=0).mean(dim=0).clamp(0, 1)))
    rows.insert(0, ('原始', images))

    figure = plt.figure(figsize=(10.5, 1.9 * len(rows) + 1.0))
    spec = GridSpec(len(rows), 3, figure=figure, top=0.92, bottom=0.02,
                    hspace=0.3, wspace=0.08)
    for row, (label, batch) in enumerate(rows):
        filtered_clean, filtered_adv = batch[0:1], batch[1:2]
        residual = image_of(filtered_adv) - image_of(filtered_clean)
        linf = float(np.abs(residual).max()) * 255.0
        mean_abs = float(np.abs(residual).mean()) * 255.0
        peak = float(np.abs(residual).max())
        limit = peak if peak > 1e-8 else 1.0
        panels = (
            (image_of(filtered_clean), 'gray', {'vmin': 0, 'vmax': 1}),
            (image_of(filtered_adv), 'gray', {'vmin': 0, 'vmax': 1}),
            (residual, 'RdBu_r', {'vmin': -limit, 'vmax': limit}),
        )
        for column, (data, cmap, limits) in enumerate(panels):
            axis = figure.add_subplot(spec[row, column])
            image = axis.imshow(data, cmap=cmap, **limits)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(['干净', '对抗', '残余扰动'][column], fontsize=11)
            if column == 0:
                axis.set_ylabel(label, fontsize=10)
                axis.set_xlabel(f'残余 L∞ {linf:.2f}/255　'
                                f'平均 |Δ| {mean_abs:.3f}/255', fontsize=9)
            if column == 2:
                figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)

    figure.suptitle(
        'Gabor 引导滤波输出（干净 vs 对抗）\n'
        f'窗口 r={args.guide_radius}，eps={args.guide_eps:g}，'
        f'方向合并 {args.guide_pool}；最后一行是各尺度平均',
        fontsize=13, y=0.995)
    return save_figure(figure, prefix)


def plot_statistics(stems, corr_scale, energy_scale, agree, angle,
                    corr_filter, energy_filter, bank, prefix):
    """图 5：N 对样本的分尺度统计与 S×O 热图。"""
    wavelengths = scale_list(bank)
    angles = angle_list(bank)
    scales, orientations = bank.num_scales, bank.num_orientations

    def summary(values):
        return np.nanmean(values, axis=0), np.nanstd(values, axis=0)

    corr_mean, corr_std = summary(corr_scale)
    energy_mean, energy_std = summary(energy_scale)
    agree_mean, agree_std = summary(agree)
    agree_mean, agree_std = agree_mean * 100.0, agree_std * 100.0
    angle_mean, angle_std = summary(angle)

    figure, axes = plt.subplots(2, 3, figsize=(16.5, 9.0))
    figure.subplots_adjust(top=0.90, bottom=0.07, hspace=0.36, wspace=0.28)

    series = (
        (corr_mean, corr_std, 'Pearson 相关系数', '响应相关', axes[0, 0]),
        (energy_mean, energy_std, 'dB', '对抗/干净能量比', axes[0, 1]),
        (agree_mean, agree_std, '%', '方向码一致率', axes[0, 2]),
        (angle_mean, angle_std, '度', '方向码圆周平均误差', axes[1, 0]),
    )
    for mean, std, unit, title, axis in series:
        axis.errorbar(wavelengths, mean, yerr=std, marker='o', capsize=3,
                      color='#2b6cb0', ecolor='#90cdf4')
        axis.set_xscale('log', base=2)
        axis.set_xticks(wavelengths)
        axis.set_xticklabels([f'{value:g}' for value in wavelengths])
        axis.set_xlabel('波长 λ（像素）')
        axis.set_ylabel(unit)
        axis.set_title(title, fontsize=11)
        axis.grid(alpha=0.25)
        axis.margins(y=0.12)
        for x, y in zip(wavelengths, mean):
            axis.annotate(f'{y:.2f}', (x, y), textcoords='offset points',
                          xytext=(0, 9), ha='center', fontsize=8,
                          bbox=dict(boxstyle='round,pad=0.15', fc='white',
                                    ec='none', alpha=0.8))

    for axis, data, title, cmap, center in (
            (axes[1, 1], np.nanmean(corr_filter, axis=0), '逐滤波器响应相关',
             'viridis', False),
            (axes[1, 2], np.nanmean(energy_filter, axis=0), '逐滤波器能量比（dB）',
             'RdBu_r', True)):
        vmax = float(np.nanpercentile(np.abs(data), 99)) if np.isfinite(data).any() else 1.0
        if center:
            vmin, vmax = -max(0.5, vmax), max(0.5, vmax)
        else:
            low = float(np.nanmin(data))
            vmin, vmax = (min(0.8, low) if np.isfinite(low) else 0.0), 1.0
        image = axis.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
        axis.set_xticks(range(orientations))
        axis.set_xticklabels([f'{value:g}°' for value in angles])
        axis.set_yticks(range(scales))
        axis.set_yticklabels([f'{value:g}' for value in wavelengths])
        axis.set_xlabel('载波方向 θ')
        axis.set_ylabel('波长 λ')
        axis.set_title(title, fontsize=11)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
        midpoint = (vmin + vmax) / 2
        for row in range(scales):
            for column in range(orientations):
                value = data[row, column]
                axis.text(column, row, f'{value:.2f}', ha='center', va='center',
                          fontsize=7, color='white' if value < midpoint else 'black')

    figure.suptitle(
        f'Gabor 响应对抗稳定性：{len(stems)} 对（干净，对抗）样本 '
        f'（均值 ± 标准差；逐尺度对方向取均值）',
        fontsize=13, y=0.985)
    return save_figure(figure, prefix)


def main():
    setup_matplotlib()
    args = parse_args()
    config = load_config(args.config)
    settings = config.get('evaluation', {})
    attack_config = config.get('attacks') or {}

    session = args.session if args.session is not None else settings.get('session', 2)
    data_root = args.data_root or resolve_path(settings.get('data_root', 'data/resources'))
    adv_root = args.adv_root or resolve_path(attack_config.get('output_dir', 'outputs/adv'))
    device = select_device(args.device)

    run_dir, session_dir, epsilon = find_run_dir(
        adv_root, args.attack, args.model, session, args.epsilon)
    metadata = read_metadata(session_dir)
    primary, pair_stems, directory = choose_pairs(
        metadata, data_root, session, args.sample, args.num_samples)

    strength = run_dir.name
    output = args.output or (PROJECT / 'results' / 'gabor_visualization'
                             / f'{args.attack}_{args.model}_{strength}_session{session}')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    bank = make_gabor_bank(
        IMAGE_SIZE, IMAGE_SIZE, wavelengths=args.wavelengths,
        orientations=args.orientations, sigma_ratio=args.sigma_ratio,
        gamma=args.gamma, pad_ratio=args.pad_ratio, device=device)

    print(f'设备 {device}　对抗运行 {run_dir}　ε={epsilon if epsilon is not None else "—"}')
    print(f'配对样本 {len(pair_stems)} 对，定性样本 {primary}，输出 {output}')

    clean_all, adv_all, stems = load_pairs(pair_stems, directory, session_dir)
    clean_all, adv_all = clean_all.to(device), adv_all.to(device)
    if primary not in stems:
        raise SystemExit(f'定性样本 {primary} 缺少图片')
    index = stems.index(primary)

    # 定性图只用选中的一张，放在批量第一位，避免重复计算。
    clean = clean_all[index:index + 1]
    adv = adv_all[index:index + 1]
    primary_metrics = pair_metrics(clean, adv, bank, args.dominance, args.filter_chunk)
    row = metadata.get(primary, {})

    first_figure = plot_filterbank(clean, adv, bank, row,
                                   output / '01_gabor_filterbank',
                                   args.filter_chunk)
    plot_views(clean, adv, bank, primary_metrics, row,
               output / '02_gabor_views')
    plot_codes(clean, adv, bank, primary_metrics, row, args.dominance,
               output / '03_orientation_codes')
    plot_guided(clean, adv, bank, row, args, output / '04_guided_output')
    print(f'定性图已保存：{first_figure.parent}')

    # 统计部分按批处理，避免同时保存太多 Gabor 响应。
    batch_size = max(1, int(args.batch_size))
    corr_scale, energy_scale, agree, angle = [], [], [], []
    corr_filter, energy_filter = [], []
    for start in range(0, len(stems), batch_size):
        stop = min(start + batch_size, len(stems))
        metrics = pair_metrics(clean_all[start:stop], adv_all[start:stop],
                               bank, args.dominance, args.filter_chunk)
        corr_scale.append(metrics['corr_scale'])
        energy_scale.append(metrics['energy_scale'])
        agree.append(metrics['agree'])
        angle.append(metrics['angle'])
        corr_filter.append(metrics['corr'])
        energy_filter.append(metrics['energy'])
        del metrics

    corr_scale = np.concatenate(corr_scale)
    energy_scale = np.concatenate(energy_scale)
    agree = np.concatenate(agree)
    angle = np.concatenate(angle)
    corr_filter = np.concatenate(corr_filter)
    energy_filter = np.concatenate(energy_filter)

    statistics = plot_statistics(stems, corr_scale, energy_scale, agree, angle,
                                 corr_filter, energy_filter, bank,
                                 output / '05_statistics')

    wavelengths = scale_list(bank)
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['filename', 'wavelength', 'corr', 'energy_db',
                         'code_agreement', 'angular_error_deg'])
        for pair, stem in enumerate(stems):
            for scale, wavelength in enumerate(wavelengths):
                writer.writerow([
                    stem, f'{wavelength:g}',
                    f'{corr_scale[pair, scale]:.6f}',
                    f'{energy_scale[pair, scale]:.6f}',
                    f'{agree[pair, scale]:.6f}',
                    f'{angle[pair, scale]:.6f}',
                ])

    run_info = {
        'attack': args.attack,
        'model': args.model,
        'session': session,
        'epsilon_255': epsilon,
        'run_dir': str(run_dir),
        'sample': primary,
        'pairs': len(stems),
        'gabor': {
            'wavelengths': wavelengths,
            'orientations': args.orientations,
            'dominance': args.dominance,
            'sigma_ratio': args.sigma_ratio,
            'gamma': args.gamma,
            'pad_ratio': args.pad_ratio,
            'pad': bank.pad,
        },
        'guided': {
            'wavelengths': list(args.guide_wavelengths),
            'radius': args.guide_radius,
            'eps': args.guide_eps,
            'pool': args.guide_pool,
        },
        'aggregate': {
            'corr_mean': [float(value) for value in np.nanmean(corr_scale, axis=0)],
            'energy_db_mean': [float(value) for value in np.nanmean(energy_scale, axis=0)],
            'agreement_mean': [float(value) for value in np.nanmean(agree, axis=0)],
            'angular_error_mean': [float(value) for value in np.nanmean(angle, axis=0)],
        },
        'figures': [str(output / name) for name in (
            '01_gabor_filterbank.png', '02_gabor_views.png',
            '03_orientation_codes.png', '04_guided_output.png',
            statistics.name)],
        'created_at': datetime.now().isoformat(timespec='seconds'),
    }
    with (output / 'run_info.json').open('w', encoding='utf-8') as file:
        json.dump(run_info, file, ensure_ascii=False, indent=2)

    print('\n分尺度指标（均值 ± 标准差，逐图统计后汇总）')
    print(f"{'λ':>6}{'响应相关':>16}{'能量比 dB':>16}{'编码一致率 %':>18}{'角度误差 °':>16}")
    print('-' * 74)
    for scale, wavelength in enumerate(wavelengths):
        print(f'{wavelength:>6g}'
              f'{np.nanmean(corr_scale[:, scale]):>10.3f} ± '
              f'{np.nanstd(corr_scale[:, scale]):<5.3f}'
              f'{np.nanmean(energy_scale[:, scale]):>10.2f} ± '
              f'{np.nanstd(energy_scale[:, scale]):<5.2f}'
              f'{np.nanmean(agree[:, scale]) * 100:>12.1f} ± '
              f'{np.nanstd(agree[:, scale]) * 100:<5.1f}'
              f'{np.nanmean(angle[:, scale]):>10.2f} ± '
              f'{np.nanstd(angle[:, scale]):<5.2f}')
    print(f'\n输出目录：{output}')


if __name__ == '__main__':
    main()
