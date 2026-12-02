"""验证 Gabor 引导的结构保持变换能否恢复对抗样本的原始模型识别率。

在项目根目录运行：
    python scripts/explorations/evaluate_gabor_defense.py
    python scripts/explorations/evaluate_gabor_defense.py --limit 600 --balance-classes
    python scripts/explorations/evaluate_gabor_defense.py --attack cw --epsilon 4
    python scripts/explorations/evaluate_gabor_defense.py --include-clean   # 同时检查干净样本
    python scripts/explorations/evaluate_gabor_defense.py --model resnet18 --no-save

前置实验的问题：此前的分析发现 Gabor 方向码在对抗扰动下仍有很高的身份
检索 Rank-1，但这不代表用 Gabor 视图引导生成的图像，在原始分类模型中也能
获得高 Top-1 ACC。本脚本不做任何迭代优化或对抗训练，只对已生成的对抗样本
施加一次确定性的结构保持变换，再用原模型直接分类：

    无防御            对抗样本原样送入模型
    高斯滤波          频域高斯低通
    普通低通滤波      与引导滤波同窗口的方窗均值滤波（默认）
                      --ordinary-mode 可切换为频域理想/巴特沃斯低通
    λ=16 引导滤波    Gabor 视图（λ=16）作引导图的引导滤波
    λ=24 引导滤波    Gabor 视图（λ=24）作引导图的引导滤波
    λ={16,24}        两个尺度分别滤波后取平均
    λ={12,16,24}     三个尺度分别滤波后取平均

公平对比的关键是让各方法的平滑强度相当：

    * 引导滤波窗口默认 r=1（3×3），正则项 eps=1e-5。掌纹 ROI 对比度低
      （局部细节约 1%），eps 取 1e-5 相当于保留幅度约 0.3% 以上的结构。
      默认选最小窗口是为了“结构保持”：VGG-16 对平滑非常敏感，实测
      600 张平衡子集上 r=1 时干净 Top-1 约 80%（无变换 83.5%），
      r=2 就降到约 47%，r=3 只剩约 16%。要抑制 PGD/CW-L2 这类强攻击，
      ResNet-18 上通常需要 --guide-radius 2/3，但干净识别率会同步下降，
      VGG-16 在该窗口下已基本失去识别能力；建议配合 --include-clean
      观察干净识别率的代价。
    * 普通低通默认用同半径 r=1 的方窗均值滤波。引导滤波在斜率为 0 时
      正是这个均值滤波，因此这一行是“去掉 Gabor 引导、只保留局部平均”
      的严格对照，可直接判断 Gabor 视图本身是否带来额外收益。
    * 高斯低通的频域半径默认按方窗的空间标准差匹配：
      σ_box = sqrt(r(r+1)/3)，r_freq = 224/(2πσ_box)，r=1 时约 44 频点。
      也可用 --lpf-radius 或 --lpf-wavelength 直接指定。
    * 所有引导尺度共用同一个窗口半径，因此改变 λ 只改变引导图的尺度，
      不改变平滑强度。

Gabor 视图默认取该尺度各方向解析响应能量的平方和开方，逐图归一化到
[0, 1]；方向合并方式用 --guide-pool 调整。

输出（results/gabor_defense/）：
    session2_<时间>_results.csv   一行一个「攻击运行 × 模型 × 方法」
    session2_<时间>_table.csv     按攻击运行汇总的宽表，模型各占一列
    session2_<时间>_run_info.json 本次参数与运行信息

Top-1 ACC 的分母是全部对抗样本（与 outputs/adv 的 adv_top1_pct 口径一致），
同时给出 Top-5 和同一手掌 10 张图平均概率的融合识别率。每个模型使用它
自己生成的对抗样本（outputs/adv/<攻击>/<模型>/），不是跨模型迁移结果。
--include-clean 会把同样的变换作用在干净样本上，用来确认变换是否破坏了
身份信息——如果干净识别率本身大幅下降，对抗识别率的比较需要按干净上限
来解读。
"""

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from data.dataset import (  # noqa: E402
    IMAGE_SIZE, IMAGES_PER_ID, IMAGENET_MEAN, IMAGENET_STD, PalmprintDataset,
    make_session_dataset,
)
from defense.gabor import make_gabor_bank  # noqa: E402
from defense.guided import (  # noqa: E402
    POOL_MODES, box_mean, gabor_views, guided_filter,
)
from defense.lowpass import filter_spectrum, inverse_spectrum  # noqa: E402
from evaluations.metrics import summarize  # noqa: E402
from models.manager import (  # noqa: E402
    DEFAULT_CONFIG, load_config, load_pretrained, resolve_path, select_device,
)

DEFAULT_ATTACKS = ('pgd', 'bim', 'cw', 'apgd')
PIXEL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),          # [3, H, W]，取值 [0, 1]
])

# 表格中引导滤波的尺度组合：单尺度、两尺度、三尺度。
GUIDED_SETS = (
    ('guided-16', 'λ=16 引导滤波', (16,)),
    ('guided-24', 'λ=24 引导滤波', (24,)),
    ('guided-16-24', 'λ={16,24} 引导滤波', (16, 24)),
    ('guided-12-16-24', 'λ={12,16,24} 引导滤波', (12, 16, 24)),
)
METHOD_ORDER = (('none', '无防御'), ('gaussian', '高斯滤波'),
                ('lowpass', '普通低通滤波')) + tuple(
    (key, label) for key, label, _ in GUIDED_SETS)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', action='append',
                        help='模型名称，可重复；默认评估配置中的全部模型')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='模型登记与数据集配置文件')
    parser.add_argument('--session', type=int, help='同济采集批次，1 或 2')
    parser.add_argument('--data-root', type=Path, help='包含 Tongji/ROI 的数据根目录')
    parser.add_argument('--adv-root', type=Path,
                        help='对抗样本根目录，默认读取 attacks.output_dir')
    parser.add_argument('--attack', action='append', choices=DEFAULT_ATTACKS,
                        help='要评估的攻击，可重复；默认全部')
    parser.add_argument('--epsilon', type=float,
                        help='只保留某个 epsN 预算，单位 1/255；默认评估全部预算')
    parser.add_argument('--limit', type=int, help='对抗与干净样本都只取 N 张，便于快速自检')
    parser.add_argument('--balance-classes', action='store_true',
                        help='配合 --limit 按类别均匀抽样，覆盖全部 600 类')

    parser.add_argument('--gabor-orientations', type=int, default=6,
                        help='Gabor 方向数，默认 6')
    parser.add_argument('--gabor-sigma-ratio', type=float, default=0.56,
                        help='Gabor 包络标准差 / λ，默认 0.56')
    parser.add_argument('--gabor-gamma', type=float, default=0.5,
                        help='Gabor 包络长宽比，默认 0.5')
    parser.add_argument('--gabor-pad-ratio', type=float, default=3.0,
                        help='Gabor 反射填充宽度 = pad_ratio × 最大包络标准差，默认 3')
    parser.add_argument('--filter-chunk', type=int, default=4,
                        help='一次逆变换的 Gabor 滤波器数量，仅影响显存占用，默认 4')
    parser.add_argument('--guide-pool', default='energy', choices=POOL_MODES,
                        help='同一尺度内各方向的合并方式，默认能量 energy')
    parser.add_argument('--guide-eps', type=float, default=1e-5,
                        help='引导滤波正则项，默认 1e-5（掌纹 ROI 对比度低）')
    parser.add_argument('--guide-radius', type=int, default=1,
                        help='引导滤波方窗半径，默认 1（3×3，结构保持）；强攻击可增大')

    parser.add_argument('--ordinary-mode', default='box',
                        choices=('box', 'ideal', 'butterworth'),
                        help='普通低通滤波的类型：box 方窗均值（默认）、频域理想或巴特沃斯')
    parser.add_argument('--butterworth-order', type=int, default=2,
                        help='巴特沃斯阶数，仅 --ordinary-mode butterworth 时生效')
    parser.add_argument('--lpf-radius', type=float,
                        help='高斯/频域低通的半径（频点）；默认按方窗空间标准差匹配')
    parser.add_argument('--lpf-wavelength', type=float,
                        help='按截止波长（像素）指定低通半径，优先级低于 --lpf-radius')

    parser.add_argument('--device', default='auto', help='auto、cpu 或 cuda[:编号]')
    parser.add_argument('--batch-size', type=int, default=32, help='推理批量，默认 32')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader 工作进程数')
    parser.add_argument('--include-clean', action='store_true',
                        help='额外评估变换作用在干净样本上的识别率，检查结构保持性')
    parser.add_argument('--output', type=Path, help='结果输出目录')
    parser.add_argument('--no-save', action='store_true', help='只打印结果，不写文件')
    return parser.parse_args()


def balanced_subset(samples, limit):
    """从完整清单中均匀抽取 limit 张，保证每个类别都有样本。"""
    by_class = {}
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)
    classes = sorted(by_class)
    base, extra = divmod(limit, len(classes))
    if base < 1:
        raise ValueError(f'limit={limit} 小于类别数 {len(classes)}，无法覆盖全部类别')

    selected = []
    for index, label in enumerate(classes):
        count = min(base + (1 if index < extra else 0), len(by_class[label]))
        selected.extend(by_class[label][:count])
    return selected


def make_pixel_dataset(session=2, root=None, limit=None, balance_classes=False):
    """读取与评估一致的样本清单，输出 [3, H, W]、取值 [0, 1] 的灰度图。"""
    dataset = make_session_dataset(session, root)
    samples = dataset.samples
    if limit is not None:
        if balance_classes:
            samples = balanced_subset(samples, limit)
        else:
            samples = samples[:limit]
    return PalmprintDataset(samples, PIXEL_TRANSFORM)


def make_adv_dataset(clean_dataset, session_dir):
    """按干净样本的文件名，从对抗样本目录读取同编号的 PNG。"""
    session_dir = Path(session_dir)
    samples = []
    for path, label in clean_dataset.samples:
        adv_path = session_dir / f'{path.stem}.png'
        if not adv_path.is_file():
            raise FileNotFoundError(f'{session_dir} 缺少 {adv_path.name}')
        samples.append((adv_path, label))
    return PalmprintDataset(samples, PIXEL_TRANSFORM)


def epsilon_of(name):
    """从 eps1 / eps4 这样的目录名解析 epsilon，其他名称返回 None。"""
    match = re.fullmatch(r'eps(\d+(?:\.\d+)?)', name)
    return float(match.group(1)) if match else None


def find_attack_runs(adv_root, model_name, attack, session, epsilon=None):
    """定位一次攻击的全部运行目录，返回 [(运行目录, session 子目录), ...]。

    同时保留 epsN 预算和非 epsilon 运行（例如 cw 目录里的 c1_kappa0，
    实际是 CW-L2），与 Gabor 稳定性分析的选取口径一致。
    """
    attack_dir = Path(adv_root) / attack / model_name
    if not attack_dir.is_dir():
        return []
    runs = sorted(directory for directory in attack_dir.iterdir()
                  if directory.is_dir() and (directory / f'session{session}').is_dir())
    if not runs:
        return []

    eps_runs = [directory for directory in runs if epsilon_of(directory.name) is not None]
    other_runs = [directory for directory in runs if epsilon_of(directory.name) is None]
    if epsilon is not None:
        eps_runs = [directory for directory in eps_runs
                    if epsilon_of(directory.name) == float(epsilon)]
        selected = sorted(eps_runs, key=lambda directory: epsilon_of(directory.name))
        return [(run, run / f'session{session}') for run in selected]

    if len(other_runs) > 1:
        names = '、'.join(directory.name for directory in other_runs)
        raise ValueError(f'{attack_dir} 有多个非 epsilon 运行（{names}），请手动清理')
    selected = sorted(eps_runs, key=lambda directory: epsilon_of(directory.name))
    selected.extend(other_runs)
    return [(run, run / f'session{session}') for run in selected]


def run_info_of(session_dir):
    """读取一次运行的 run_info.json，失败时返回空字典。"""
    try:
        with (Path(session_dir) / 'run_info.json').open(encoding='utf-8') as file:
            return json.load(file)
    except (OSError, ValueError):
        return {}


def run_label(attack, run_dir, session_dir):
    """表格标题：L∞ 攻击标注 epsilon，CW-L2 标注攻击名。"""
    eps = epsilon_of(run_dir.name)
    if eps is not None:
        return f'{attack.upper()} ε={eps:g}/255'
    info = run_info_of(session_dir)
    params = info.get('params', {})
    if info.get('attack') == 'cw-l2' or (
            'c' in params and 'epsilon' not in params):
        return 'CW-L2'
    return attack.upper()


def build_methods(bank, scale_wavelengths, args, lpf_radius):
    """构造表格中每一行的变换函数与记录用的参数。"""
    scale_index = {int(round(value)): index
                   for index, value in enumerate(scale_wavelengths)}
    methods = [{
        'key': 'none', 'label': '无防御', 'filter_type': None,
        'baseline_radius': None, 'guided_wavelengths': None,
        'guide_radius': None, 'guide_eps': None,
        'apply': lambda images, spectrum, views: images,
    }, {
        'key': 'gaussian', 'label': '高斯滤波', 'filter_type': 'gaussian',
        'baseline_radius': lpf_radius, 'guided_wavelengths': None,
        'guide_radius': None, 'guide_eps': None,
        'apply': lambda images, spectrum, views: inverse_spectrum(
            filter_spectrum(spectrum, lpf_radius, 'gaussian')),
    }]

    if args.ordinary_mode == 'box':
        methods.append({
            'key': 'lowpass', 'label': '普通低通滤波', 'filter_type': 'box',
            'baseline_radius': args.guide_radius, 'guided_wavelengths': None,
            'guide_radius': None, 'guide_eps': None,
            'apply': lambda images, spectrum, views: box_mean(
                images, args.guide_radius),
        })
    else:
        methods.append({
            'key': 'lowpass', 'label': '普通低通滤波',
            'filter_type': args.ordinary_mode, 'baseline_radius': lpf_radius,
            'guided_wavelengths': None, 'guide_radius': None, 'guide_eps': None,
            'apply': lambda images, spectrum, views: inverse_spectrum(
                filter_spectrum(spectrum, lpf_radius, args.ordinary_mode,
                                args.butterworth_order)),
        })

    for key, label, wavelengths in GUIDED_SETS:
        missing = [value for value in wavelengths if value not in scale_index]
        if missing:
            raise ValueError(f'滤波器组缺少 λ={missing}，请检查 GUIDED_SETS')
        indices = [scale_index[value] for value in wavelengths]

        def apply(images, spectrum, views, indices=indices):
            outputs = [guided_filter(views[:, index:index + 1], images,
                                     args.guide_radius, eps=args.guide_eps)
                       for index in indices]
            return torch.stack(outputs).mean(dim=0) if len(outputs) > 1 else outputs[0]

        methods.append({
            'key': key, 'label': label, 'filter_type': None,
            'baseline_radius': None,
            'guided_wavelengths': ','.join(f'{value:g}' for value in wavelengths),
            'guide_radius': args.guide_radius, 'guide_eps': args.guide_eps,
            'apply': apply,
        })
    return methods


@torch.no_grad()
def evaluate_methods(model, dataset, methods, bank, pool, device, batch_size,
                     num_workers, filter_chunk, desc='评估'):
    """对同一批图像逐方法变换并分类，返回 {方法 key: summarize 结果}。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    logits = {method['key']: [] for method in methods}
    labels = []
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    for images, targets in tqdm(loader, desc=desc, leave=False):
        images = images.to(device)
        # 频谱与 Gabor 视图每批只算一次，供所有变换共用。
        spectrum = torch.fft.fftshift(torch.fft.fft2(images), dim=(-2, -1))
        views = gabor_views(images, bank, pool, filter_chunk=filter_chunk)
        for method in methods:
            output = method['apply'](images, spectrum, views).clamp(0.0, 1.0)
            logits[method['key']].append(
                model((output - mean) / std).float().cpu())
        labels.append(targets)

    labels = torch.cat(labels)
    return {method['key']: summarize(torch.cat(logits[method['key']]), labels,
                                     images_per_id=IMAGES_PER_ID)
            for method in methods}


def result_rows(model_name, attack, run, label, session, source, methods,
                stats, images):
    """把一个攻击运行、一个模型的全部方法结果摊平成 DataFrame 行。"""
    rows = []
    for method in methods:
        result = stats[method['key']]
        rows.append({
            'model': model_name,
            'attack': attack,
            'run': run,
            'run_label': label,
            'session': session,
            'source': source,
            'method': method['key'],
            'label': method['label'],
            'images': images,
            'correct': result['correct'],
            'top1_pct': result['top1_pct'],
            'top5_pct': result[f"top{result['top_k']}_pct"],
            'group_top1_pct': result.get('group_top1_pct', np.nan),
            'filter_type': method['filter_type'],
            'baseline_radius': method['baseline_radius'],
            'guided_wavelengths': method['guided_wavelengths'],
            'guide_radius': method['guide_radius'],
            'guide_eps': method['guide_eps'],
        })
    return rows


def print_run_table(frame, models):
    """按表格顺序打印每个攻击运行、每个模型的 Top-1 ACC。"""
    for (attack, run), group in frame.groupby(['attack', 'run'], sort=False):
        label = group['run_label'].iloc[0]
        images = int(group['images'].iloc[0])
        print(f'\n[{label}] 变换后 Top-1 ACC（%，样本 {images}）')
        header = f"{'方法':<24}" + ''.join(f'{name:>12}' for name in models)
        print(header)
        print('-' * len(header))
        for key, method_label in METHOD_ORDER:
            line = f'{method_label:<24}'
            for name in models:
                matched = group[(group['model'] == name)
                                & (group['method'] == key)]
                line += (f"{matched['top1_pct'].iloc[0]:>12.2f}"
                         if len(matched) else f"{'-':>12}")
            print(line)


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit('--batch-size 必须为正整数')
    if args.filter_chunk < 1:
        raise SystemExit('--filter-chunk 必须为正整数')
    if args.guide_eps <= 0:
        raise SystemExit('--guide-eps 必须为正数')
    if args.guide_radius < 1:
        raise SystemExit('--guide-radius 必须为正整数')
    if args.butterworth_order <= 0:
        raise SystemExit('--butterworth-order 必须为正整数')
    if args.lpf_radius is not None and args.lpf_radius <= 0:
        raise SystemExit('--lpf-radius 必须为正数')
    if args.lpf_wavelength is not None and args.lpf_wavelength <= 0:
        raise SystemExit('--lpf-wavelength 必须为正数')
    if 2 * args.guide_radius + 1 > IMAGE_SIZE:
        raise SystemExit(f'--guide-radius {args.guide_radius} 超出图像尺寸')

    config = load_config(args.config)
    settings = config['evaluation']
    attack_settings = config.get('attacks', {})

    session = args.session if args.session is not None else settings.get('session', 2)
    data_root = args.data_root or resolve_path(settings.get('data_root', 'data/resources'))
    adv_root = args.adv_root or resolve_path(attack_settings.get('output_dir', 'outputs/adv'))
    output_dir = args.output or resolve_path('results/gabor_defense')
    names = args.model or list(config['models'])
    attacks = args.attack or list(DEFAULT_ATTACKS)
    device = select_device(args.device)

    unknown = [name for name in names if name not in config['models']]
    if unknown:
        raise SystemExit(f'配置中没有模型 {", ".join(unknown)}；'
                         f'可选 {", ".join(config["models"])}')

    # 高斯低通的默认半径：与方窗的等效空间标准差匹配。
    if args.lpf_radius is not None:
        lpf_radius = args.lpf_radius
    elif args.lpf_wavelength is not None:
        lpf_radius = IMAGE_SIZE / args.lpf_wavelength
    else:
        box_sigma = math.sqrt(args.guide_radius * (args.guide_radius + 1) / 3.0)
        lpf_radius = IMAGE_SIZE / (2.0 * math.pi * box_sigma)
    if lpf_radius <= 0:
        raise SystemExit('低通半径必须为正数')

    # 所有引导尺度共用一个滤波器组，FFT 只算一次。
    wavelengths = sorted({value for _, _, values in GUIDED_SETS for value in values})
    bank = make_gabor_bank(
        IMAGE_SIZE, IMAGE_SIZE, wavelengths=wavelengths,
        orientations=args.gabor_orientations, sigma_ratio=args.gabor_sigma_ratio,
        gamma=args.gabor_gamma, pad_ratio=args.gabor_pad_ratio, device=device)
    scale_wavelengths = [float(value) for value in bank.wavelengths.reshape(
        bank.num_scales, bank.num_orientations)[:, 0]]
    methods = build_methods(bank, scale_wavelengths, args, lpf_radius)

    print(f'设备：{device}，数据：{data_root}（session{session}）')
    print(f'Gabor 视图：λ={", ".join(f"{value:g}" for value in scale_wavelengths)}，'
          f'{bank.num_orientations} 方向，合并方式 {args.guide_pool}')
    print(f'引导滤波：半径 {args.guide_radius}（{2 * args.guide_radius + 1}×'
          f'{2 * args.guide_radius + 1}），eps={args.guide_eps:g}')
    if args.ordinary_mode == 'box':
        print(f'普通低通：方窗均值，半径 {args.guide_radius}（与引导滤波同窗口）')
    else:
        print(f'普通低通：{args.ordinary_mode}，半径 {lpf_radius:g} 频点')
    print(f'高斯低通：半径 {lpf_radius:g} 频点'
          f'（等效空间 σ≈{IMAGE_SIZE / (2 * math.pi * lpf_radius):.2f} 像素）')

    clean_dataset = make_pixel_dataset(
        session, data_root, limit=args.limit, balance_classes=args.balance_classes)
    covered = len({label for _, label in clean_dataset.samples})
    print(f'样本：{len(clean_dataset)} 张，覆盖 {covered} 类')

    # 先收集所有模型上的攻击运行，统一打印时两个模型并排。
    runs = {}
    order = []
    for name in names:
        for attack in attacks:
            found = find_attack_runs(adv_root, name, attack, session, args.epsilon)
            if not found:
                detail = f'eps{args.epsilon:g}' if args.epsilon is not None else '可用'
                print(f'  跳过 {name}/{attack}：没有 {detail} 的 session{session} 运行')
                continue
            for run_dir, session_dir in found:
                key = (attack, run_dir.name)
                if key not in runs:
                    runs[key] = {'label': run_label(attack, run_dir, session_dir),
                                 'session_dirs': {}}
                    order.append(key)
                runs[key]['session_dirs'][name] = session_dir

    if not runs:
        raise SystemExit('没有找到任何可评估的对抗样本运行')

    models = {name: load_pretrained(name, device=device)[0] for name in names}
    rows = []
    for key in order:
        attack, run = key
        entry = runs[key]
        print(f"\n[{entry['label']}]")
        for name in names:
            session_dir = entry['session_dirs'].get(name)
            if session_dir is None:
                print(f'  跳过 {name}：该运行缺少 {name} 的对抗样本')
                continue
            dataset = make_adv_dataset(clean_dataset, session_dir)
            stats = evaluate_methods(
                models[name], dataset, methods, bank, args.guide_pool, device,
                args.batch_size, args.num_workers, args.filter_chunk,
                desc=f'{name}-{attack}-{run}')
            rows.extend(result_rows(
                name, attack, run, entry['label'], session, 'adversarial',
                methods, stats, len(dataset)))
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    if args.include_clean:
        print('\n[干净样本] 检查变换是否保留原图识别率')
        for name in names:
            stats = evaluate_methods(
                models[name], clean_dataset, methods, bank, args.guide_pool, device,
                args.batch_size, args.num_workers, args.filter_chunk,
                desc=f'{name}-clean')
            rows.extend(result_rows(
                name, 'clean', 'clean', '干净样本', session, 'clean',
                methods, stats, len(clean_dataset)))
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    adversarial = frame[frame['source'] == 'adversarial']
    print_run_table(adversarial, names)
    if args.include_clean:
        print_run_table(frame[frame['source'] == 'clean'], names)

    if args.no_save:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    prefix = output_dir / f'session{session}_{stamp}'

    columns = ['model', 'attack', 'run', 'run_label', 'session', 'source',
               'method', 'label', 'images', 'correct', 'top1_pct', 'top5_pct',
               'group_top1_pct', 'filter_type', 'baseline_radius',
               'guided_wavelengths', 'guide_radius', 'guide_eps']
    result_path = prefix.with_name(prefix.name + '_results.csv')
    frame[columns].to_csv(result_path, index=False, encoding='utf-8-sig')

    # 宽表：一行一个「运行 × 方法」，每个模型一列 Top-1 ACC。
    wide_rows = []
    for (attack, run), group in frame.groupby(['attack', 'run'], sort=False):
        for key, label in METHOD_ORDER:
            row = {
                'attack': attack,
                'run': run,
                'run_label': group['run_label'].iloc[0],
                'source': group['source'].iloc[0],
                'method': key,
                'label': label,
                'images': int(group['images'].iloc[0]),
            }
            for name in names:
                matched = group[(group['model'] == name)
                                & (group['method'] == key)]
                row[f'{name}_top1_pct'] = (matched['top1_pct'].iloc[0]
                                           if len(matched) else np.nan)
            wide_rows.append(row)
    table_path = prefix.with_name(prefix.name + '_table.csv')
    pd.DataFrame(wide_rows).to_csv(table_path, index=False, encoding='utf-8-sig')

    run_info = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'session': session,
        'images': len(clean_dataset),
        'limit': args.limit,
        'balance_classes': args.balance_classes,
        'models': names,
        'attacks': attacks,
        'epsilon': args.epsilon,
        'device': str(device),
        'gabor': {
            'wavelengths': scale_wavelengths,
            'orientations': args.gabor_orientations,
            'sigma_ratio': args.gabor_sigma_ratio,
            'gamma': args.gabor_gamma,
            'pad_ratio': args.gabor_pad_ratio,
            'pool': args.guide_pool,
        },
        'guided_filter': {
            'eps': args.guide_eps,
            'radius': args.guide_radius,
            'sets': [
                {'key': key, 'label': label, 'wavelengths': list(values)}
                for key, label, values in GUIDED_SETS
            ],
        },
        'lowpass': {
            'ordinary_mode': args.ordinary_mode,
            'ordinary_radius': (args.guide_radius
                                if args.ordinary_mode == 'box' else lpf_radius),
            'gaussian_radius': lpf_radius,
            'butterworth_order': args.butterworth_order,
        },
    }
    info_path = prefix.with_name(prefix.name + '_run_info.json')
    with info_path.open('w', encoding='utf-8') as file:
        json.dump(run_info, file, ensure_ascii=False, indent=2)

    print('\n汇总文件：')
    for path in (result_path, table_path, info_path):
        print(f'  {path}')


if __name__ == '__main__':
    main()
