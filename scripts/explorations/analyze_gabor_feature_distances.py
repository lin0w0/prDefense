"""干净 / 对抗 / Gabor 处理两组样本的深度特征与五组距离。

在项目根目录运行：
    python scripts/explorations/analyze_gabor_feature_distances.py
    python scripts/explorations/analyze_gabor_feature_distances.py --attack cw --epsilon 4
    python scripts/explorations/analyze_gabor_feature_distances.py --limit 600 --balance-classes
    python scripts/explorations/analyze_gabor_feature_distances.py --gabor-method guided-16-24
    python scripts/explorations/analyze_gabor_feature_distances.py --guide-radius 3
    python scripts/explorations/analyze_gabor_feature_distances.py --save-features

四个分支（每个模型分别计算）：

    分支  输入                    深度特征   Top-1 ACC
    A     干净样本                z_c        ACC_c
    B     对抗样本                z_a        ACC_a
    C     Gabor 处理后的干净样本    z_gc       ACC_gc
    D     Gabor 处理后的对抗样本    z_ga       ACC_ga

Gabor 处理默认复用上一前置实验的结构保持变换：以输入自身的 Gabor 视图
（默认 λ=16，能量方向合并）作引导图做一次引导滤波，窗口 r=1、eps=1e-5。
可用 --gabor-method 换成 λ=24、λ={16,24}、λ={12,16,24}，用 --guide-radius
调节平滑强度。Gabor 变换对干净样本和对抗样本分别施加，不做任何迭代优化。

五组逐图配对的深度特征距离（同一文件编号的两条特征）：

    D1  d(z_c,  z_a)   对抗攻击造成的深度特征偏移
    D2  d(z_c,  z_gc)  Gabor 对干净身份特征的影响
    D3  d(z_a,  z_ga)  Gabor 对对抗特征的影响
    D4  d(z_c,  z_ga)  稳定深度锚点与真实干净特征的距离
    D5  d(z_gc, z_ga)  Gabor 深度锚点的对抗稳定性

距离同时给出余弦距离（1 - 余弦相似度）和欧氏距离，逐图算完再对图像取
均值、标准差、中位数与 5%/95% 分位。终端表格打印余弦距离，CSV 两种都存。

输出（results/gabor_features/）：
    session2_<时间>_branches.csv       一行一个「攻击运行 × 模型 × 分支」
    session2_<时间>_distances.csv      一行一个「攻击运行 × 模型 × 距离」
    session2_<时间>_branch_table.csv   分支 × 模型的 Top-1 宽表
    session2_<时间>_distance_table.csv 距离 × 模型的余弦均值宽表
    session2_<时间>_run_info.json      参数与运行信息
    features/...                       可选，--save-features 时保存四个分支的嵌入
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from data.dataset import (  # noqa: E402
    IMAGE_SIZE, IMAGES_PER_ID, PalmprintDataset, make_session_dataset,
)
from defense.features import EmbeddingExtractor  # noqa: E402
from defense.gabor import make_gabor_bank  # noqa: E402
from defense.guided import (  # noqa: E402
    POOL_MODES, gabor_guided_transform,
)
from evaluations.metrics import summarize  # noqa: E402
from models.manager import (  # noqa: E402
    DEFAULT_CONFIG, load_config, load_pretrained, resolve_path, select_device,
)
from utils.features import FEATURE_DTYPES, normalize_images, save_embeddings  # noqa: E402

DEFAULT_ATTACKS = ('pgd', 'bim', 'cw', 'apgd')
PIXEL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),          # [3, H, W]，取值 [0, 1]
])

GABOR_METHODS = {
    'guided-16': ('λ=16 引导滤波', (16,)),
    'guided-24': ('λ=24 引导滤波', (24,)),
    'guided-16-24': ('λ={16,24} 引导滤波', (16, 24)),
    'guided-12-16-24': ('λ={12,16,24} 引导滤波', (12, 16, 24)),
}
BRANCHES = (
    ('A', '干净样本', 'z_c'),
    ('B', '对抗样本', 'z_a'),
    ('C', 'Gabor 处理后的干净样本', 'z_gc'),
    ('D', 'Gabor 处理后的对抗样本', 'z_ga'),
)
PAIRS = (
    ('D1', 'd(z_c, z_a)', 'z_c', 'z_a', '对抗攻击造成的深度特征偏移'),
    ('D2', 'd(z_c, z_gc)', 'z_c', 'z_gc', 'Gabor 对干净身份特征的影响'),
    ('D3', 'd(z_a, z_ga)', 'z_a', 'z_ga', 'Gabor 对对抗特征的影响'),
    ('D4', 'd(z_c, z_ga)', 'z_c', 'z_ga', '稳定深度锚点与真实干净特征的距离'),
    ('D5', 'd(z_gc, z_ga)', 'z_gc', 'z_ga', 'Gabor 深度锚点的对抗稳定性'),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', action='append',
                        help='模型名称，可重复；默认分析配置中的全部模型')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='模型登记与数据集配置文件')
    parser.add_argument('--session', type=int, help='同济采集批次，1 或 2')
    parser.add_argument('--data-root', type=Path, help='包含 Tongji/ROI 的数据根目录')
    parser.add_argument('--adv-root', type=Path,
                        help='对抗样本根目录，默认读取 attacks.output_dir')
    parser.add_argument('--attack', action='append', choices=DEFAULT_ATTACKS,
                        help='要分析的攻击，可重复；默认全部')
    parser.add_argument('--epsilon', type=float,
                        help='只保留某个 epsN 预算，单位 1/255；默认分析全部预算')
    parser.add_argument('--limit', type=int, help='干净与对抗样本都只取 N 张，便于快速自检')
    parser.add_argument('--balance-classes', action='store_true',
                        help='配合 --limit 按类别均匀抽样，覆盖全部 600 类')

    parser.add_argument('--gabor-method', default='guided-16',
                        choices=tuple(GABOR_METHODS),
                        help='Gabor 处理使用的尺度组合，默认 λ=16')
    parser.add_argument('--guide-radius', type=int, default=1,
                        help='引导滤波方窗半径，默认 1（3×3，结构保持）；强处理可增大')
    parser.add_argument('--guide-eps', type=float, default=1e-5,
                        help='引导滤波正则项，默认 1e-5（掌纹 ROI 对比度低）')
    parser.add_argument('--guide-pool', default='energy', choices=POOL_MODES,
                        help='同一尺度内各方向的合并方式，默认能量 energy')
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

    parser.add_argument('--device', default='auto', help='auto、cpu 或 cuda[:编号]')
    parser.add_argument('--batch-size', type=int, default=32, help='推理批量，默认 32')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader 工作进程数')
    parser.add_argument('--save-features', action='store_true',
                        help='把四个分支的嵌入保存为 npz，便于后续复用')
    parser.add_argument('--feature-dtype', default='float32', choices=FEATURE_DTYPES,
                        help='--save-features 时的存储精度，默认 float32')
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
    实际是 CW-L2），与其它分析脚本口径一致。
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


@torch.no_grad()
def collect_branches(model, dataset, device, batch_size, num_workers, bank,
                     wavelengths, radius, eps, pool, filter_chunk, desc=''):
    """一次读取同时提取原始与 Gabor 处理后的 logits/嵌入。

    返回 dict：
        raw   : {'logits': [N, C], 'features': [N, D]}   原始图像
        gabor : {'logits': [N, C], 'features': [N, D]}   Gabor 处理后图像
        labels: [N]
    干净数据集对应分支 A/C，对抗数据集对应 B/D。
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    raw_logits, raw_features = [], []
    gabor_logits, gabor_features = [], []
    labels = []
    with EmbeddingExtractor(model) as extractor:
        for images, targets in tqdm(loader, desc=desc, leave=False):
            pixels = images.to(device)
            logits, features = extractor.logits_and_embeddings(
                normalize_images(pixels))
            raw_logits.append(logits.float().cpu())
            raw_features.append(features.float().cpu())

            processed = gabor_guided_transform(
                pixels, bank, wavelengths, radius=radius, eps=eps, pool=pool,
                filter_chunk=filter_chunk)
            logits_g, features_g = extractor.logits_and_embeddings(
                normalize_images(processed))
            gabor_logits.append(logits_g.float().cpu())
            gabor_features.append(features_g.float().cpu())
            labels.append(targets)

    return {
        'raw': {'logits': torch.cat(raw_logits),
                'features': torch.cat(raw_features)},
        'gabor': {'logits': torch.cat(gabor_logits),
                  'features': torch.cat(gabor_features)},
        'labels': torch.cat(labels),
    }


def paired_distance_stats(first, second):
    """逐图计算两组特征的余弦距离与欧氏距离，返回汇总统计。"""
    if first.shape != second.shape:
        raise ValueError(f'特征形状不一致：{tuple(first.shape)} vs {tuple(second.shape)}')
    first = first.float()
    second = second.float()
    cosine_distance = 1.0 - (F.normalize(first, dim=1)
                             * F.normalize(second, dim=1)).sum(dim=1)
    euclidean_distance = (first - second).norm(dim=1)

    stats = {}
    for name, values in (('cosine', cosine_distance),
                         ('euclidean', euclidean_distance)):
        stats[f'{name}_mean'] = values.mean().item()
        stats[f'{name}_std'] = values.std(unbiased=False).item()
        stats[f'{name}_median'] = values.median().item()
        stats[f'{name}_p05'] = torch.quantile(values, 0.05).item()
        stats[f'{name}_p95'] = torch.quantile(values, 0.95).item()
    return stats


def branch_rows(model_name, attack, run, label, session, summaries):
    """把四个分支的识别率摊平成输出行。"""
    rows = []
    for branch, name, feature in BRANCHES:
        result = summaries[branch]
        rows.append({
            'model': model_name,
            'attack': attack,
            'run': run,
            'run_label': label,
            'session': session,
            'branch': branch,
            'input': name,
            'feature': feature,
            'images': result['total'],
            'correct': result['correct'],
            'top1_pct': result['top1_pct'],
            'top5_pct': result[f"top{result['top_k']}_pct"],
            'group_top1_pct': result.get('group_top1_pct', np.nan),
        })
    return rows


def distance_rows(model_name, attack, run, label, session, feature_sets,
                  clean_stats):
    """计算 D1–D5 并摊平成输出行；D2 与攻击运行无关，复用 clean_stats。"""
    rows = []
    stats_by_pair = {
        'D1': paired_distance_stats(feature_sets['z_c'], feature_sets['z_a']),
        'D2': clean_stats,
        'D3': paired_distance_stats(feature_sets['z_a'], feature_sets['z_ga']),
        'D4': paired_distance_stats(feature_sets['z_c'], feature_sets['z_ga']),
        'D5': paired_distance_stats(feature_sets['z_gc'], feature_sets['z_ga']),
    }
    for key, expression, first, second, description in PAIRS:
        stats = stats_by_pair[key]
        rows.append({
            'model': model_name,
            'attack': attack,
            'run': run,
            'run_label': label,
            'session': session,
            'pair': key,
            'pair_label': expression,
            'first_feature': first,
            'second_feature': second,
            'description': description,
            'images': int(feature_sets[first].shape[0]),
            **stats,
        })
    return rows


def print_branch_table(frame, models):
    """打印每个攻击运行的 A–D 分支 Top-1 ACC。"""
    for (attack, run), group in frame.groupby(['attack', 'run'], sort=False):
        label = group['run_label'].iloc[0]
        images = int(group['images'].iloc[0])
        print(f'\n[{label}] 分支 Top-1 ACC（%，样本 {images}）')
        header = (f"{'分支':<6}{'输入':<28}{'特征':<8}"
                  + ''.join(f'{name:>12}' for name in models))
        print(header)
        print('-' * len(header))
        for branch, name, feature in BRANCHES:
            line = f'{branch:<6}{name:<28}{feature:<8}'
            for model_name in models:
                matched = group[(group['model'] == model_name)
                                & (group['branch'] == branch)]
                line += (f"{matched['top1_pct'].iloc[0]:>12.2f}"
                         if len(matched) else f"{'-':>12}")
            print(line)


def print_distance_table(frame, models):
    """打印每个攻击运行的 D1–D5 余弦距离均值 ± 标准差。"""
    for (attack, run), group in frame.groupby(['attack', 'run'], sort=False):
        label = group['run_label'].iloc[0]
        print(f'\n[{label}] 深度特征距离（cosine = 1 - 余弦相似度，越小越接近）')
        header = (f"{'指标':<6}{'特征对':<16}"
                  + ''.join(f'{name:>20}' for name in models))
        print(header)
        print('-' * len(header))
        for key, expression, _, _, _ in PAIRS:
            line = f'{key:<6}{expression:<16}'
            for model_name in models:
                matched = group[(group['model'] == model_name)
                                & (group['pair'] == key)]
                if len(matched):
                    mean = matched['cosine_mean'].iloc[0]
                    std = matched['cosine_std'].iloc[0]
                    line += f'{mean:>13.4f}±{std:.4f}'
                else:
                    line += f"{'-':>20}"
            print(line)
        print('  （欧氏距离与分位数见 distances.csv）')


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit('--batch-size 必须为正整数')
    if args.filter_chunk < 1:
        raise SystemExit('--filter-chunk 必须为正整数')
    if args.guide_radius < 1:
        raise SystemExit('--guide-radius 必须为正整数')
    if args.guide_eps <= 0:
        raise SystemExit('--guide-eps 必须为正数')
    if 2 * args.guide_radius + 1 > IMAGE_SIZE:
        raise SystemExit(f'--guide-radius {args.guide_radius} 超出图像尺寸')

    config = load_config(args.config)
    settings = config['evaluation']
    attack_settings = config.get('attacks', {})

    session = args.session if args.session is not None else settings.get('session', 2)
    data_root = args.data_root or resolve_path(settings.get('data_root', 'data/resources'))
    adv_root = args.adv_root or resolve_path(attack_settings.get('output_dir', 'outputs/adv'))
    output_dir = args.output or resolve_path('results/gabor_features')
    names = args.model or list(config['models'])
    attacks = args.attack or list(DEFAULT_ATTACKS)
    device = select_device(args.device)

    unknown = [name for name in names if name not in config['models']]
    if unknown:
        raise SystemExit(f'配置中没有模型 {", ".join(unknown)}；'
                         f'可选 {", ".join(config["models"])}')

    method_label, wavelengths = GABOR_METHODS[args.gabor_method]
    # 滤波器组固定包含全部候选尺度：反射填充宽度由组内最大 λ 决定，若只建
    # 当前尺度的 bank，边界响应会与上一识别率实验（统一建 [12,16,24]）不一致。
    bank_wavelengths = sorted({value for _, values in GABOR_METHODS.values()
                               for value in values})
    bank = make_gabor_bank(
        IMAGE_SIZE, IMAGE_SIZE, wavelengths=bank_wavelengths,
        orientations=args.gabor_orientations, sigma_ratio=args.gabor_sigma_ratio,
        gamma=args.gabor_gamma, pad_ratio=args.gabor_pad_ratio, device=device)

    print(f'设备：{device}，数据：{data_root}（session{session}）')
    print(f'Gabor 处理：{method_label}，λ={", ".join(str(value) for value in wavelengths)}，'
          f'{args.gabor_orientations} 方向，合并方式 {args.guide_pool}')
    print(f'引导滤波：半径 {args.guide_radius}（{2 * args.guide_radius + 1}×'
          f'{2 * args.guide_radius + 1}），eps={args.guide_eps:g}')

    clean_dataset = make_pixel_dataset(
        session, data_root, limit=args.limit, balance_classes=args.balance_classes)
    covered = len({label for _, label in clean_dataset.samples})
    print(f'样本：{len(clean_dataset)} 张，覆盖 {covered} 类')

    # 收集所有模型上可用的攻击运行，便于两个模型并排打印。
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

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S') if not args.no_save else None
    feature_dir = None
    if args.save_features and not args.no_save:
        feature_dir = output_dir / 'features' / f'{stamp}_session{session}'
        feature_dir.mkdir(parents=True, exist_ok=True)

    branch_output, distance_output = [], []
    filenames = [Path(path).name for path, _ in clean_dataset.samples]

    for name in names:
        print(f'\n[{name}] 提取干净样本分支 A/C ...')
        model = load_pretrained(name, device=device)[0]
        clean = collect_branches(
            model, clean_dataset, device, args.batch_size, args.num_workers,
            bank, wavelengths, args.guide_radius, args.guide_eps,
            args.guide_pool, args.filter_chunk, desc=f'{name}-clean')
        clean_summaries = {
            'A': summarize(clean['raw']['logits'], clean['labels'],
                           images_per_id=IMAGES_PER_ID),
            'C': summarize(clean['gabor']['logits'], clean['labels'],
                           images_per_id=IMAGES_PER_ID),
        }
        clean_features = {
            'z_c': clean['raw']['features'],
            'z_gc': clean['gabor']['features'],
        }
        clean_distance = paired_distance_stats(clean_features['z_c'],
                                               clean_features['z_gc'])
        if feature_dir is not None:
            model_dir = feature_dir / name
            save_embeddings(model_dir / 'clean-z_c.npz',
                            clean_features['z_c'], clean['labels'], filenames,
                            dtype=args.feature_dtype)
            save_embeddings(model_dir / 'gabor-clean-z_gc.npz',
                            clean_features['z_gc'], clean['labels'], filenames,
                            dtype=args.feature_dtype)

        for key in order:
            attack, run = key
            entry = runs[key]
            session_dir = entry['session_dirs'].get(name)
            if session_dir is None:
                print(f'  跳过 {name}/{attack}/{run}：该运行缺少 {name} 的对抗样本')
                continue
            print(f'  提取 {name}/{attack}/{run} 的对抗分支 B/D ...')
            dataset = make_adv_dataset(clean_dataset, session_dir)
            adv = collect_branches(
                model, dataset, device, args.batch_size, args.num_workers,
                bank, wavelengths, args.guide_radius, args.guide_eps,
                args.guide_pool, args.filter_chunk,
                desc=f'{name}-{attack}-{run}')
            summaries = {
                'A': clean_summaries['A'],
                'B': summarize(adv['raw']['logits'], adv['labels'],
                               images_per_id=IMAGES_PER_ID),
                'C': clean_summaries['C'],
                'D': summarize(adv['gabor']['logits'], adv['labels'],
                               images_per_id=IMAGES_PER_ID),
            }
            branch_output.extend(branch_rows(
                name, attack, run, entry['label'], session, summaries))

            feature_sets = {
                'z_c': clean_features['z_c'],
                'z_gc': clean_features['z_gc'],
                'z_a': adv['raw']['features'],
                'z_ga': adv['gabor']['features'],
            }
            distance_output.extend(distance_rows(
                name, attack, run, entry['label'], session, feature_sets,
                clean_distance))

            if feature_dir is not None:
                model_dir = feature_dir / name
                file_stem = f'{attack}-{run}'
                save_embeddings(model_dir / f'adv-{file_stem}.npz',
                                feature_sets['z_a'], adv['labels'], filenames,
                                dtype=args.feature_dtype)
                save_embeddings(model_dir / f'gabor-adv-{file_stem}.npz',
                                feature_sets['z_ga'], adv['labels'], filenames,
                                dtype=args.feature_dtype)

            del adv, feature_sets
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        del model, clean, clean_features
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    branch_frame = pd.DataFrame(branch_output)
    distance_frame = pd.DataFrame(distance_output)
    print_branch_table(branch_frame, names)
    print_distance_table(distance_frame, names)

    if args.no_save:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / f'session{session}_{stamp}'

    branch_columns = ['model', 'attack', 'run', 'run_label', 'session',
                      'branch', 'input', 'feature', 'images', 'correct',
                      'top1_pct', 'top5_pct', 'group_top1_pct']
    branch_path = prefix.with_name(prefix.name + '_branches.csv')
    branch_frame[branch_columns].to_csv(
        branch_path, index=False, encoding='utf-8-sig')

    distance_columns = ['model', 'attack', 'run', 'run_label', 'session',
                        'pair', 'pair_label', 'first_feature', 'second_feature',
                        'description', 'images', 'cosine_mean', 'cosine_std',
                        'cosine_median', 'cosine_p05', 'cosine_p95',
                        'euclidean_mean', 'euclidean_std', 'euclidean_median',
                        'euclidean_p05', 'euclidean_p95']
    distance_path = prefix.with_name(prefix.name + '_distances.csv')
    distance_frame[distance_columns].to_csv(
        distance_path, index=False, encoding='utf-8-sig')

    # 宽表：分支 × 模型 Top-1；距离 × 模型余弦均值。
    branch_wide = []
    for (attack, run), group in branch_frame.groupby(['attack', 'run'], sort=False):
        for branch, label, feature in BRANCHES:
            row = {
                'attack': attack, 'run': run,
                'run_label': group['run_label'].iloc[0],
                'branch': branch, 'input': label, 'feature': feature,
                'images': int(group['images'].iloc[0]),
            }
            for model_name in names:
                matched = group[(group['model'] == model_name)
                                & (group['branch'] == branch)]
                row[f'{model_name}_top1_pct'] = (
                    matched['top1_pct'].iloc[0] if len(matched) else np.nan)
            branch_wide.append(row)
    branch_table_path = prefix.with_name(prefix.name + '_branch_table.csv')
    pd.DataFrame(branch_wide).to_csv(
        branch_table_path, index=False, encoding='utf-8-sig')

    distance_wide = []
    for (attack, run), group in distance_frame.groupby(['attack', 'run'], sort=False):
        for key, expression, first, second, description in PAIRS:
            row = {
                'attack': attack, 'run': run,
                'run_label': group['run_label'].iloc[0],
                'pair': key, 'pair_label': expression,
                'first_feature': first, 'second_feature': second,
                'description': description,
                'images': int(group['images'].iloc[0]),
            }
            for model_name in names:
                matched = group[(group['model'] == model_name)
                                & (group['pair'] == key)]
                row[f'{model_name}_cosine_mean'] = (
                    matched['cosine_mean'].iloc[0] if len(matched) else np.nan)
                row[f'{model_name}_cosine_std'] = (
                    matched['cosine_std'].iloc[0] if len(matched) else np.nan)
            distance_wide.append(row)
    distance_table_path = prefix.with_name(prefix.name + '_distance_table.csv')
    pd.DataFrame(distance_wide).to_csv(
        distance_table_path, index=False, encoding='utf-8-sig')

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
            'method': args.gabor_method,
            'method_label': method_label,
            'wavelengths': list(wavelengths),
            'orientations': args.gabor_orientations,
            'sigma_ratio': args.gabor_sigma_ratio,
            'gamma': args.gabor_gamma,
            'pad_ratio': args.gabor_pad_ratio,
            'pool': args.guide_pool,
        },
        'guided_filter': {
            'radius': args.guide_radius,
            'eps': args.guide_eps,
        },
        'branches': [{'branch': b, 'input': n, 'feature': f}
                     for b, n, f in BRANCHES],
        'pairs': [{'pair': key, 'distance': expression,
                   'first': first, 'second': second, 'description': desc}
                  for key, expression, first, second, desc in PAIRS],
        'feature_dtype': args.feature_dtype if args.save_features else None,
    }
    info_path = prefix.with_name(prefix.name + '_run_info.json')
    with info_path.open('w', encoding='utf-8') as file:
        json.dump(run_info, file, ensure_ascii=False, indent=2)

    print('\n汇总文件：')
    for path in (branch_path, distance_path, branch_table_path,
                 distance_table_path, info_path):
        print(f'  {path}')
    if feature_dir is not None:
        print(f'  特征目录：{feature_dir}')


if __name__ == '__main__':
    main()
