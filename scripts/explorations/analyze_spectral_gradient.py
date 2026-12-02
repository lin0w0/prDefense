"""频谱梯度图（SGM）分析：损失对傅里叶幅度谱的敏感度。

在项目根目录运行：
    python scripts/explorations/analyze_spectral_gradient.py
    python scripts/explorations/analyze_spectral_gradient.py --limit 1200 --balance-classes
    python scripts/explorations/analyze_spectral_gradient.py --model resnet18 --epsilon 4
    python scripts/explorations/analyze_spectral_gradient.py --attack pgd --attack cw
    python scripts/explorations/analyze_spectral_gradient.py --correct-only
    python scripts/explorations/analyze_spectral_gradient.py --include-dc --band-edges 0.25 0.5
    python scripts/explorations/analyze_spectral_gradient.py --no-attacks --no-save

定义（借鉴 CSR 的 SGM）：

    S(u, v) = E_{(x, y)} |dL(f(x), y) / d|F(x)_{u,v}||,

其中 f 为 ResNet-18 或 VGG-16，y 为掌纹身份标签，L 为交叉熵，F 为二维
傅里叶变换。``defense/spectral.py`` 用输入梯度 g = dL/dx 的链式法则计算
这个幅度偏导：固定相位 E = F(x)/|F(x)|，则
dL/d|F_k| = Re(conj(DFT(g)_k) · E_k)。这与直接对幅度做 autograd 等价。

流程：
    1. 在 [0, 1] 像素空间读取干净样本与 outputs/adv 下各攻击、各预算的
       对抗样本（与其它分析脚本使用同一套文件编号和标签）；
    2. 每个条件逐批前向、计算交叉熵，对输入求梯度，再转成 SGM；
    3. 汇总每个条件的平均 SGM 热图、按到直流分量的半径划分的低/中/高频
       能量与质量占比，以及径向曲线；
    4. 对比干净样本、不同攻击、不同预算，输出 CSV、热图、径向曲线和
       频带占比柱状图。

频带口径：
    * 半径为 fftshift 后到直流分量的距离，按 min(H, W) / 2 归一化；默认
      低频 <1/3、中频 1/3~2/3、高频 >2/3，可用 --band-edges 修改；
    * 默认排除直流频点，避免单个频点主导频带统计；热图和径向曲线仍显示；
    * energy_share = 频带 ΣS^2 / 全部频点 ΣS^2，逐图计算后对样本平均；
      mass_share = 频带 ΣS / 全部频点 ΣS；两个口径都会输出。

输出（results/spectral_gradient/）：
    session<批次>_<时间>_bands.csv     一行一个「模型 × 条件 × 频带」
    session<批次>_<时间>_runs.csv      一行一个「模型 × 条件」的汇总指标
    session<批次>_<时间>_radial.csv    一行一个「模型 × 条件 × 半径分箱」
    session<批次>_<时间>_run_info.json 本次参数与条件清单
    <模型>_sgm_heatmaps.png/.pdf             平均 SGM 热图（共享对数色标）
    <模型>_sgm_heatmaps_normalized.png/.pdf  逐条件归一化后的 SGM 模式
    <模型>_radial_profiles.png/.pdf          绝对径向曲线与归一化形状
    <模型>_band_shares.png/.pdf              低/中/高频能量与质量占比
    maps/<时间>_session<批次>_<模型>/<条件>.npz  每条件的平均 SGM 与平均能量谱

注意：
    * SGM 描述损失对频率幅度的敏感度，不是扰动本身的能量谱，也不等同于
      低通嵌入相似度，不能单独证明某种检测方法的有效性；
    * 对抗样本与干净样本的损失量级不同，跨条件比较分布形状（占比、径向
      曲线）比比较绝对幅度更可靠；不同模型的绝对 SGM 也不宜直接比较；
    * 默认对全部样本求期望；--correct-only 只保留干净预测正确的样本，
      使各条件在相同的可比较样本上统计。
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import Normalize
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from attacks.base import NormalizedModel  # noqa: E402
from data.dataset import (  # noqa: E402
    IMAGE_SIZE, PalmprintDataset, make_session_dataset,
)
from defense.spectral import (  # noqa: E402
    BAND_LABELS, DEFAULT_BAND_EDGES, band_energy_stats, frequency_radius,
    radial_profile, sgm_from_model,
)
from models.manager import (  # noqa: E402
    DEFAULT_CONFIG, load_config, load_pretrained, resolve_path, select_device,
)

# Windows 自带的微软雅黑/黑体可以正常显示中文坐标轴。
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DEFAULT_ATTACKS = ('pgd', 'bim', 'cw', 'apgd')
CLEAN_COLOR = '#333333'
ATTACK_COLORS = {
    'pgd': '#D55E00',
    'bim': '#0072B2',
    'cw': '#009E73',
    'apgd': '#CC79A7',
}
ATTACK_MARKERS = {'pgd': 'o', 'bim': 's', 'cw': '^', 'apgd': 'D'}
BAND_COLORS = {'low': '#0072B2', 'mid': '#E69F00', 'high': '#D55E00'}
# 灰度原始图保持单通道，NormalizedModel 内部再复制成三通道。
PIXEL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),          # 灰度图 -> [1, H, W]，取值 [0, 1]
])


@dataclass
class Condition:
    """一个待统计的样本条件（干净或某次攻击运行）。"""

    key: str
    short: str
    label: str
    dataset: PalmprintDataset
    run: str
    attack: str | None
    color: str
    marker: str
    style: str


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
    parser.add_argument('--device', default='auto', help='auto、cpu 或 cuda[:编号]')
    parser.add_argument('--batch-size', type=int, default=64, help='前向/反传批量')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader 工作进程数')
    parser.add_argument('--limit', type=int, help='干净与对抗样本都只取 N 张')
    parser.add_argument('--balance-classes', action='store_true',
                        help='配合 --limit 按类别均匀抽样，覆盖全部 600 类')
    parser.add_argument('--attack', action='append', choices=DEFAULT_ATTACKS,
                        help='要分析的攻击，可重复；默认 pgd/bim/cw/apgd')
    parser.add_argument('--epsilon', type=float,
                        help='只保留某个 epsN 预算，单位 1/255；默认全部预算')
    parser.add_argument('--no-attacks', action='store_true', help='只分析干净样本')
    parser.add_argument('--correct-only', action='store_true',
                        help='只保留干净预测正确的样本，各条件使用相同的样本集')
    parser.add_argument('--band-edges', type=float, nargs=2,
                        default=list(DEFAULT_BAND_EDGES),
                        help='低频/中频、中频/高频的归一化半径分界，默认 1/3 2/3')
    parser.add_argument('--include-dc', action='store_true',
                        help='频带统计包含直流频点（默认排除）')
    parser.add_argument('--radial-bins', type=int, default=64,
                        help='径向曲线的分箱数，默认 64')
    parser.add_argument('--output', type=Path, help='结果输出目录')
    parser.add_argument('--no-maps', action='store_true',
                        help='不保存逐条件的平均 SGM npz')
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
    """读取与评估一致的样本清单，输出 [1, H, W]、取值 [0, 1] 的灰度图。"""
    dataset = make_session_dataset(session, root)
    samples = dataset.samples
    if limit is not None:
        if balance_classes:
            samples = balanced_subset(samples, limit)
        else:
            samples = samples[:limit]
    return PalmprintDataset(samples, PIXEL_TRANSFORM)


def subset_dataset(dataset, indices):
    """按索引抽取数据集子集，保持样本顺序。"""
    return PalmprintDataset([dataset.samples[index] for index in indices],
                            dataset.transform)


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
    实际是 CW-L2），因此一次 CW 会分析 ε=1、ε=4 和 L2 三个条件。
    指定 --epsilon 时只保留对应的 epsN。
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


def is_cw_l2(session_dir):
    """判断一次运行是否是 CW 的 L2 版本。"""
    info = run_info_of(session_dir)
    params = info.get('params', {})
    return info.get('attack') == 'cw-l2' or (
        'c' in params and 'epsilon' not in params)


def attack_label(attack, run_dir, session_dir):
    """图例名称：L∞ 攻击标注 epsilon，CW-L2 标注 c。"""
    eps = epsilon_of(run_dir.name)
    if eps is not None:
        return f'{attack.upper()}（ε={eps:g}/255）'
    if is_cw_l2(session_dir):
        c = run_info_of(session_dir).get('params', {}).get('c', 1.0)
        return f'CW-L2（c={c:g}）'
    return attack.upper()


def run_short_name(attack, run_dir, session_dir):
    """表格和热图标题里使用的短名称。"""
    eps = epsilon_of(run_dir.name)
    if eps is not None:
        return f'{attack.upper()} ε{eps:g}'
    if is_cw_l2(session_dir):
        return 'CW-L2'
    return attack.upper()


def build_conditions(clean_dataset, adv_root, model_name, session, attacks,
                     epsilon=None):
    """构造干净 + 各攻击各预算的条件列表。"""
    conditions = [Condition(
        key='clean', short='干净', label='干净样本', dataset=clean_dataset,
        run='clean', attack=None, color=CLEAN_COLOR, marker='s', style='-')]

    for attack in attacks:
        found = find_attack_runs(adv_root, model_name, attack, session, epsilon)
        if not found:
            detail = f'eps{epsilon:g}' if epsilon is not None else '可用'
            print(f'  跳过 {attack}：{adv_root / attack / model_name} 没有 {detail} 的 '
                  f'session{session} 运行')
            continue

        eps_values = sorted(epsilon_of(run.name) for run, _ in found
                            if epsilon_of(run.name) is not None)
        budget_styles = ['--', '-'] if len(eps_values) <= 2 else ['--', '-.', '-']
        for run_dir, session_dir in found:
            eps = epsilon_of(run_dir.name)
            if eps is None:
                style = ':'
            else:
                rank = eps_values.index(eps)
                style = budget_styles[min(rank, len(budget_styles) - 1)]
            conditions.append(Condition(
                key=f'{attack}-{run_dir.name}',
                short=run_short_name(attack, run_dir, session_dir),
                label=attack_label(attack, run_dir, session_dir),
                dataset=make_adv_dataset(clean_dataset, session_dir),
                run=str(run_dir),
                attack=attack,
                color=ATTACK_COLORS.get(attack, '#777777'),
                marker=ATTACK_MARKERS.get(attack, 'o'),
                style=style))
    return conditions


@torch.no_grad()
def clean_correctness(model, dataset, device, batch_size, num_workers):
    """用干净样本前向一次，返回逐图预测是否正确。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    correct = []
    for images, labels in tqdm(loader, desc='干净预测', leave=False):
        logits = model(images.to(device))
        correct.append((logits.argmax(dim=1).cpu() == labels))
    return torch.cat(correct)


@torch.enable_grad()
def compute_condition(model, dataset, device, edges, exclude_dc, radial_bins,
                      batch_size=64, num_workers=0, desc='SGM'):
    """统计一个条件：平均 SGM、平均能量谱、逐图频带占比与径向曲线。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers)
    sum_sgm = sum_energy = radius = centres = None
    band_parts = {key: [] for key in
                  ('energy_share', 'mass_share', 'mean_s', 'rms_s',
                   'total_mass', 'total_energy')}
    valid_energy_parts, valid_mass_parts = [], []
    radial_parts, loss_parts, correct_parts = [], [], []

    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device)
        sgm, logits, _ = sgm_from_model(model, images, labels)

        if sum_sgm is None:
            height, width = sgm.shape[-2:]
            sum_sgm = torch.zeros(1, height, width, dtype=torch.float64,
                                  device=device)
            sum_energy = torch.zeros_like(sum_sgm)
            radius = frequency_radius(height, width, device=device)

        sum_sgm += sgm.sum(dim=0).double()
        sum_energy += sgm.double().square().sum(dim=0)

        stats = band_energy_stats(sgm, edges, exclude_dc=exclude_dc)
        for key in band_parts:
            band_parts[key].append(stats[key].double().cpu())
        valid_energy_parts.append(stats['valid_energy'].cpu())
        valid_mass_parts.append(stats['valid_mass'].cpu())

        profile, centres = radial_profile(sgm, radius, bins=radial_bins)
        radial_parts.append(profile.double().cpu())
        loss_parts.append(F.cross_entropy(
            logits, labels, reduction='none').double().cpu())
        correct_parts.append((logits.argmax(dim=1) == labels).cpu())

    samples = len(dataset)
    if samples == 0:
        raise ValueError('条件为空，无法统计 SGM')
    radial_values = torch.cat(radial_parts)
    bands = {key: torch.cat(value) for key, value in band_parts.items()}
    bands['valid_energy'] = torch.cat(valid_energy_parts)
    bands['valid_mass'] = torch.cat(valid_mass_parts)

    # 全零梯度的样本（softmax 饱和）没有可定义的径向形状，不参与形状平均。
    radial_total = radial_values.sum(dim=1, keepdim=True)
    valid_radial = radial_total.squeeze(1) > 0
    radial_denom = torch.where(radial_total > 0, radial_total,
                               torch.ones_like(radial_total))
    shares = radial_values / radial_denom
    radial_share = (shares[valid_radial].mean(dim=0) if valid_radial.any()
                    else torch.zeros(radial_values.shape[1]))

    return {
        'samples': samples,
        'mean_sgm': (sum_sgm / samples).squeeze(0).float().cpu().numpy(),
        'mean_energy': (sum_energy / samples).squeeze(0).float().cpu().numpy(),
        'radius': radius.cpu().numpy(),
        'bands': bands,
        'radial_mean': radial_values.mean(dim=0).numpy(),
        'radial_share': radial_share.numpy(),
        'radial_centres': centres.cpu().numpy(),
        'radial_samples': int(valid_radial.sum().item()),
        'losses': torch.cat(loss_parts).numpy(),
        'correct': torch.cat(correct_parts).numpy(),
        'area_fraction': stats['area_fraction'].double().cpu().numpy(),
        'analysed_bins': int(stats['analysed_bins']),
    }


def print_summary(model_name, conditions, results):
    """打印每个条件的样本数、损失、Top-1 和频带能量占比。"""
    print(f'\n[{model_name}] SGM 汇总（频带能量占比，按有效能量样本统计）')
    header = (f"{'条件':<12}{'样本':>7}{'损失':>10}{'Top1%':>8}"
              f"{'低频':>9}{'中频':>9}{'高频':>9}{'平均|S|':>12}")
    print(header)
    print('-' * len(header))
    for condition in conditions:
        result = results[condition.key]
        energy = result['bands']['energy_share'][
            result['bands']['valid_energy']].mean(dim=0).numpy()
        top1 = result['correct'].mean() * 100
        mean_s = result['bands']['total_mass'].mean().item() / result['analysed_bins']
        print(f'{condition.short:<12}{result["samples"]:>7d}'
              f'{result["losses"].mean():>10.4f}{top1:>8.2f}'
              f'{energy[0] * 100:>8.2f}%{energy[1] * 100:>8.2f}%'
              f'{energy[2] * 100:>8.2f}%{mean_s:>12.4f}')


def describe_condition(condition, result):
    """把条件信息整理成 JSON 友好的字典。"""
    return {
        'key': condition.key,
        'short': condition.short,
        'label': condition.label,
        'run': condition.run,
        'attack': condition.attack,
        'samples': result['samples'],
        'energy_samples': int(result['bands']['valid_energy'].sum()),
        'mass_samples': int(result['bands']['valid_mass'].sum()),
        'radial_samples': result['radial_samples'],
        'analysed_bins': result['analysed_bins'],
        'mean_loss': float(result['losses'].mean()),
        'top1_pct': float(result['correct'].mean() * 100),
    }


def band_frame(model_name, architecture, condition, result, band_names,
               edges):
    """把逐图频带统计汇总成一行一个频带的表。"""
    valid_energy = result['bands']['valid_energy']
    valid_mass = result['bands']['valid_mass']
    energy = result['bands']['energy_share'][valid_energy]
    mass = result['bands']['mass_share'][valid_mass]
    mean_s = result['bands']['mean_s']
    rms_s = result['bands']['rms_s']
    rows = []
    bounds = (0.0,) + tuple(edges) + (float('inf'),)
    for index, band in enumerate(band_names):
        area = float(result['area_fraction'][index])
        mass_share = float(mass[:, index].mean())
        energy_share = float(energy[:, index].mean())
        rows.append({
            'model': model_name,
            'architecture': architecture,
            'condition': condition.key,
            'run': condition.run,
            'band': band,
            'edge_low': bounds[index],
            'edge_high': bounds[index + 1],
            'area_fraction': area,
            'samples': result['samples'],
            'energy_samples': int(valid_energy.sum()),
            'mass_samples': int(valid_mass.sum()),
            'mean_s': float(mean_s[:, index].mean()),
            'mean_s_std': float(mean_s[:, index].std(unbiased=False)),
            'rms_s': float(rms_s[:, index].mean()),
            'rms_s_std': float(rms_s[:, index].std(unbiased=False)),
            'mass_share': mass_share,
            'mass_share_std': float(mass[:, index].std(unbiased=False)),
            'energy_share': energy_share,
            'energy_share_std': float(energy[:, index].std(unbiased=False)),
            'mass_enrichment': mass_share / area if area > 0 else float('inf'),
            'energy_enrichment': energy_share / area if area > 0 else float('inf'),
            'mean_loss': float(result['losses'].mean()),
            'top1_pct': float(result['correct'].mean() * 100),
        })
    return rows


def runs_frame(model_name, architecture, condition, result):
    """一行一个条件的全局汇总。"""
    return {
        'model': model_name,
        'architecture': architecture,
        'condition': condition.key,
        'run': condition.run,
        'samples': result['samples'],
        'energy_samples': int(result['bands']['valid_energy'].sum()),
        'mass_samples': int(result['bands']['valid_mass'].sum()),
        'radial_samples': result['radial_samples'],
        'mean_loss': float(result['losses'].mean()),
        'top1_pct': float(result['correct'].mean() * 100),
        'mean_abs_s': float(
            result['bands']['total_mass'].mean() / result['analysed_bins']),
        'mean_total_energy': float(result['bands']['total_energy'].mean()),
        'analysed_bins': result['analysed_bins'],
    }


def radial_frame(model_name, architecture, condition, result):
    """一行一个条件 × 半径分箱。"""
    return pd.DataFrame({
        'model': model_name,
        'architecture': architecture,
        'condition': condition.key,
        'run': condition.run,
        'radius': result['radial_centres'],
        'mean_s': result['radial_mean'],
        'normalized_share': result['radial_share'],
        'samples': result['samples'],
        'radial_samples': result['radial_samples'],
    })


def plot_heatmaps(model_name, conditions, results, output_prefix, normalized):
    """每个条件一个面板，显示平均 SGM 热图（log 色标）。"""
    columns = min(4, len(conditions))
    rows = int(np.ceil(len(conditions) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.3 * columns, 3.1 * rows),
                                squeeze=False)

    maps = []
    for condition in conditions:
        value = results[condition.key]['mean_sgm'].astype(np.float64)
        if normalized:
            scale = value.mean()
            value = value / (scale if scale > 0 else 1.0)
        maps.append(np.log1p(value))
    stacked = np.concatenate([value.reshape(-1) for value in maps])
    vmax = float(np.percentile(stacked, 99.5))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(stacked.max()) or 1.0
    norm = Normalize(vmin=0.0, vmax=vmax)

    image = None
    for axis, condition, values in zip(axes.ravel(), conditions, maps):
        image = axis.imshow(values, cmap='inferno', norm=norm,
                            interpolation='nearest')
        axis.set_title(condition.short, fontsize=9.5)
        axis.set_xticks([])
        axis.set_yticks([])
        if not normalized:
            result = results[condition.key]
            mean_abs = result['bands']['total_mass'].mean().item() / max(
                result['analysed_bins'], 1)
            axis.text(0.03, 0.03, f'平均|S|={mean_abs:.3g}',
                      transform=axis.transAxes, color='white', fontsize=7.5,
                      va='bottom')
    for axis in axes.ravel()[len(conditions):]:
        axis.axis('off')

    active = [axis for axis in axes.ravel()[:len(conditions)]]
    colourbar = figure.colorbar(image, ax=active, fraction=0.025, pad=0.015)
    colourbar.set_label('log(1 + 平均 |dL/d|F||)' if not normalized
                        else 'log(1 + 归一化 SGM)')
    title = f'{model_name}：平均频谱梯度图 SGM'
    if normalized:
        title += '（逐条件归一化，均值=1；比较频率分布形状）'
    figure.suptitle(title)
    figure.savefig(output_prefix.with_suffix('.png'), dpi=220,
                   bbox_inches='tight')
    figure.savefig(output_prefix.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(figure)


def condition_style(condition):
    """热图之外的曲线统一用：干净加粗，攻击按颜色/标记/预算线型。"""
    width = 2.8 if condition.attack is None else 2.0
    return {
        'color': condition.color,
        'marker': condition.marker,
        'linestyle': condition.style,
        'linewidth': width,
        'markersize': 3.6,
        'markevery': 6,
    }


def plot_radial(model_name, conditions, results, output_prefix):
    """左：绝对 SGM 径向曲线；右：逐图归一化后的频率形状。"""
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))
    handles, labels = [], []

    for condition in conditions:
        result = results[condition.key]
        style = condition_style(condition)
        line, = axes[0].semilogy(result['radial_centres'],
                                 np.maximum(result['radial_mean'], 1e-12),
                                 label=condition.label, **style)
        axes[1].plot(result['radial_centres'], result['radial_share'],
                     label=condition.label, **style)
        handles.append(line)
        labels.append(condition.label)

    axes[0].set_xlabel('归一化半径 r / (min(H,W)/2)')
    axes[0].set_ylabel('平均 |dL/d|F||（对数）')
    axes[0].set_title('绝对 SGM 径向分布')
    axes[0].grid(alpha=0.3, which='both')

    axes[1].set_xlabel('归一化半径 r / (min(H,W)/2)')
    axes[1].set_ylabel('每个半径分箱的归一化质量占比')
    axes[1].set_title('逐图归一化后的频率形状')
    axes[1].grid(alpha=0.3)

    for axis in axes:
        axis.axvline(DEFAULT_BAND_EDGES[0], color='#999999', linestyle=':',
                     linewidth=1.0)
        axis.axvline(DEFAULT_BAND_EDGES[1], color='#999999', linestyle=':',
                     linewidth=1.0)

    figure.legend(handles, labels, loc='center left', bbox_to_anchor=(1.01, 0.5),
                  fontsize=8.5, title='样本条件')
    figure.suptitle(f'{model_name}：SGM 的径向分布')
    figure.tight_layout()
    figure.savefig(output_prefix.with_suffix('.png'), dpi=220,
                   bbox_inches='tight')
    figure.savefig(output_prefix.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(figure)


def plot_band_shares(model_name, conditions, results, band_names,
                     output_prefix):
    """低/中/高频能量占比与质量占比的分组柱状图。"""
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), sharey=True)
    positions = np.arange(len(conditions))
    width = 0.26

    for axis, metric, valid_key, title, ylabel in (
            (axes[0], 'energy_share', 'valid_energy', '能量占比 ΣS^2',
             '频带能量占比'),
            (axes[1], 'mass_share', 'valid_mass', '质量占比 ΣS',
             '频带质量占比')):
        for index, band in enumerate(band_names):
            means, errors = [], []
            for condition in conditions:
                bands = results[condition.key]['bands']
                column = bands[metric][bands[valid_key]][:, index]
                means.append(float(column.mean()))
                errors.append(float(column.std(unbiased=False)))
            axis.bar(positions + (index - 1) * width, means, width,
                     yerr=errors, capsize=2, label=BAND_LABELS[band],
                     color=BAND_COLORS[band], edgecolor='white', linewidth=0.4)
        axis.set_xticks(positions)
        axis.set_xticklabels([condition.short for condition in conditions],
                             rotation=35, ha='right', fontsize=8.5)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis='y', alpha=0.3)
        axis.set_axisbelow(True)

    axes[0].legend(title='频带', fontsize=9)
    figure.suptitle(f'{model_name}：低/中/高频 SGM 占比（误差棒为逐图标准差）')
    figure.tight_layout()
    figure.savefig(output_prefix.with_suffix('.png'), dpi=220,
                   bbox_inches='tight')
    figure.savefig(output_prefix.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(figure)


def save_maps(directory, condition, result):
    """保存一个条件的平均 SGM、平均能量谱和半径网格。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / f'{condition.key}.npz',
        mean_sgm=result['mean_sgm'].astype(np.float32),
        mean_energy=result['mean_energy'].astype(np.float32),
        radius=result['radius'].astype(np.float32),
        samples=np.int64(result['samples']),
    )


def main():
    args = parse_args()
    config = load_config(args.config)
    settings = config['evaluation']
    attack_settings = config.get('attacks', {})

    session = args.session if args.session is not None else settings.get('session', 2)
    data_root = args.data_root or resolve_path(settings.get('data_root', 'data/resources'))
    adv_root = args.adv_root or resolve_path(attack_settings.get('output_dir', 'outputs/adv'))
    output_dir = args.output or resolve_path('results/spectral_gradient')
    names = args.model or list(config['models'])
    attacks = [] if args.no_attacks else (args.attack or list(DEFAULT_ATTACKS))
    device = select_device(args.device)
    edges = tuple(float(edge) for edge in args.band_edges)
    if not 0 < edges[0] < edges[1]:
        raise SystemExit('--band-edges 必须严格递增且为正')
    if args.radial_bins <= 0:
        raise SystemExit('--radial-bins 必须为正整数')

    unknown = [name for name in names if name not in config['models']]
    if unknown:
        raise SystemExit(f'配置中没有模型 {", ".join(unknown)}；'
                         f'可选 {", ".join(config["models"])}')

    print(f'设备：{device}，数据：{data_root}（session{session}）')
    print(f'频带分界：{edges[0]:g} / {edges[1]:g}（归一化半径），'
          f'直流：{"包含" if args.include_dc else "排除"}')
    clean_dataset = make_pixel_dataset(session, data_root, limit=args.limit,
                                       balance_classes=args.balance_classes)
    covered = len({label for _, label in clean_dataset.samples})
    print(f'干净样本：{len(clean_dataset)} 张，覆盖 {covered} 类')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if not args.no_save:
        output_dir.mkdir(parents=True, exist_ok=True)

    band_rows, run_rows, radial_rows = [], [], []
    run_info = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'session': session,
        'data_root': str(data_root),
        'adv_root': str(adv_root),
        'device': str(device),
        'band_edges': list(edges),
        'exclude_dc': not args.include_dc,
        'radial_bins': args.radial_bins,
        'correct_only': args.correct_only,
        'limit': args.limit,
        'balance_classes': args.balance_classes,
        'sgm_definition': 'S(u,v)=|dL(f(x),y)/d|F(x)_{u,v}||, expectation over x',
        'phase_handling': 'phase fixed at angle(FFT(x)); radial derivative via FFT(input grad)',
        'loss': 'cross entropy, true identity label',
        'models': {},
    }

    for name in names:
        model, info = load_pretrained(name, device=device, config=config)
        wrapped = NormalizedModel(model).to(device)
        print(f"\n[{name}] {info['architecture']}")
        print(f"  权重 {info['weights']}")

        model_dataset = clean_dataset
        if args.correct_only:
            correct = clean_correctness(
                wrapped, clean_dataset, device, args.batch_size, args.num_workers)
            keep = correct.nonzero().flatten().tolist()
            if not keep:
                raise SystemExit(f'{name} 在给定样本上没有干净预测正确的图片')
            model_dataset = subset_dataset(clean_dataset, keep)
            print(f'  只保留干净预测正确的样本：{len(keep)} / {len(clean_dataset)}')

        conditions = build_conditions(
            model_dataset, adv_root, name, session, attacks, args.epsilon)
        print(f'  条件数：{len(conditions)}（干净 + 攻击各预算）')

        results = {}
        for condition in conditions:
            results[condition.key] = compute_condition(
                wrapped, condition.dataset, device, edges,
                exclude_dc=not args.include_dc, radial_bins=args.radial_bins,
                batch_size=args.batch_size, num_workers=args.num_workers,
                desc=f'{name}-{condition.short}')

        printed_names = ['low', 'mid', 'high']
        print_summary(name, conditions, results)
        skipped = [(condition.short, result['samples'] - int(
            result['bands']['valid_energy'].sum()))
            for condition in conditions
            for result in (results[condition.key],)
            if int(result['bands']['valid_energy'].sum()) < result['samples']]
        if skipped:
            detail = '、'.join(f'{short} {count} 张' for short, count in skipped)
            print(f'  没有有效能量（梯度精确为 0）而未计入能量占比的样本：{detail}')
        area = results[conditions[0].key]['area_fraction']
        print('  频带面积占比：'
              + ' / '.join(f'{BAND_LABELS[band]} {area[index] * 100:.2f}%'
                           for index, band in enumerate(printed_names))
              + '；能量富集度 = 能量占比 / 面积占比，见 CSV')

        if args.no_save:
            continue

        for condition in conditions:
            band_rows.extend(band_frame(
                name, info['architecture'], condition, results[condition.key],
                printed_names, edges))
            run_rows.append(runs_frame(
                name, info['architecture'], condition, results[condition.key]))
            radial_rows.append(radial_frame(
                name, info['architecture'], condition, results[condition.key]))

        prefix = output_dir / f'session{session}_{stamp}_{name}'
        plot_heatmaps(name, conditions, results,
                      prefix.with_name(prefix.name + '_sgm_heatmaps'),
                      normalized=False)
        plot_heatmaps(name, conditions, results,
                      prefix.with_name(prefix.name + '_sgm_heatmaps_normalized'),
                      normalized=True)
        plot_radial(name, conditions, results,
                    prefix.with_name(prefix.name + '_radial_profiles'))
        plot_band_shares(name, conditions, results, printed_names,
                         prefix.with_name(prefix.name + '_band_shares'))
        print(f'  已保存：{prefix.name}_*.png/.pdf')

        if not args.no_maps:
            maps_dir = output_dir / 'maps' / f'{stamp}_session{session}_{name}'
            for condition in conditions:
                save_maps(maps_dir, condition, results[condition.key])
            print(f'  平均 SGM：{maps_dir}')

        run_info['models'][name] = {
            'architecture': info['architecture'],
            'weights': info['weights'],
            'conditions': [describe_condition(condition, results[condition.key])
                           for condition in conditions],
        }

        del model, wrapped
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if args.no_save:
        return

    bands_frame = pd.DataFrame(band_rows)
    runs_table = pd.DataFrame(run_rows)
    radial_table = pd.concat(radial_rows, ignore_index=True)
    # utf-8-sig 便于 Excel 直接打开中文和 Windows 路径。
    bands_path = output_dir / f'session{session}_{stamp}_bands.csv'
    runs_path = output_dir / f'session{session}_{stamp}_runs.csv'
    radial_path = output_dir / f'session{session}_{stamp}_radial.csv'
    info_path = output_dir / f'session{session}_{stamp}_run_info.json'
    bands_frame.to_csv(bands_path, index=False, encoding='utf-8-sig')
    runs_table.to_csv(runs_path, index=False, encoding='utf-8-sig')
    radial_table.to_csv(radial_path, index=False, encoding='utf-8-sig')
    with info_path.open('w', encoding='utf-8') as file:
        json.dump(run_info, file, ensure_ascii=False, indent=2)
    print(f'\n汇总 CSV：{bands_path}')
    print(f'          {runs_path}')
    print(f'          {radial_path}')
    print(f'运行信息：{info_path}')


if __name__ == '__main__':
    main()
