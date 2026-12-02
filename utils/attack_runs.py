"""读取已生成的对抗样本运行，并提供评估脚本共用的像素数据集工具。

``outputs/adv`` 的目录结构为::

    outputs/adv/<攻击>/<模型>/<运行>/session<批次>/
        <与原图同名的>.png
        metadata.csv / summary.csv / run_info.json

本模块把这些目录的发现逻辑（``find_attack_runs``）和像素空间数据集
（``make_pixel_dataset`` / ``make_adv_dataset``）集中起来，供最终方法
的评估脚本复用。历史探索脚本中保留了自己的副本，避免改动旧实验。
"""

import csv
import json
import re
from pathlib import Path

from torchvision import transforms

from data.dataset import IMAGE_SIZE, PalmprintDataset, make_session_dataset

PIXEL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),          # [3, H, W]，取值 [0, 1]
])


def balanced_subset(samples, limit):
    """从完整清单中均匀抽取 limit 张，尽量保证每个类别都有样本。"""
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
    manifest = session_dir / 'metadata.csv'
    recorded = None
    if manifest.is_file():
        with manifest.open(newline='', encoding='utf-8-sig') as file:
            recorded = {row['filename'] for row in csv.DictReader(file)}
    samples = []
    for path, label in clean_dataset.samples:
        adv_path = session_dir / f'{path.stem}.png'
        if recorded is not None and adv_path.name not in recorded:
            raise ValueError(f'{adv_path.name} 未列在 {manifest} 中，请核对本次运行的样本范围')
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
    实际是 CW-L2）。``epsilon`` 只过滤 epsN 预算。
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
