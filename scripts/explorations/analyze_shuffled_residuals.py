"""用同灰度内残差置换区分扰动幅度分布与空间排列的影响。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_features import compare_stages
from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from models.stage_adapter import StageAdapter
from scripts.explorations.compare_response_factors import read_json
from utils.paired_data import read_pixels
from utils.paired_results import save_info, save_table

SEED = 20261209
REPEATS = 3


def permute_residual(clean, adv, eps, seed):
    """在相同原始灰度内置换带符号整数残差，核对联合直方图并返回八位图和改动比例。"""
    x = clean.ravel().astype(np.int16)
    delta = adv.ravel().astype(np.int16) - x
    if np.abs(delta).max() > eps:
        raise ValueError('原图与条件图超过像素预算')
    rng = np.random.default_rng(seed)
    random_order = rng.permutation(x.size)
    source = random_order[np.argsort(x[random_order], kind='stable')]
    result = np.empty_like(delta)
    result[np.argsort(x, kind='stable')] = delta[source]
    # 逐图核对每个（干净灰度，带符号残差）的计数。
    offset = x.astype(np.int32) * (2 * eps + 1) + eps
    np.testing.assert_array_equal(
        np.bincount(offset + delta), np.bincount(offset + result)
    )
    y = x + result
    if y.min() < 0 or y.max() > 255:
        raise ValueError('置换图像越界')
    return y.reshape(clean.shape).astype(np.uint8), np.mean(result != delta)


def analyze(original, control, stages):
    """先按图平均三次对照，再以身份为单位计算配对效应及校正区间。"""
    key = ['attack', 'eps', 'label', 'sample_id']
    metrics = [f'f_{stage}_rel_l2' for stage in stages] + ['margin_drop']
    if (
        control.duplicated(key + ['repeat']).any()
        or not control.groupby(key).size().eq(REPEATS).all()
    ):
        raise ValueError('置换重复不完整')
    baseline = control.groupby(key)[metrics].mean()
    ref = original.set_index(key)[metrics].sort_index()
    if not ref.index.equals(baseline.index):
        raise ValueError('无法按编号配对')
    rows = []
    rng = np.random.default_rng(SEED + 1)
    n = ref.index.get_level_values('label').nunique()
    weights = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
    groups = list(ref.groupby(level=['attack', 'eps']))
    alpha = 0.05 / (len(groups) * len(metrics))
    for (attack, eps), g in groups:
        b = baseline.loc[g.index]
        delta = g - b
        draws = weights @ delta.groupby(level='label').mean().to_numpy()
        for j, m in enumerate(metrics):
            lo, hi = np.quantile(draws[:, j], [alpha / 2, 1 - alpha / 2])
            rows.append(
                dict(
                    attack=attack,
                    eps=eps,
                    metric=m,
                    n=len(g),
                    original=g[m].mean(),
                    shuffled=b[m].mean(),
                    diff=delta[m].mean(),
                    low=lo,
                    high=hi,
                    fraction=(delta[m] > 0).mean(),
                )
            )
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    """抽取固定编号，对八个旧攻击条件推理并生成报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--exclude-run', type=Path, help='排除指定置换实验的全部身份')
    parser.add_argument('--sample-seed', type=int, default=SEED)
    args = parser.parse_args()
    source = args.source.resolve()
    info = read_json(source / 'run_info.json')
    stages = list(info['stages'])
    embedding = next(s for s, v in info['stages'].items() if v['kind'] == 'embedding')
    features = [f'f_{s}_rel_l2' for s in stages]
    raw = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=['label', 'sample_id', 'attack', 'eps', 'margin_delta', *features],
    )
    rng = np.random.default_rng(args.sample_seed)
    sample = raw[['label', 'sample_id']].drop_duplicates()
    if args.exclude_run:
        excluded = read_json(args.exclude_run / 'plan.json')['ids']
        excluded_labels = sample.loc[sample.sample_id.isin(excluded), 'label'].unique()
        sample = sample[~sample.label.isin(excluded_labels)]
    chosen = rng.choice(sorted(sample.label.unique()), 80, replace=False)
    sample = (
        sample[sample.label.isin(chosen)]
        .groupby('label')
        .sample(n=3, random_state=args.sample_seed)
        .sort_values('sample_id')
    )
    original = raw[raw.sample_id.isin(sample.sample_id) & raw.attack.ne('noise')].copy()
    original['margin_drop'] = -original.margin_delta
    cfg = info['config']
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, meta = load_pretrained(info['model']['weights'], device)
    adapter = StageAdapter(model, meta['architecture'])
    clean_dir = Path(info['clean_dir'])
    out = (
        PROJECT
        / 'results'
        / 'shuffled_residuals'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            source=source,
            device=str(device),
            ids=sample.sample_id.tolist(),
            seed=SEED,
            sample_seed=args.sample_seed,
            exclude_run=str(args.exclude_run.resolve()) if args.exclude_run else None,
            repeats=REPEATS,
            model=info['model']['weights'],
            stages=stages,
            bootstrap=20000,
            primary='原始与同灰度内置换残差各自相对干净图的偏移差；七层及分类间隔共64个同时比较。',
        ),
        out / 'plan.json',
    )
    rows = []
    for start in range(0, len(sample), 12):
        batch = sample.iloc[start : start + 12]
        ids = batch.sample_id.tolist()
        x = torch.stack([read_pixels(clean_dir / f'{i:05}.bmp', True) for i in ids])
        gray = (255 * x).round().byte().numpy()
        clean = adapter(x.to(device))
        labels = torch.tensor(batch.label.tolist(), device=device)
        for a_index, attack in enumerate(cfg['attacks']):
            for eps in cfg['eps']:
                directory = (
                    Path(info['adv_root'])
                    / attack
                    / cfg['model']
                    / f'eps{eps}'
                    / clean_dir.name
                )
                y = torch.stack(
                    [read_pixels(directory / f'{i:05}.png', False) for i in ids]
                )
                if start == 0:
                    check = compare_stages(clean, adapter(y.to(device)), labels)
                    expected = (
                        original[(original.attack == attack) & (original.eps == eps)]
                        .set_index('sample_id')
                        .loc[ids]
                    )
                    for col in features + ['margin_delta']:
                        np.testing.assert_allclose(
                            check[col].cpu(), expected[col], atol=2e-4, rtol=2e-4
                        )
                adv = (255 * y).round().byte().numpy()
                for repeat in range(REPEATS):
                    controls, changed = zip(
                        *(
                            permute_residual(g, h, eps, [SEED, i, a_index, eps, repeat])
                            for g, h, i in zip(gray, adv, ids)
                        )
                    )
                    pixels = (
                        torch.from_numpy(np.stack(controls)).to(device).float() / 255
                    )
                    scores = compare_stages(clean, adapter(pixels), labels)
                    frame = pd.DataFrame(
                        torch.stack([scores[col] for col in features], 1).cpu().numpy(),
                        columns=features,
                    )
                    rows.append(
                        frame.assign(
                            sample_id=ids,
                            label=batch.label.tolist(),
                            attack=attack,
                            eps=eps,
                            repeat=repeat,
                            changed_fraction=changed,
                            margin_drop=-scores['margin_delta'].cpu().numpy(),
                        )
                    )
    control = pd.concat(rows, ignore_index=True)
    save_table(control, out / 'control_samples.csv')
    result = analyze(original, control, stages)
    save_table(result, out / 'layer_effects.csv')
    identity = result[result.metric == f'f_{embedding}_rel_l2'].copy()
    table = pd.DataFrame(
        {
            '攻击': identity.attack,
            '预算（1/255）': identity.eps,
            '原始身份偏移': identity.original.map('{:.3f}'.format),
            '置换身份偏移': identity.shuffled.map('{:.3f}'.format),
            '配对差及校正区间': [
                f'{r.diff:.3f} [{r.low:.3f}, {r.high:.3f}]'
                for r in identity.itertuples()
            ],
            '逐图超过比例': identity.fraction.map('{:.1%}'.format),
        }
    )
    text = [
        '# 固定扰动幅度分布的逐层配对实验',
        '',
        '固定随机抽取80个身份，每身份3张，八个条件使用相同编号。每张图在相同干净像素灰度内随机重排带符号残差，重复三次。逐图检查灰度与残差的联合整数直方图完全相同，从而同时匹配 L0、L1、L2、L∞、正负比例与最终图像灰度直方图。无需裁剪。',
        '',
        markdown_table(table),
        '',
        '身份偏移取 avgpool 相对干净特征的相对 L2。先将每张图三次置换的距离取均值，再计算原始减置换的配对差。以身份为单位重采样20,000次，对八组的七层和分类间隔共64个区间作 Bonferroni 校正。'
        '置换同时改变邻域相关、方向和与局部纹理的对齐，本实验无法将这些效应分开。需要配对干净图，不能作为单图检测率。分类间隔下降为干净间隔减条件图间隔。',
    ]
    (out / '实验报告.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
