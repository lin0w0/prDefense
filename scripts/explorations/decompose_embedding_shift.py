"""分解两批独立身份的配对特征距离，比较原始排列与等幅置换。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from defense.features import EmbeddingExtractor
from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from scripts.explorations.analyze_shuffled_residuals import permute_residual
from scripts.explorations.compare_response_factors import read_json
from utils.features import normalize_images
from utils.paired_data import identity, read_pixels
from utils.paired_results import save_info, save_table

KEY = ['attack', 'eps', 'label', 'sample_id']


def components(clean, changed):
    """将相对平方距离分为长度项及方向项，并用直接距离核对恒等式。"""
    x, y = clean.double(), changed.double()
    nx, ny = x.norm(dim=1), y.norm(dim=1)
    if (nx == 0).any() or (ny == 0).any():
        raise ValueError('零向量没有可定义的方向')
    ratio = ny / nx
    u, v = x / nx[:, None], y / ny[:, None]
    chord = (u - v).square().sum(1)
    length = (ratio - 1).square()
    direction = ratio * chord
    squared = (x - y).square().sum(1) / nx.square()
    torch.testing.assert_close(length + direction, squared, atol=1e-12, rtol=1e-10)
    angle = 2 * torch.asin((chord.sqrt() / 2).clamp(max=1)).rad2deg()
    return pd.DataFrame(
        {
            k: t.cpu().numpy()
            for k, t in dict(
                length=length,
                direction=direction,
                angle=angle,
                norm_ratio=ratio,
                squared=squared,
            ).items()
        }
    )


def measure(extractor, plan, info, device):
    """按前序实验编号和种子重建每张图的三次置换，提取几何分量。"""
    rows = []
    directory = Path(info['clean_dir'])
    cfg = info['config']
    for start in range(0, len(plan['ids']), 12):
        ids = plan['ids'][start : start + 12]
        x = torch.stack([read_pixels(directory / f'{i:05}.bmp', True) for i in ids])
        gray = (255 * x).round().byte().numpy()
        clean = extractor(normalize_images(x.to(device)))
        for ai, attack in enumerate(cfg['attacks']):
            for eps in cfg['eps']:
                folder = (
                    Path(info['adv_root'])
                    / attack
                    / cfg['model']
                    / f'eps{eps}'
                    / directory.name
                )
                y = torch.stack(
                    [read_pixels(folder / f'{i:05}.png', False) for i in ids]
                )
                original = (255 * y).round().byte().numpy()
                for repeat in range(-1, plan['repeats']):
                    if repeat < 0:
                        batch = y.to(device)
                    else:
                        shuffled = [
                            permute_residual(
                                a, b, eps, [plan['seed'], i, ai, eps, repeat]
                            )[0]
                            for i, a, b in zip(ids, gray, original)
                        ]
                        batch = (
                            torch.from_numpy(np.stack(shuffled)).to(device).float()
                            / 255
                        )
                    values = components(clean, extractor(normalize_images(batch)))
                    rows.append(
                        values.assign(
                            attack=attack,
                            eps=eps,
                            repeat=repeat,
                            sample_id=ids,
                            label=[identity(i) for i in ids],
                        )
                    )
    return pd.concat(rows, ignore_index=True)


def validate_distances(frame, run, source, feature):
    """用已归档的原始与置换相对 L2 核对全部复算记录及配对键。"""
    old = pd.read_csv(source / 'sample_level_results.csv', usecols=KEY + [feature])
    rep = pd.read_csv(run / 'control_samples.csv', usecols=KEY + ['repeat', feature])
    known = pd.concat(
        [
            old[old.sample_id.isin(frame.sample_id) & old.attack.ne('noise')].assign(
                repeat=-1
            ),
            rep,
        ]
    )
    index = KEY + ['repeat']
    cached = known.set_index(index)[feature].sort_index()
    current = frame.set_index(index).squared.sort_index()
    if not cached.index.equals(current.index) or cached.index.has_duplicates:
        raise ValueError('样本或置换编号不匹配')
    np.testing.assert_allclose(np.sqrt(current), cached, rtol=2e-4, atol=2e-5)


def summarize(frame, rng):
    """先平均同图三次置换的分量，再按身份配对统计差值与占比。"""
    cols = ['direction', 'length', 'angle', 'squared', 'norm_ratio']
    original = frame[frame.repeat == -1].set_index(KEY)[cols].sort_index()
    control = frame[frame.repeat >= 0].groupby(KEY)[cols].mean().sort_index()
    delta = original - control
    delta['dominance'] = delta.direction - delta.length
    n = delta.index.get_level_values('label').nunique()
    w = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
    rows = []
    for (attack, eps), g in delta.groupby(level=['attack', 'eps']):
        a, b = original.loc[g.index], control.loc[g.index]
        result = dict(
            attack=attack,
            eps=eps,
            n=len(g),
            angle_original=a.angle.mean(),
            angle_control=b.angle.mean(),
            norm_ratio_original=a.norm_ratio.mean(),
            norm_ratio_control=b.norm_ratio.mean(),
            excess_squared=g.squared.mean(),
            direction_share=g.direction.mean() / g.squared.mean(),
        )
        for key in ('direction', 'length', 'angle', 'dominance'):
            means = g[key].groupby(level='label').mean()
            lo, hi = np.quantile(w @ means.to_numpy(), [0.05 / 128, 1 - 0.05 / 128])
            result.update({key: g[key].mean(), key + '_low': lo, key + '_high': hi})
        rows.append(result)
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    """在两批身份不重叠的既有置换实验上分别运行预定分析。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs=2, required=True)
    runs = [p.resolve() for p in parser.parse_args().runs]
    plans = [read_json(p / 'plan.json') for p in runs]
    if plans[0]['source'] != plans[1]['source'] or {
        identity(i) for i in plans[0]['ids']
    } & {identity(i) for i in plans[1]['ids']}:
        raise ValueError('需要同一模型来源且身份无交集的两批记录')
    source = Path(plans[0]['source'])
    info = read_json(source / 'run_info.json')
    emb = next(k for k, v in info['stages'].items() if v['kind'] == 'embedding')
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = (
        PROJECT
        / 'results'
        / 'embedding_decomposition'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            runs=list(map(str, runs)),
            weights=info['model']['weights'],
            device=str(device),
            seed=20261213,
            primary='分别检验角度差、方向项差、长度项差及后两者的优势差；2批×8条件×4个区间作同时校正。',
        ),
        out / 'plan.json',
    )
    model, _ = load_pretrained(info['model']['weights'], device)
    rng = np.random.default_rng(20261213)
    tables = []
    with EmbeddingExtractor(model) as extractor:
        for cohort, (run, plan) in enumerate(zip(runs, plans), 1):
            data = measure(extractor, plan, info, device)
            validate_distances(data, run, source, f'f_{emb}_rel_l2')
            save_table(data, out / f'cohort_{cohort}_samples.csv')
            tables.append(summarize(data, rng).assign(cohort=cohort))
            print(f'完成第 {cohort} 批的距离核对与配对统计', flush=True)
    summary = pd.concat(tables, ignore_index=True)
    save_table(summary, out / 'geometry.csv')
    table = summary.pivot(
        index=['attack', 'eps'], columns='cohort', values='direction_share'
    )
    table = table.map('{:.1%}'.format).reset_index()
    table.columns = ['攻击', '预算', '方向项占额外平方距离（第一批）', '第二批']
    report = [
        '# 身份向量偏移的长度与方向分解',
        '',
        '两批各80个身份、每身份3张。对干净向量 x 和条件图向量 y，令 r=‖y‖/‖x‖、θ 为两向量夹角。'
        '相对平方 L2 距离恰好等于 (r−1)² + 2r(1−cos θ)。第一项为长度项，第二项为方向项，方向项同时受长度比加权。geometry.csv 另列纯角度（度）。',
        '',
        '对每张图分别计算原始排列和三次同灰度置换的分量，再比较原始减去三次置换均值。'
        '表内占比为平均方向项差 / 平均总平方距离差；它衡量组内额外偏移的构成。',
        '',
        markdown_table(table),
        '',
        '按身份配对重采样20,000次，64个双侧区间作 Bonferroni 校正。dominance 为方向项差减长度项差。已对全部向量验证距离分解恒等式，并与前序实验的相对 L2 逐张核对。'
        '结果属于几何描述；该分解不测量两项对分类错误的独立因果贡献。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
