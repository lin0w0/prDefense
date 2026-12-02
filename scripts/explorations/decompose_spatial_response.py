"""将配对卷积特征的变化分成通道均值变化和空间中心化变化。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from models.stage_adapter import StageAdapter
from scripts.explorations.compare_response_factors import read_json
from utils.paired_data import noise_batch, read_pixels
from utils.paired_results import save_info, save_table

KEY = ['label', 'sample_id']
PARTS = ['total', 'mean_component', 'centered_component', 'retained_fraction']


def decompose(frame, stage, area):
    """由归档范数还原正交分解；两个能量项共用干净完整特征图的平方范数。"""
    prefix = 'f_' + stage
    total = frame[prefix + '_rel_l2'].to_numpy() ** 2
    absolute = frame[prefix + '_l2'].to_numpy()
    pooled = frame[prefix + '_gap_l2'].to_numpy()
    if not np.isfinite([absolute, pooled, total]).all() or np.any(absolute <= 0):
        raise ValueError('需核查非有限值或零变化样本的占比定义')
    share = area * (pooled / absolute) ** 2
    if share.max() > 1 + 1e-5:
        raise ValueError('均值分量超过完整特征变化能量')
    mean = total * share
    return pd.DataFrame(
        dict(
            total=total,
            mean_component=mean,
            centered_component=total - mean,
            retained_fraction=share,
        ),
        index=frame.index,
    )


@torch.inference_mode()
def spot_check(info, attacks, noise, maps):
    """由真实特征张量直接做空间中心化，与归档范数还原值对照。"""
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, meta = load_pretrained(info['model']['weights'], device)
    adapter = StageAdapter(model, meta['architecture'])
    ids = [1, 2067, 5999]
    directory = Path(info['clean_dir'])
    x = torch.stack([read_pixels(directory / f'{i:05}.bmp', True) for i in ids]).to(
        device
    )
    clean = adapter(x)
    for attack, eps in [('bim', 4), ('cw', 1), ('noise', 4)]:
        if attack == 'noise':
            y = (noise_batch(x, ids, info['config']['seed'], eps) * 255).round() / 255
            frame = noise[noise.eps == eps]
        else:
            folder = (
                Path(info['adv_root'])
                / attack
                / info['config']['model']
                / f'eps{eps}'
                / directory.name
            )
            y = torch.stack(
                [read_pixels(folder / f'{i:05}.png', False) for i in ids]
            ).to(device)
            frame = attacks[(attacks.attack == attack) & (attacks.eps == eps)]
        other = adapter(y)
        frame = frame.set_index('sample_id').loc[ids]
        for stage, area in maps.items():
            a = clean[stage].tensor.double()
            d = other[stage].tensor.double() - a
            center = d.mean((-2, -1), keepdim=True)
            denom = a.flatten(1).square().sum(1)
            local = (d - center).flatten(1).square().sum(1) / denom
            common = area * center.flatten(1).square().sum(1) / denom
            torch.testing.assert_close(
                local + common, d.flatten(1).square().sum(1) / denom
            )
            expected = decompose(frame, stage, area)
            np.testing.assert_allclose(
                expected[['mean_component', 'centered_component']],
                torch.stack([common, local], dim=1).cpu(),
                rtol=1e-3,
                atol=2e-7,
            )


def main():
    """按编号配对八组攻击和同预算八位噪声，估计五层的分量差及区间。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth', type=Path, required=True)
    depth = parser.parse_args().depth.resolve()
    prior = read_json(depth / 'run_info.json')
    source = Path(prior['source'])
    info = read_json(source / 'run_info.json')
    maps = {
        k: int(np.prod(v['shape'][-2:]))
        for k, v in prior['stages'].items()
        if v['kind'] == 'map'
    }
    columns = (
        KEY + ['eps'] + [f'f_{s}_{m}' for s in maps for m in ('l2', 'rel_l2', 'gap_l2')]
    )
    raw = pd.read_csv(source / 'sample_level_results.csv', usecols=columns + ['attack'])
    raw = raw[raw.attack != 'noise']
    noise = pd.read_csv(depth / 'quantized_noise_features.csv', usecols=columns)
    spot_check(info, raw, noise, maps)
    out = (
        PROJECT
        / 'results'
        / 'spatial_response'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    cond = list(raw.groupby(['attack', 'eps'], sort=False))
    levels = np.sort(raw.label.unique())
    rng = np.random.default_rng(20261217)
    weights = rng.multinomial(
        len(levels), np.full(len(levels), 1 / len(levels)), size=20000
    ) / len(levels)
    tests = len(cond) * len(maps) * 2
    save_info(
        dict(
            depth=depth,
            source=source,
            areas=maps,
            seed=20261217,
            tests=tests,
            bootstrap=20000,
            spot_ids=[1, 2067, 5999],
            primary='同层同编号的攻击减八位均匀噪声，检验均值与中心化两个能量分量。',
        ),
        out / 'plan.json',
    )
    rows = []
    for (attack, eps), g in cond:
        a = g.set_index(KEY).sort_index()
        b = noise[noise.eps == eps].set_index(KEY).sort_index()
        if (
            not a.index.equals(b.index)
            or a.index.has_duplicates
            or not a.groupby(level='label').size().eq(10).all()
        ):
            raise ValueError('样本配对异常')
        matrix = []
        batch = []
        for stage, area in maps.items():
            x, y = decompose(a, stage, area), decompose(b, stage, area)
            delta = x - y
            matrix.append(
                delta[['mean_component', 'centered_component']]
                .groupby(level='label')
                .mean()
                .loc[levels]
            )
            row = dict(attack=attack, eps=eps, stage=stage, area=area, n=len(a))
            for key in PARTS:
                row[key + '_attack'] = x[key].mean()
                row[key + '_noise'] = y[key].mean()
                row[key + '_difference'] = delta[key].mean()
            batch.append(row)
        draws = weights @ np.concatenate(matrix, axis=1)
        bounds = np.quantile(draws, [0.025 / tests, 1 - 0.025 / tests], axis=0)
        for j, row in enumerate(batch):
            for k, key in enumerate(['mean_component', 'centered_component']):
                row[key + '_low'], row[key + '_high'] = bounds[:, 2 * j + k]
            rows.append(row)
    summary = pd.DataFrame(rows)
    save_table(summary, out / 'components.csv')
    shares = summary.pivot(
        index=['attack', 'eps'], columns='stage', values='retained_fraction_attack'
    )[list(maps)]
    ref = summary.drop_duplicates(['eps', 'stage']).pivot(
        index='eps', columns='stage', values='retained_fraction_noise'
    )[list(maps)]
    ref.index = pd.MultiIndex.from_tuples(
        [('八位噪声', eps) for eps in ref.index], names=shares.index.names
    )
    table = (
        pd.concat([shares, ref])
        .map('{:.2%}'.format)
        .reset_index()
        .rename(columns={'attack': '条件', 'eps': '预算'})
    )
    focus = summary[(summary.attack == 'bim') & (summary.eps == 4)].copy()
    details = pd.DataFrame(
        {
            '层': focus.stage,
            '总能量差': focus.total_difference.map('{:+.5f}'.format),
            '均值分量差': focus.mean_component_difference.map('{:+.5f}'.format),
            '中心化分量差': focus.centered_component_difference.map('{:+.5f}'.format),
        }
    )
    text = [
        '# 逐层空间平均保留的响应能量',
        '',
        '600个身份、每身份10张；每组攻击与同编号同预算的八位均匀噪声配对。令 D 为条件图减干净图的卷积响应，每个通道内部对空间取均值 μ。'
        '完整平方范数恰等于 H×W×‖μ‖² + ‖D−μ‖²。两项除以同一张干净图的完整特征图平方范数后仍然相加。'
        '下表是逐图均值分量占完整变化能量的比例，再对6000张取平均。它与表中组均值之比口径不同。',
        '',
        markdown_table(table),
        '',
        '## BIM 4/255 与同预算噪声之差',
        '',
        markdown_table(details),
        '',
        '各层空间网格大小不同（112²至7²），跨层占比不能单独归因于深度；同层噪声提供参照。中心化项包含所有空间非均匀变化，并不指定频率或解剖区域。'
        '均值及中心化分量差的区间按身份配对重采样20,000次，对8组×5层×2分量校正；见 components.csv。'
        '实际特征张量的独立中心化复算已覆盖3个编号、BIM 4/255、CW 1/255、八位噪声4/255。',
    ]
    (out / '实验报告.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))
    print(markdown_table(details))


if __name__ == '__main__':
    main()
