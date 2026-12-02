"""配对比较掌纹及残差的原向与半转，区分共同转动和固定输入朝向的影响。"""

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
from scripts.explorations.compare_response_factors import read_json
from scripts.explorations.test_residual_alignment import measure
from utils.paired_results import save_info, save_table

KEY = ['cohort', 'sample_id', 'label', 'attack', 'eps']


def contrasts(data):
    """估计原向与半转参照下的匹配优势，以及两种朝向的平均优势。"""
    rows = []
    rng = np.random.default_rng(20261220)
    for cohort, sub in data.groupby('cohort'):
        labels = np.sort(sub.label.unique())
        weights = rng.multinomial(
            len(labels), np.full(len(labels), 1 / len(labels)), size=30000
        )
        for (attack, eps), g in sub.groupby(['attack', 'eps']):
            n = g.groupby('label').size().reindex(labels)
            denom = weights @ n.to_numpy()
            for metric in ['angle', 'drop']:
                # 两种朝向都用对应的干净图作为零点；原始构图整体旋转仍然匹配。
                straight = (
                    g['upright_original_' + metric] - g['upright_rotated_' + metric]
                )
                turned = g['turned_original_' + metric] - g['turned_rotated_' + metric]
                for name, v in [
                    ('upright', straight),
                    ('turned', turned),
                    ('average', (straight + turned) / 2),
                ]:
                    draws = (
                        weights @ v.groupby(g.label).sum().reindex(labels).to_numpy()
                    ) / denom
                    primary = (
                        attack != 'noise'
                        and metric == 'angle'
                        and name in ('turned', 'average')
                    )
                    tail = 0.025 / 32 if primary else 0.025
                    lo, hi = np.quantile(draws, [tail, 1 - tail])
                    rows.append(
                        dict(
                            cohort=cohort,
                            attack=attack,
                            eps=eps,
                            metric=metric,
                            contrast=name,
                            primary=primary,
                            n=len(g),
                            mean=v.mean(),
                            low=lo,
                            high=hi,
                            positive_fraction=(v > 0).mean(),
                        )
                    )
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    """读取上轮原向结果，补测整体半转条件，按共同有效编号汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', required=True, type=Path)
    prior = parser.parse_args().prior.resolve()
    plan = read_json(prior / 'plan.json')
    geometry = read_json(Path(plan['geometry']) / 'plan.json')
    runs = [read_json(Path(s) / 'plan.json') for s in geometry['runs']]
    source = Path(plan['source'])
    info = read_json(source / 'run_info.json')
    old = pd.read_csv(prior / 'samples.csv')
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, _ = load_pretrained(plan['weights'], device)
    out = (
        PROJECT
        / 'results'
        / 'alignment_frames'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            prior=prior,
            source=source,
            device=str(device),
            seed=20261220,
            primary='第二方向下匹配减错配夹角；两种掌纹朝向的匹配优势平均；2批×8条件×2对比同时校正。',
            endpoint='所有夹角和间隔下降均相对于同一朝向的干净图，使用上轮共同有效清单',
        ),
        out / 'plan.json',
    )
    with EmbeddingExtractor(model) as extractor:
        pieces = [
            measure(extractor, p['ids'], info, device, turn_pair=True).assign(cohort=i)
            for i, p in enumerate(runs, 1)
        ]
    rotation = pd.concat(pieces, ignore_index=True)
    old = old.set_index(KEY).sort_index()
    rotation = rotation.set_index(KEY).sort_index()
    if not old.index.equals(rotation.index) or old.index.has_duplicates:
        raise ValueError('两次实验样本不一致')
    np.testing.assert_array_equal(old.invalid_pixels, rotation.invalid_pixels)
    metrics = [
        p + '_' + m
        for p in ('original', 'rotated')
        for m in ('angle', 'drop', 'pred', 'distance')
    ]
    data = (
        old[metrics]
        .add_prefix('upright_')
        .join(
            rotation[
                metrics + ['clean_reference_pred', 'clean_reference_margin']
            ].add_prefix('turned_')
        )
    )
    data = data.loc[old.included].reset_index()
    clean = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=['sample_id', 'label', 'clean_pred', 'clean_margin'],
    ).drop_duplicates()
    data = data.merge(
        clean, on=['sample_id', 'label'], validate='many_to_one', how='left'
    )
    if data.isna().any().any() or len(data) != old.included.sum():
        raise ValueError('存在缺失的四格读出')
    refs = data[
        ['cohort', 'sample_id', 'label', 'clean_pred', 'turned_clean_reference_pred']
    ].drop_duplicates()
    if refs.duplicated(['sample_id']).any():
        raise ValueError('同一干净图的读出不一致')
    summary = contrasts(data)
    save_table(refs, out / 'clean_reference.csv')
    save_table(data, out / 'four_cells.csv')
    save_table(summary, out / 'contrasts.csv')
    main_rows = summary[(summary.metric == 'angle') & (summary.contrast == 'turned')]
    table = (
        main_rows.pivot(index=['attack', 'eps'], columns='cohort', values='mean')
        .map('{:+.2f}°'.format)
        .reset_index()
    )
    table.columns = ['条件', '预算', '半转掌纹，第一批匹配优势', '第二批']
    correct = int(refs.clean_pred.eq(refs.label).sum())
    rotated_correct = int(refs.turned_clean_reference_pred.eq(refs.label).sum())
    report = [
        '# 掌纹与残差朝向的四格对照',
        '',
        f'共{len(refs)}张共同有效掌纹，原向干净图正确{correct}张，半转干净图正确{rotated_correct}张。每个条件图均与相同朝向的干净参照比较。'
        '匹配为掌纹和残差一起转动，错配为只转其中之一。正的夹角差表示该朝向下匹配条件的身份偏转更大。',
        '',
        markdown_table(table),
        '',
        '两种朝向的匹配优势平均等于四格交互对比的一半，固定的残差绝对朝向主效应在该对比中抵消。平均为正不保证两种朝向分别为正；须同时核对半转条件。'
        '按身份成组重采样30,000次；半转条件及平均匹配优势的身份角度区间对32项比较作校正，其余区间为描述性95%。'
        '半转掌纹偏离原采集姿态。朝向改变可伴随纹理、空间采样相位和网络响应分布变化；本实验不能分离具体解剖线条的作用。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))
    print('干净图正确数', correct, rotated_correct, len(refs))


if __name__ == '__main__':
    main()
