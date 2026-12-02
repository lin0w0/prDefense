"""冻结既有邻域相关模型，使用与探索实验无重叠的身份进行复核。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from scripts.explorations.analyze_residual_associations import BASE, KEY, compare, spatial_changes
from scripts.explorations.compare_response_factors import read_json
from utils.paired_results import save_info, save_table


def replication_frame(run):
    """从新身份的三次对照与存档原始响应还原相同结局及空间统计。"""
    plan = read_json(run / 'plan.json')
    source = Path(plan['source'])
    info = read_json(source / 'run_info.json')
    name = next(k for k, v in info['stages'].items() if v['kind'] == 'embedding')
    feature = f'f_{name}_rel_l2'
    control = pd.read_csv(run / 'control_samples.csv')
    raw = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=KEY + BASE + [feature, 'margin_delta'],
    )
    averaged = control.groupby(KEY)[[feature, 'margin_drop']].mean().reset_index()
    frame = averaged.merge(
        raw, on=KEY, suffixes=('_shuffle', ''), validate='one_to_one'
    )
    frame['embedding_effect'] = frame[feature] - frame[feature + '_shuffle']
    frame['margin_effect'] = -frame.margin_delta - frame.margin_drop
    frame = frame.merge(
        spatial_changes(info, plan, control)[KEY + ['neighbor']],
        on=KEY,
        validate='one_to_one',
    )
    if (
        len(frame) != 1920
        or frame.label.nunique() != 80
        or not np.isfinite(frame.select_dtypes('number')).all().all()
    ):
        raise ValueError('复核样本不完整')
    return frame


def paired_summary(errors):
    """同时重采样各条件的同一身份，对三种预定条件集合估计误差降幅。"""
    rows = []
    rng = np.random.default_rng(20261212)
    for target, sub in errors[errors.view == 'neighbor'].groupby('target'):
        labels = np.sort(sub.label.unique())
        weights = rng.multinomial(
            len(labels), np.full(len(labels), 1 / len(labels)), size=20000
        ) / len(labels)
        cols = {}
        for key, g in sub.groupby(['attack', 'eps']):
            mse = (
                g.groupby('label')[['squared_error', 'base_error']]
                .mean()
                .loc[labels]
                .to_numpy()
            )
            draws = weights @ mse
            cols[key] = np.r_[
                1 - mse[:, 0].mean() / mse[:, 1].mean(), 1 - draws[:, 0] / draws[:, 1]
            ]
        for label, keys in [
            ('全部', list(cols)),
            ('去掉CW 1/255', [k for k in cols if k != ('cw', 1)]),
            ('去掉全部CW', [k for k in cols if k[0] != 'cw']),
        ]:
            values = np.stack([cols[k] for k in keys])
            aggregate = values.mean(axis=0)
            lo, hi = np.quantile(aggregate[1:], [0.05 / 12, 1 - 0.05 / 12])
            rows.append(
                dict(
                    target=target,
                    conditions=label,
                    n=len(keys),
                    gain=aggregate[0],
                    low=lo,
                    high=hi,
                    positive=int((values[:, 0] > 0).sum()),
                )
            )
    return pd.DataFrame(rows)


def main():
    """复现原模型的旧留出误差，随后仅在新身份上评价固定基线与邻域模型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--discovery', type=Path, required=True)
    parser.add_argument('--controls', type=Path, required=True)
    args = parser.parse_args()
    prior, run = args.discovery.resolve(), args.controls.resolve()
    old = pd.read_csv(prior / 'samples.csv')
    old_plan = read_json(prior / 'plan.json')
    new_plan = read_json(run / 'plan.json')
    if Path(new_plan['exclude_run']).resolve() != Path(old_plan['prior']).resolve():
        raise ValueError('复核对照与探索批次关系不一致')
    out = (
        PROJECT
        / 'results'
        / 'neighbor_replication'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            discovery=prior,
            controls=run,
            model='沿用原探索拟合集，固定相同标准化、岭回归与惩罚系数',
            primary='身份偏移差；八组至少六组留出均方误差下降且宏平均校正区间下界大于0',
            sensitivity=['去掉CW 1/255', '去掉全部CW'],
            seed=20261212,
        ),
        out / 'plan.json',
    )
    # 沿用原来的同一组训练记录，核对重建模型的所有旧预测误差。
    _, restored = compare(old, old_plan['held'], views=['neighbor'])
    saved = pd.read_csv(prior / 'heldout_errors.csv')
    order = KEY + ['target', 'view']
    saved = saved[saved.view.isin(['base', 'neighbor'])].set_index(order).sort_index()
    restored = restored.set_index(order).sort_index()
    if not saved.index.equals(restored.index):
        raise ValueError('旧预测记录未能逐行匹配')
    np.testing.assert_allclose(
        restored.squared_error, saved.squared_error, rtol=1e-8, atol=1e-8
    )
    frame = replication_frame(run)
    if set(frame.label) & set(old.label):
        raise ValueError('复核身份与探索身份重叠')
    train = old[~old.label.isin(old_plan['held'])]
    if train.label.nunique() != 40:
        raise ValueError('拟合身份不符')
    result, errors = compare(
        pd.concat([train, frame], ignore_index=True),
        frame.label.unique(),
        views=['neighbor'],
    )
    summary = paired_summary(errors)
    previous = pd.read_csv(prior / 'conditions.csv').query("view=='neighbor'")
    results = result[result.view == 'neighbor'].merge(
        previous[['attack', 'eps', 'target', 'relative_gain']],
        on=['attack', 'eps', 'target'],
        suffixes=('', '_discovery'),
        validate='one_to_one',
    )
    save_table(frame, out / 'replication_samples.csv')
    save_table(results, out / 'condition_gains.csv')
    save_table(errors, out / 'heldout_errors.csv')
    save_table(summary, out / 'summary.csv')
    display = pd.DataFrame(
        {
            '结局': summary.target.map(
                dict(embedding_effect='身份偏移差', margin_effect='分类间隔下降差')
            ),
            '条件集合': summary.conditions,
            '误差下降及校正区间': [
                f'{r.gain:.1%} [{r.low:.1%}, {r.high:.1%}]'
                for r in summary.itertuples()
            ],
            '正增益条件数': [f'{r.positive}/{r.n}' for r in summary.itertuples()],
        }
    )
    report = [
        '# 残差邻域相关性的新身份复核',
        '',
        '探索阶段40个拟合身份的标准化和模型保持固定，重新计算的旧留出误差已逐行核对。'
        '本次评价使用另80个身份，每身份3张，与探索的全部80个身份无重叠；仍来自同一采集批次和同一识别模型。'
        '两种模型分别用基线五项指标及基线加邻域相关，结果以实际留出均方误差降幅计。',
        '',
        markdown_table(display),
        '',
        '重采样20,000次，单位为复核身份，六个区间均作 Bonferroni 校正。各条件等权。'
        '各结局的主分析为全部八组，另外两个条件集合用于检查 CW 的影响；稳定性沿用主分析至少六组正增益且校正下界大于零的标准。'
        '本实验复核配对图像的关联，不提供单图检测率或因果归因。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(display))


if __name__ == '__main__':
    main()
