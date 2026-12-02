"""在既有配对实验中，检验空间统计量对身份偏移和分类间隔变化的增量解释力。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from scripts.explorations.analyze_shuffled_residuals import permute_residual
from scripts.explorations.compare_response_factors import read_json
from utils.paired_data import identity, read_pixels
from utils.paired_results import save_info, save_table

SPATIAL = ['neighbor', 'direction', 'alignment']
BASE = ['rmse', 'mae', 'zero', 'clean_mag', 'clean_variance']
KEY = ['attack', 'eps', 'label', 'sample_id']


def gradients(image):
    """在共同内部网格计算水平及垂直中心差分。"""
    return image[1:-1, 2:] - image[1:-1, :-2], image[2:, 1:-1] - image[:-2, 1:-1]


def spatial_stats(residual, clean_grad):
    """返回一步邻域相关、全图梯度各向异性和与干净图梯度的无向对齐度。"""
    centered = residual - residual.mean()
    energy = np.mean(centered**2)
    neighbor = (
        np.mean(centered[:, :-1] * centered[:, 1:])
        + np.mean(centered[:-1] * centered[1:])
    ) / (2 * energy + 1e-12)
    gx, gy = gradients(residual)
    # 结构张量的迹作归一化；二倍角消除方向正负号。
    xx, yy, xy = np.mean(gx * gx), np.mean(gy * gy), np.mean(gx * gy)
    direction = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-12)
    cx, cy = clean_grad
    dot = gx * cx + gy * cy
    cross = gx * cy - gy * cx
    alignment = np.sum(dot * dot - cross * cross) / (
        np.sum(dot * dot + cross * cross) + 1e-12
    )
    return np.array([neighbor, direction, alignment])


def spatial_changes(info, plan, control):
    """复现原实验置换，计算原始统计减去三次置换均值的逐图差值。"""
    config = info['config']
    directory = Path(info['clean_dir'])
    saved = control.set_index(KEY + ['repeat']).changed_fraction
    rows = []
    for sample_id in plan['ids']:
        x = (
            (255 * read_pixels(directory / f'{sample_id:05}.bmp', True))
            .round()
            .numpy()[0]
        )
        clean_grad = gradients(x.astype('float64'))
        for ai, attack in enumerate(config['attacks']):
            for eps in config['eps']:
                path = (
                    Path(info['adv_root'])
                    / attack
                    / config['model']
                    / f'eps{eps}'
                    / directory.name
                    / f'{sample_id:05}.png'
                )
                y = (255 * read_pixels(path, False)).round().numpy()[0]
                key = (attack, eps, identity(sample_id), sample_id)
                original = spatial_stats((y - x).astype('float64'), clean_grad)
                shuffled = []
                for repeat in range(plan['repeats']):
                    image, changed = permute_residual(
                        x, y, eps, [plan['seed'], sample_id, ai, eps, repeat]
                    )
                    if abs(saved.loc[(*key, repeat)] - changed) > 1e-12:
                        raise ValueError('置换改动比例与前序实验不符')
                    shuffled.append(
                        spatial_stats((image - x).astype('float64'), clean_grad)
                    )
                rows.append(
                    {
                        **dict(zip(KEY, key)),
                        **dict(zip(SPATIAL, original - np.mean(shuffled, axis=0))),
                    }
                )
    return pd.DataFrame(rows)


def compare(frame, held, views=None):
    """每个条件分别拟合固定岭回归，比较留出身份的预测误差并保留组内相关。"""
    rows = []
    errors = []
    for (attack, eps), g in frame.groupby(['attack', 'eps']):
        train = g[~g.label.isin(held)]
        test = g[g.label.isin(held)].sort_values(['label', 'sample_id'])
        for target in ['embedding_effect', 'margin_effect']:
            for name, extras in [
                ('base', []),
                *((f, [f]) for f in SPATIAL),
                ('joint', SPATIAL),
            ]:
                if views is not None and name != 'base' and name not in views:
                    continue
                cols = BASE + extras
                fit = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
                    train[cols], train[target]
                )
                error = (test[target] - fit.predict(test[cols])) ** 2
                if name == 'base':
                    baseline = error
                gain = 1 - error.sum() / baseline.sum()
                rows.append(
                    dict(
                        attack=attack,
                        eps=eps,
                        target=target,
                        view=name,
                        relative_gain=gain,
                        baseline_mse=baseline.mean(),
                        mse=error.mean(),
                        pearson=test[name].corr(test[target])
                        if name in SPATIAL
                        else np.nan,
                        spearman=test[name].corr(test[target], method='spearman')
                        if name in SPATIAL
                        else np.nan,
                    )
                )
                errors.append(
                    test[['label', 'sample_id']].assign(
                        attack=attack,
                        eps=eps,
                        target=target,
                        view=name,
                        squared_error=error,
                        base_error=baseline,
                    )
                )
    return pd.DataFrame(rows), pd.concat(errors, ignore_index=True)


def uncertainty(results, errors, rng):
    """配对重采样测试身份，给出八个条件等权的误差改善及校正区间。"""
    labels = np.sort(errors.label.unique())
    weights = rng.multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=20000
    ) / len(labels)
    rows = []
    for (target, view), g in errors[errors.view != 'base'].groupby(['target', 'view']):
        boot = []
        for _, part in g.groupby(['attack', 'eps']):
            means = (
                part.groupby('label')[['squared_error', 'base_error']]
                .mean()
                .loc[labels]
            )
            mse = weights @ means.to_numpy()
            boot.append(1 - mse[:, 0] / mse[:, 1])
        lo, hi = np.quantile(np.mean(boot, axis=0), [0.05 / 16, 1 - 0.05 / 16])
        scores = results[
            (results.target == target) & (results.view == view)
        ].relative_gain
        rows.append(
            dict(
                target=target,
                view=view,
                gain=scores.mean(),
                low=lo,
                high=hi,
                positive=int((scores > 0).sum()),
                retain=bool(lo > 0 and (scores > 0).sum() >= 6),
            )
        )
    return pd.DataFrame(rows)


def main():
    """载入先前配对结果，锁定身份划分与保留条件后执行统计复核。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    prior = parser.parse_args().prior.resolve()
    plan = read_json(prior / 'plan.json')
    source = Path(plan['source'])
    info = read_json(source / 'run_info.json')
    emb = next(k for k, v in info['stages'].items() if v['kind'] == 'embedding')
    feature = f'f_{emb}_rel_l2'
    control = pd.read_csv(prior / 'control_samples.csv')
    raw = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=KEY + BASE + [feature, 'margin_delta'],
    )
    avg = control.groupby(KEY)[[feature, 'margin_drop']].mean().reset_index()
    data = avg.merge(
        raw, on=KEY, how='left', suffixes=('_shuffle', ''), validate='one_to_one'
    )
    data['embedding_effect'] = data[feature] - data[feature + '_shuffle']
    data['margin_effect'] = -data.margin_delta - data.margin_drop
    if len(data) != 1920 or data.isna().any().any():
        raise ValueError('预期为八组完整配对，各240张')
    rng = np.random.default_rng(20261210)
    held = rng.choice(np.sort(data.label.unique()), 40, replace=False)
    out = (
        PROJECT
        / 'results'
        / 'residual_associations'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            prior=prior,
            seed=20261210,
            held=held.tolist(),
            primary='embedding_effect',
            rule='至少六个条件的留出均方误差改善，且八组等权平均改善的校正区间下界大于零',
            baseline=BASE,
            features=SPATIAL,
            bootstrap=20000,
            alpha=1,
        ),
        out / 'plan.json',
    )
    frame = data.merge(
        spatial_changes(info, plan, control), on=KEY, validate='one_to_one'
    )
    frame['subset'] = np.where(frame.label.isin(held), '留出', '拟合')
    if (
        len(frame) != len(data)
        or not np.isfinite(frame.select_dtypes('number')).all().all()
    ):
        raise ValueError('空间统计缺失或配对异常')
    save_table(frame, out / 'samples.csv')
    results, errors = compare(frame, held)
    summary = uncertainty(results, errors, rng)
    save_table(results, out / 'conditions.csv')
    save_table(errors, out / 'heldout_errors.csv')
    save_table(summary, out / 'summary.csv')
    names = dict(
        neighbor='邻域相关',
        direction='方向各向异性',
        alignment='纹理方向对齐',
        joint='三项联合',
    )
    table = pd.DataFrame(
        {
            '结局': summary.target.map(
                dict(embedding_effect='身份偏移差', margin_effect='分类间隔下降差')
            ),
            '增添指标': summary.view.map(names),
            '误差降低及校正区间': [
                f'{r.gain:.1%} [{r.low:.1%}, {r.high:.1%}]'
                for r in summary.itertuples()
            ],
            '改善条件数': summary.positive,
            '通过筛查': np.where(summary.retain, '是', '否'),
        }
    )
    report = [
        '# 残差空间统计与深度特征的配对关联',
        '',
        '沿用80个身份、每身份3张、八种条件及三次同灰度置换。结局与空间指标均取原始值减三次置换的均值；身份偏移差为主要结局。空间指标包括残差中心化后水平/垂直一步相关的均值、残差梯度全图结构张量的各向异性，以及残差和干净图梯度的加权二倍角余弦对齐度。',
        '',
        '各条件独立建模。基线包含 RMSE、MAE、零残差比例、干净图平均梯度幅值与局部方差。固定40个身份拟合（每条件120张），另40个身份留出测试。标准化仅用拟合集，岭回归惩罚系数固定为1。改善率为相对基线的留出均方误差降幅，八组等权；负值表示误差增大。',
        '',
        markdown_table(table),
        '',
        '区间按测试身份配对重采样20,000次，对两结局各四种比较作 Bonferroni 校正，条件于此次拟合和划分。'
        '预设保留标准为校正下界大于零，且八组至少六组误差改善。逐组结果及未调整 Pearson/Spearman 见 conditions.csv。'
        '结论限于此内部样本、线性增量和给定基线。空间统计可相关，关联不足以确定因果；指标均需要干净参照，未估计单图检测能力。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
