"""按攻击条件和独立身份批次复核暗线变化与身份向量偏移的偏秩相关。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from scripts.explorations.compare_response_factors import read_json
from utils.paired_results import save_info, save_table

CONTROLS = ['rmse', 'mae', 'zero', 'clean_mag', 'clean_variance', 'main_pixels']
PREDICTORS = ['position_loss', 'coverage_loss']
KEY = ['attack', 'eps', 'label', 'sample_id']


def correlate(values):
    """对并列值取平均秩，将基线协变量从结局和两项指标中同时回归去除。"""
    ranks = rankdata(values, axis=0)
    ranks -= ranks.mean(axis=0)
    scores = ranks[:, :3]
    controls = ranks[:, 3:]
    residual = scores - controls @ np.linalg.lstsq(controls, scores, rcond=1e-8)[0]
    raw = np.corrcoef(scores.T)[0, 1:]
    adjusted = np.corrcoef(residual.T)[0, 1:]
    if not np.isfinite(adjusted).all():
        raise ValueError('偏秩相关不可识别，请核查指标是否退化')
    return raw, adjusted


def load_samples(prior):
    """按已核对的阈值实验路径加载结构统计，和原始模型特征逐行配对。"""
    runs = [Path(p) for p in read_json(prior / 'plan.json')['runs']]
    geometry = read_json(
        Path(read_json(runs[0] / 'plan.json')['geometry']) / 'plan.json'
    )
    source = Path(read_json(Path(geometry['runs'][0]) / 'plan.json')['source'])
    info = read_json(source / 'run_info.json')
    embedding = next(
        name for name, stage in info['stages'].items() if stage['kind'] == 'embedding'
    )
    target = f'f_{embedding}_rel_l2'
    old = pd.read_csv(
        source / 'sample_level_results.csv', usecols=KEY + CONTROLS[:-1] + [target]
    )
    data = []
    for run in runs:
        df = pd.read_csv(run / 'sample_structure.csv').rename(
            columns={'condition': 'attack'}
        )
        df = df[df.attack.isin(info['config']['attacks'])].copy()
        df['position_loss'] = 1 - df.f1
        df['coverage_loss'] = 1 - df.coverage
        frame = df.merge(old, on=KEY, validate='one_to_one', how='left').rename(
            columns={target: 'shift'}
        )
        if frame.isna().any().any():
            raise ValueError('缺少配对的模型特征')
        data.append(frame.assign(q=read_json(run / 'plan.json')['clean_quantile']))
    frame = pd.concat(data, ignore_index=True)
    if set(frame.q) != {0.88, 0.92, 0.96} or frame.duplicated(KEY + ['q']).any():
        raise ValueError('阈值或配对键异常')
    if (
        not frame.groupby(KEY).size().eq(3).all()
        or not frame.groupby(['cohort', 'attack', 'eps', 'q', 'label'])
        .size()
        .eq(3)
        .all()
    ):
        raise ValueError('同一编号在各阈值或身份组的配对不完整')
    if frame.groupby('label').cohort.nunique().gt(1).any():
        raise ValueError('两批身份有重叠')
    return frame, source


def summarize(frame):
    """在每个条件做删一身份复算，保留八个相关的等权均值及同时校正区间。"""
    condition_rows, macro_rows = [], []
    ntests = frame.groupby(['cohort', 'q']).ngroups * len(PREDICTORS)
    for (cohort, q), sub in frame.groupby(['cohort', 'q']):
        labels = np.sort(sub.label.unique())
        jack, full = [], []
        for (attack, eps), g in sub.groupby(['attack', 'eps']):
            values = g[['shift', *PREDICTORS, *CONTROLS]].to_numpy()
            raw, partial = correlate(values)
            full.append(partial)
            group = g.label.to_numpy()
            jack.append([correlate(values[group != label])[1] for label in labels])
            for j, name in enumerate(PREDICTORS):
                condition_rows.append(
                    dict(
                        cohort=cohort,
                        q=q,
                        attack=attack,
                        eps=eps,
                        metric=name,
                        n=len(g),
                        spearman=raw[j],
                        partial=partial[j],
                    )
                )
        means = np.mean(full, axis=0)
        leave_one = np.mean(jack, axis=0)
        n = len(labels)
        se = np.sqrt((n - 1) / n * ((leave_one - leave_one.mean(0)) ** 2).sum(0))
        radius = t.ppf(1 - 0.025 / ntests, df=n - 1) * se
        for j, name in enumerate(PREDICTORS):
            positive = int((np.array(full)[:, j] > 0).sum())
            macro_rows.append(
                dict(
                    cohort=cohort,
                    q=q,
                    metric=name,
                    mean=means[j],
                    low=means[j] - radius[j],
                    high=means[j] + radius[j],
                    positive=positive,
                    passes=means[j] >= 0.20
                    and means[j] - radius[j] > 0
                    and positive >= 6,
                )
            )
    return pd.DataFrame(condition_rows), pd.DataFrame(macro_rows)


def main():
    """执行预设内部关联复核，保存各条件、阈值与批次的结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', required=True, type=Path)
    prior = parser.parse_args().prior.resolve()
    out = (
        PROJECT
        / 'results'
        / 'line_embedding_association'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            prior=prior,
            controls=CONTROLS,
            primary_quantile=0.92,
            rule='两批分别满足：八组等权平均偏秩相关≥0.20、至少六组同为正相关、同时校正区间下界>0。',
            sensitivity='0.88、0.96分位；12个批次×阈值×指标区间作 Bonferroni 校正',
        ),
        out / 'plan.json',
    )
    frame, source = load_samples(prior)
    conditions, macro = summarize(frame)
    save_table(
        frame[KEY + ['q', 'cohort', 'shift', *PREDICTORS, *CONTROLS]],
        out / 'paired_metrics.csv',
    )
    save_table(conditions, out / 'conditions.csv')
    save_table(macro, out / 'macro.csv')
    table = macro.copy()
    table['指标'] = table.metric.map(
        dict(position_loss='位置不重合', coverage_loss='连通覆盖损失')
    )
    table['平均偏秩相关及校正区间'] = [
        f'{r.mean:.3f} [{r.low:.3f}, {r.high:.3f}]' for r in macro.itertuples()
    ]
    table = table.rename(
        columns={'cohort': '批次', 'q': '分位', 'positive': '正相关组数'}
    )[['批次', '分位', '指标', '平均偏秩相关及校正区间', '正相关组数']]
    text = [
        '# 同条件内暗线变化与身份特征偏移的关联',
        '',
        '每批80个身份、每身份3张。结局是原始攻击图相对同编号干净图的 avgpool 相对 L2。位置不重合为 1−两像素容差 F1，连通覆盖损失为 1−最大干净区域的单连通覆盖率。正值相关表示结构变化较大的图通常也有更大的特征偏移。',
        '',
        '按攻击类型、预算、批次和阈值分别计算平均秩；从结局和两项指标中去除像素 RMSE、MAE、零残差比例、干净图平均梯度与局部方差、干净最大暗线区域面积的线性秩效应。'
        '各条件等权。用同一身份同时从八组删除，重算秩、协变量拟合及组间平均，以删一身份 jackknife 标准误和 t 临界值构造近似同时区间。',
        '',
        markdown_table(table),
        '',
        '第92百分位为主分析，另外两档检查敏感性。复核前约定，两批都满足平均相关至少0.20、八组中至少六组为正且校正区间下界大于零，才保留为稳定的正向关联。'
        '这是本次研究取舍标准。偏相关不等于因果效应，本分析也不评价单图检测率。原始与调整后的逐条件相关见 conditions.csv。',
        '',
        f'模型数据来源：{source}。',
    ]
    (out / '实验报告.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
