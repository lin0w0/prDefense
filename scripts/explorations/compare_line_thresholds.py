"""对同一批暗线掩膜的三档响应阈值作配对敏感性复核。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from scripts.explorations.compare_response_factors import read_json
from utils.paired_results import save_info, save_table


def main():
    """检查三次运行样本完全相同，联合校正区间，并统计三阈值同时保持的配对。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs=3, required=True, type=Path)
    runs = [p.resolve() for p in parser.parse_args().runs]
    plans = [read_json(p / 'plan.json') for p in runs]
    for key in ('geometry', 'sigmas', 'border', 'tolerance', 'noise_seed'):
        if any(plan[key] != plans[0][key] for plan in plans):
            raise ValueError(f'非阈值参数不一致：{key}')
    records = []
    index = ['cohort', 'condition', 'eps', 'label', 'sample_id']
    expected = None
    for run, plan in zip(runs, plans):
        data = pd.read_csv(run / 'sample_structure.csv').set_index(index).sort_index()
        if data.index.has_duplicates or (
            expected is not None and not expected.equals(data.index)
        ):
            raise ValueError('编号或条件不一致')
        expected = data.index
        records.append(data.reset_index().assign(quantile=plan['clean_quantile']))
    full = pd.concat(records, ignore_index=True)
    if set(full['quantile']) != {0.88, 0.92, 0.96}:
        raise ValueError('本复核需要预定的三档阈值')
    source = Path(
        read_json(
            Path(read_json(Path(plans[0]['geometry']) / 'plan.json')['runs'][0])
            / 'plan.json'
        )['source']
    )
    cfg = read_json(source / 'run_info.json')['config']
    attacks = full[full.condition.isin(cfg['attacks'])].copy()
    rng = np.random.default_rng(20261216)
    rows = []
    tests = attacks.groupby(['cohort', 'condition', 'eps', 'quantile']).ngroups * 2
    for cohort, co in attacks.groupby('cohort'):
        n = co.label.nunique()
        weights = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
        for (condition, eps, q), g in co.groupby(['condition', 'eps', 'quantile']):
            means = g.groupby('label')[['f1', 'coverage']].mean()
            bounds = np.quantile(
                weights @ means.to_numpy(), [0.025 / tests, 1 - 0.025 / tests], axis=0
            )
            rows.append(
                dict(
                    cohort=cohort,
                    condition=condition,
                    eps=eps,
                    quantile=q,
                    f1=g.f1.mean(),
                    coverage=g.coverage.mean(),
                    f1_low=bounds[0, 0],
                    coverage_low=bounds[0, 1],
                    f1_high=bounds[1, 0],
                    coverage_high=bounds[1, 1],
                    passes=bounds[0, 0] >= 0.95 and bounds[0, 1] >= 0.90,
                )
            )
    cells = pd.DataFrame(rows)
    table = cells.groupby(['condition', 'eps', 'quantile']).passes.sum().unstack()
    table.columns = [f'第{100 * q:g}百分位' for q in table.columns]
    table = table.reset_index().rename(columns={'condition': '攻击', 'eps': '预算'})
    attacks['preserved'] = (attacks.f1 >= 0.95) & (attacks.coverage >= 0.90)
    all_three = attacks.groupby(index).preserved.all().reset_index()
    labels = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=['sample_id', 'label', 'attack', 'eps', 'clean_correct', 'adv_correct'],
    ).rename(columns={'attack': 'condition'})
    pair = all_three.merge(
        labels, on=['sample_id', 'label', 'condition', 'eps'], validate='one_to_one'
    )
    if len(pair) != len(all_three):
        raise ValueError('分类结果缺失')
    keep = pair[pair.preserved & pair.clean_correct.eq(1)]
    errors = int(keep.adv_correct.eq(0).sum())
    out = (
        PROJECT
        / 'results'
        / 'line_thresholds'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(runs=runs, tests=tests, seed=20261216, bootstrap=20000), out / 'plan.json'
    )
    save_table(cells, out / 'simultaneous_intervals.csv')
    save_table(pair, out / 'three_threshold_pairs.csv')
    text = [
        '# 暗线结构保持的阈值敏感性复核',
        '',
        '使用同一组480张原图、160个身份、四种攻击和两个预算。三档阈值对应提取干净图中响应最强的约12%、8%、4%区域；每张条件图沿用对应干净图的数值阈值。'
        '除暗线响应阈值外各项设置相同。按身份重采样20,000次，对三档阈值、两个批次、八个条件、两个主指标共96个区间联合校正。',
        '',
        '表中为通过标准的批次数（共两批）。要求组均值的校正下界同时达到两像素容差F1≥0.95、最大干净区域被单一连通区域覆盖的比例≥0.90。',
        '',
        markdown_table(table),
        '',
        f'另按单张图筛查：干净预测正确且三档阈值下结构指标均达标的配对共 {len(keep)} 个，其中 {errors} 个条件图错分（{errors / len(keep):.2%}）。同一原图在不同攻击条件中重复计数。'
        '该比例描述结构保持与改判可以共存；阈值复核共享原图，不能作独立采集验证。掩膜量化大尺度暗线，不代表人工标注的解剖主线。',
    ]
    (out / '实验报告.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))
    print(text[-1])


if __name__ == '__main__':
    main()
