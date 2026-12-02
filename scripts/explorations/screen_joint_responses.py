"""在正常对照中拟合单类近邻距离，检验联合模型响应的可行性。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from models.manager import load_pretrained, select_device
from models.stage_adapter import StageAdapter
from scripts.explorations.compare_response_factors import read_json, select_ids
from scripts.explorations.evaluate_coherence_specificity import auc_interval
from scripts.explorations.screen_model_responses import collect, NAMES, ORDER, SEED
from utils.paired_data import identity
from utils.paired_results import save_info, save_table

VIEWS = {'joint': [0, 1, 2], 'gap': [0], 'embedding': [1], 'js': [2]}


def transform(frame):
    """取正的预测间隔、身份相对距离与 JS，以固定对数变换缩短长尾。"""
    raw = np.column_stack([-frame.gap, frame.embedding, frame.js])
    if (raw < 0).any() or not np.isfinite(raw).all():
        raise ValueError('模型响应出现负值或非有限值')
    return np.log10(raw + 1e-12)


def threshold_diagnostic(data, out):
    """事后计算测试集三组误报均不超过5%时统一阈值的经验检出上限。"""
    controls = data.condition.isin(['clean', 'noise'])
    def boundary(scores):
        """返回严格大于判阳性时，允许最多5%误报的最低经验阈值。"""
        return np.sort(scores)[-1 - len(scores) // 20]
    cutoff = data[controls].groupby(['condition', 'eps']).score_joint.apply(boundary).max()
    diagnostic = data.assign(positive=data.score_joint > cutoff).groupby(
        ['condition', 'eps']).positive.agg(['sum', 'size', 'mean']).reset_index()
    save_table(diagnostic.assign(threshold=cutoff), out/'posthoc_threshold.csv')
    return ('事后核查：仅为诊断阈值是否过严，用测试阴性计算允许每组最多5%误报的最低统一阈值 '
            f'{cutoff:.6f}。各组经验阳性数和比例见 posthoc_threshold.csv。此阈值未用于主实验。')


class Reference:
    """保存仅由正常身份估计的尺度和近邻参照。"""

    def __init__(self, fit):
        """从拟合对照计算中位数、四分位距及各身份的参考位置。"""
        fit = fit.sort_values(['label', 'sample_id', 'condition', 'eps'])
        sizes = fit.groupby('label').size()
        if sizes.nunique() != 1 or len(sizes) < 5:
            raise ValueError('近邻库要求至少五个身份且每身份样本数相等')
        raw = transform(fit)
        self.center = np.median(raw, axis=0)
        self.scale = np.diff(np.quantile(raw, [0.25, 0.75], axis=0), axis=0)[0]
        if np.any(self.scale <= 0):
            raise ValueError('拟合特征四分位距为零')
        self.points = (raw - self.center) / self.scale
        self.identities = len(sizes)

    def score(self, frame):
        """取距查询图第五近的不同参照身份距离，同时输出同规则单项消融。"""
        query = (transform(frame) - self.center) / self.scale
        result = frame.copy()
        for name, cols in VIEWS.items():
            distances = cdist(query[:, cols], self.points[:, cols])
            nearest = distances.reshape(len(frame), self.identities, -1).min(2)
            result['score_' + name] = np.partition(nearest, 4, axis=1)[:, 4]
        return result


@torch.inference_mode()
def main():
    """划分参照和校准身份，依预定条件顺序在独立身份上筛查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    prior = parser.parse_args().prior.resolve()
    last = read_json(prior / 'plan.json')
    model_run = Path(last['prior'])
    model_plan = read_json(model_run / 'plan.json')
    info = read_json(Path(model_plan['source']) / 'run_info.json')
    rng = np.random.default_rng(20261207)
    ids = select_ids(model_plan, rng, {identity(i) for i in last['ids']})
    normal = pd.read_csv(model_run / 'calibration.csv')
    fit_labels = rng.choice(sorted(normal.label.unique()), 40, replace=False)
    fit = normal[normal.label.isin(fit_labels)]
    calibration = normal[~normal.label.isin(fit_labels)]
    assert len(set(normal.label) & {identity(i) for i in ids}) == 0
    assert set(zip(normal.condition, normal.eps)) == {
        ('clean', 0),
        ('noise', 1),
        ('noise', 4),
    }
    reference = Reference(fit)
    calibration = reference.score(calibration)
    cols = ['score_' + v for v in VIEWS]
    thresholds = (
        calibration.groupby(['condition', 'eps'])[cols]
        .quantile(0.95, interpolation='higher')
        .max()
    )
    device = select_device('auto')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = (
        PROJECT
        / 'results'
        / 'joint_response_screen'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            prior=prior,
            source=model_plan['source'],
            weights=model_plan['weights'],
            seed=20261207,
            noise_seed=SEED + 1,
            fit_labels=sorted(map(int, fit_labels)),
            calibration_labels=sorted(map(int, calibration.label.unique())),
            ids=ids,
            center=reference.center.tolist(),
            scale=reference.scale.tolist(),
            order=ORDER,
            device=str(device),
            thresholds=thresholds.to_dict(),
            neighbors=5,
            rule='三项均取 log10(x+1e-12)，用拟合对照的中位数和四分位距标准化；按欧氏距离取第五个不同身份。任一主要 AUROC 校正上界小于0.76即停。',
        ),
        out / 'plan.json',
    )
    save_table(calibration, out / 'calibration.csv')
    model, meta = load_pretrained(model_plan['weights'], device)
    adapter = StageAdapter(model, meta['architecture'])
    weights = rng.multinomial(80, np.full(80, 1 / 80), size=20000) / 80
    base = reference.score(
        collect(
            adapter,
            ids,
            [('clean', 0), ('noise', 1), ('noise', 4)],
            info,
            device,
            list(NAMES),
        )
    )
    frames = [base]
    results = []
    for attack, eps in ORDER:
        target = reference.score(
            collect(adapter, ids, [(attack, eps)], info, device, list(NAMES))
        )
        frames.append(target)
        stop = False
        for name in VIEWS:
            col = 'score_' + name
            pos = target.set_index(['label', 'sample_id'])[col].sort_index()
            for ref in ('clean', 'noise'):
                neg = base[
                    (base.condition == ref)
                    & (base.eps == (eps if ref == 'noise' else 0))
                ]
                neg = neg.set_index(['label', 'sample_id'])[col].sort_index()
                if (
                    not pos.index.equals(neg.index)
                    or len(pos) != 240
                    or pos.index.has_duplicates
                ):
                    raise ValueError('配对身份或样本数异常')
                auc, lo, hi = auc_interval(
                    pos.to_numpy().reshape(80, 3),
                    neg.to_numpy().reshape(80, 3),
                    weights,
                    alpha=0.05 / 16 if name == 'joint' else 0.05,
                )
                results.append(
                    dict(
                        attack=attack,
                        eps=eps,
                        view=name,
                        reference=ref,
                        auc=auc,
                        low=lo,
                        high=hi,
                        tpr=(pos > thresholds[col]).mean(),
                        fpr=(neg > thresholds[col]).mean(),
                    )
                )
                if name == 'joint' and hi < 0.76:
                    stop = True
        if stop:
            break
    data = pd.concat(frames, ignore_index=True)
    save_table(data, out / 'test_scores.csv')
    result = pd.DataFrame(results)
    save_table(result, out / 'performance.csv')
    main_rows = result[result.view.eq('joint')].copy()
    main_rows['AUROC（校正区间）'] = [
        f'{r.auc:.3f} [{r.low:.3f}, {r.high:.3f}]' for r in main_rows.itertuples()
    ]
    for col in ['tpr', 'fpr']:
        main_rows[col] = main_rows[col].map('{:.2%}'.format)
    table = main_rows[
        ['attack', 'eps', 'reference', 'AUROC（校正区间）', 'tpr', 'fpr']
    ].copy()
    table.columns = [
        '攻击',
        '预算（1/255）',
        '阴性对照',
        'AUROC（校正区间）',
        '检出率',
        '误报率',
    ]
    reason = (
        '触发停止规则。'
        if stop
        else '所有条件均完成；通过面积必要条件不等于达到目标工作点。'
    )
    report = [
        '# 正常对照近邻距离的小规模验证',
        '',
        '40个身份建库，另40个身份校准，均只用干净、八位均匀噪声1/255及4/255。80个不同身份各3张作为测试；未用于此前小实验的指标评价。原始成对分析曾覆盖整个采集批次。',
        '',
        '三项分数取正间隔、平滑身份特征相对距离及预测分布 JS 散度，经固定对数变换和稳健缩放后，计算到第五近的不同参考身份的距离。每个身份用其最近对照样本代表。距离越大越异常，无需知道输入身份或预算。'
        '给每个评分规则取三组阴性校准分数第95百分位的最大值作为唯一阈值。',
        '',
        markdown_table(table),
        '',
        reason,
        threshold_diagnostic(data, out),
        '目标为每类阴性误报率不超过5%且各攻击检出率至少80%；必要 AUROC 下界为0.76。主要区间按身份成组配对重采样20,000次，并按最多16项比较作 Bonferroni 调整。'
        'performance.csv 同列三项单变量近邻规则作描述性消融；其区间为未校正95%区间。该试验仅评价当前模型、特征表示、距离和参照库。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out)
    print(markdown_table(table))


if __name__ == '__main__':
    main()
