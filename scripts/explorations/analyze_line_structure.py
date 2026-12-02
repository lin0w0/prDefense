"""比较配对掌纹的大尺度暗线位置和连通性，包含移位与断裂敏感性对照。"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_report import markdown_table
from scripts.explorations.compare_response_factors import read_json
from utils.paired_data import identity, noise_batch, read_pixels
from utils.paired_plots import gallery
from utils.paired_results import save_info, save_table

CROP = 16
SIGMAS = (3, 6)
CONNECT = np.ones((3, 3), bool)


def dark_lines(image):
    """以两个平滑尺度的 Hessian 曲率提取暗线响应，返回内部区域。"""
    response = np.zeros_like(image)
    for sigma in SIGMAS:
        sm = ndi.gaussian_filter(image, sigma, mode='reflect')
        gy, gx = np.gradient(sm)
        yy, yx = np.gradient(gy)
        xy, xx = np.gradient(gx)
        gap = np.hypot(xx - yy, xy + yx)
        high = (xx + yy + gap) * 0.5
        low = (xx + yy - gap) * 0.5
        response = np.maximum(response, sigma**2 * (high - np.abs(low)))
    return response[CROP:-CROP, CROP:-CROP]


def largest(mask):
    """找出掩膜中面积最大的八连通区域；空掩膜没有可比较的线条。"""
    labels, count = ndi.label(mask, CONNECT)
    if not count:
        raise ValueError('干净参照无连通区域')
    return labels == (np.bincount(labels.ravel())[1:].argmax() + 1)


def compare(clean, main, expanded, other):
    """计算精确 Dice、两像素容差 F1 和单一连通区域对干净主区域的覆盖。"""
    counts = clean.sum(), other.sum()
    dice = 2 * np.count_nonzero(clean & other) / sum(counts)
    recall = (
        np.count_nonzero(clean & ndi.maximum_filter(other, size=5, mode='constant'))
        / counts[0]
    )
    precision = np.count_nonzero(expanded & other) / counts[1] if counts[1] else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    labels, _ = ndi.label(other, CONNECT)
    overlap = np.bincount(labels[main])
    coverage = overlap[1:].max(initial=0) / main.sum()
    return dict(dice=dice, f1=f1, coverage=coverage, area_ratio=counts[1] / counts[0])


def sever(mask, main):
    """沿最长轴在中位位置切断最大区域，返回带人工间断的掩膜。"""
    points = np.array(np.where(main))
    axis = np.ptp(points, axis=1).argmax()
    center = int(np.median(points[axis]))
    stripe = np.abs(np.indices(main.shape)[axis] - center) <= 2
    return mask & ~(main & stripe)


def check_controls():
    """用已知直线验证相同、错位和断裂三种结果。"""
    mask = np.zeros((64, 64), bool)
    mask[32, 4:60] = True
    expanded = ndi.maximum_filter(mask, size=5, mode='constant')
    same = compare(mask, mask, expanded, mask)
    assert same['coverage'] == same['f1'] == same['dice'] == 1
    assert compare(mask, mask, expanded, np.roll(mask, 8, axis=0))['f1'] == 0
    assert compare(mask, mask, expanded, sever(mask, mask))['coverage'] < 0.51


def overlay(clean, other):
    """共同线条显示为白色，独有的干净线条为红色，条件线条为青色。"""
    return np.stack([clean, other, other], axis=-1).astype(float)


def measure(ids, info, cohort, out, quantile=0.92):
    """在同编号、同阈值下测量八组攻击、两种噪声与质量对照。"""
    rows = []
    folder = Path(info['clean_dir'])
    config = info['config']
    for idx in ids:
        x = read_pixels(folder / f'{idx:05}.bmp', True)
        image = x[0].numpy()
        resp = dark_lines(image)
        threshold = np.quantile(resp, quantile)
        if threshold <= 0:
            raise ValueError(f'图像 {idx} 的暗线响应退化')
        mask = resp >= threshold
        main = largest(mask)
        expand = ndi.maximum_filter(mask, size=5, mode='constant')
        variants = [
            ('self', 0, mask),
            (
                'shift8',
                0,
                dark_lines(ndi.shift(image, (0, 8), order=0, mode='reflect'))
                >= threshold,
            ),
            ('sever', 0, sever(mask, main)),
        ]
        for eps in config['eps']:
            noise = (
                noise_batch(x[None], [idx], config['seed'], eps) * 255
            ).round() / 255
            variants.append(
                ('noise', eps, dark_lines(noise[0, 0].numpy()) >= threshold)
            )
            for attack in config['attacks']:
                path = (
                    Path(info['adv_root'])
                    / attack
                    / config['model']
                    / f'eps{eps}'
                    / folder.name
                    / f'{idx:05}.png'
                )
                y = read_pixels(path, False)[0].numpy()
                variants.append((attack, eps, dark_lines(y) >= threshold))
        for name, eps, other in variants:
            rows.append(
                dict(
                    cohort=cohort,
                    sample_id=idx,
                    label=identity(idx),
                    condition=name,
                    eps=eps,
                    main_pixels=int(main.sum()),
                    threshold=threshold,
                    **compare(mask, main, expand, other),
                )
            )
        if idx == ids[0]:
            panels = [
                ('干净图', image[CROP:-CROP, CROP:-CROP], 'gray', (0, 1)),
                ('干净图暗线', mask, 'gray', (0, 1)),
            ]
            panels.extend(
                (f'{a} {e}/255' if e else a, overlay(mask, m), None, (0, 1))
                for a, e, m in variants
                if e == 4 or a in ('shift8', 'sever')
            )
            gallery(
                panels,
                f'编号 {idx:05}，共同区域白色，原图独有红色，条件独有青色',
                out / f'cohort_{cohort}_example.png',
            )
    return pd.DataFrame(rows)


def summarize(data):
    """各批分别以身份重采样，对两项预定指标及八个攻击进行区间校正。"""
    rows = []
    rng = np.random.default_rng(20261215)
    for cohort, batch in data.groupby('cohort'):
        n = batch.label.nunique()
        w = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
        for (name, eps), g in batch.groupby(['condition', 'eps']):
            avg = g.groupby('label')[['f1', 'coverage']].mean()
            draws = w @ avg.to_numpy()
            low, high = np.quantile(draws, [0.05 / 64, 1 - 0.05 / 64], axis=0)
            rows.append(
                dict(
                    cohort=cohort,
                    condition=name,
                    eps=eps,
                    n=len(g),
                    dice=g.dice.mean(),
                    f1=g.f1.mean(),
                    f1_low=low[0],
                    f1_high=high[0],
                    coverage=g.coverage.mean(),
                    coverage_low=low[1],
                    coverage_high=high[1],
                    coverage_p05=g.coverage.quantile(0.05),
                    coverage_below_90=(g.coverage < 0.9).sum(),
                    area_ratio=g.area_ratio.mean(),
                    passes=low[0] >= 0.95 and low[1] >= 0.90,
                )
            )
    return pd.DataFrame(rows)


def classification_check(data, source, out):
    """核对两个结构指标均达标时干净正确样本发生错分的频数。"""
    keys = ['condition', 'eps', 'sample_id', 'label']
    original = pd.read_csv(
        source / 'sample_level_results.csv',
        usecols=['attack', 'eps', 'sample_id', 'label', 'clean_correct', 'adv_correct'],
    ).rename(columns={'attack': 'condition'})
    attack = data[
        data.condition.isin(original.condition.unique()) & data.condition.ne('noise')
    ]
    merged = attack.merge(original, on=keys, validate='one_to_one')
    if len(merged) != len(attack):
        raise ValueError('无法配对分类输出')
    keep = merged[
        (merged.f1 >= 0.95) & (merged.coverage >= 0.90) & merged.clean_correct.eq(1)
    ]
    table = (
        keep.assign(errors=keep.adv_correct.eq(0))
        .groupby(['condition', 'eps'])
        .errors.agg(['size', 'sum'])
        .reset_index()
    )
    save_table(table, out / 'preserved_classification.csv')
    return (
        f'逐图描述性核对：在干净预测正确且 F1≥0.95、单连通覆盖≥0.90 的 {len(keep)} 个攻击配对中，'
        f'{int(table["sum"].sum())} 个条件图发生错分。八组重复使用同一批图，分组分母见 preserved_classification.csv。'
    )


def main():
    """使用先前两批不重叠身份进行独立配对核查，写入逐图结果与中文报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', required=True, type=Path)
    parser.add_argument(
        '--quantile', type=float, default=0.92, help='暗线在干净图的响应阈值分位数'
    )
    args = parser.parse_args()
    if not 0 < args.quantile < 1:
        parser.error('阈值分位数必须介于0与1之间')
    geometry = args.geometry.resolve()
    plans = [
        read_json(Path(p) / 'plan.json')
        for p in read_json(geometry / 'plan.json')['runs']
    ]
    info = read_json(Path(plans[0]['source']) / 'run_info.json')
    if len(plans) != 2 or {identity(i) for i in plans[0]['ids']} & {
        identity(i) for i in plans[1]['ids']
    }:
        raise ValueError('需要两批身份互斥的样本')
    check_controls()
    torch.set_num_threads(2)
    out = (
        PROJECT
        / 'results'
        / 'line_structure'
        / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_q{args.quantile:g}')
    )
    out.mkdir(parents=True)
    save_info(
        dict(
            geometry=geometry,
            sigmas=SIGMAS,
            clean_quantile=args.quantile,
            border=CROP,
            tolerance=2,
            criterion='两批分别以校正下界判定组平均容差 F1≥0.95 且最大干净区域的单连通覆盖≥0.90',
            noise_seed=info['config']['seed'],
            bootstrap_seed=20261215,
        ),
        out / 'plan.json',
    )
    print(out, flush=True)
    parts = []
    for cohort, plan in enumerate(plans, 1):
        parts.append(measure(plan['ids'], info, cohort, out, args.quantile))
        print(f'完成第 {cohort} 批', flush=True)
    data = pd.concat(parts, ignore_index=True)
    if (
        data.duplicated(['cohort', 'condition', 'eps', 'sample_id']).any()
        or not np.isfinite(data.select_dtypes('number')).all().all()
    ):
        raise ValueError('存在重复或非有限的结构指标')
    result = summarize(data)
    save_table(data, out / 'sample_structure.csv')
    save_table(result, out / 'condition_summary.csv')
    table = result[
        ['cohort', 'condition', 'eps', 'dice', 'f1', 'coverage', 'coverage_below_90']
    ].copy()
    for key in ('dice', 'f1', 'coverage'):
        table[key] = table[key].map('{:.3f}'.format)
    table.columns = [
        '批次',
        '条件',
        '预算',
        '精确Dice',
        '容差F1',
        '最大区域覆盖',
        '覆盖低于90%的张数',
    ]
    report = [
        '# 大尺度掌纹暗线的配对保持程度',
        '',
        '两批各80个身份、每身份3张。使用224×224灰度图，屏蔽四边各16像素。'
        '在 σ=3、6 像素平滑后取尺度归一化 Hessian 正曲率相对次曲率的优势，保留两尺度中较强响应。'
        f'每张干净图内部响应的第{100 * args.quantile:g}百分位为阈值，对同编号所有条件沿用该数值。',
        '',
        '容差 F1 对行和列各允许最多2像素误差。最大区域覆盖为干净图最大片八连通暗线中，仍被条件图同一个连通区域精确覆盖的像素比例。'
        '对照分别是自比较、原图向右移动8像素后重新提线，以及在干净最大连通区域中位位置人为切去5像素宽带（掩膜级）。',
        '',
        markdown_table(table),
        '',
        '两批分别按身份重采样20,000次，对八组攻击、两批、两个主指标共32个区间作 Bonferroni 校正。预设保持标准针对条件均值；图像个体可出现例外。'
        '此测量评估固定阈值提取的暗线区域，没有解剖标注，也未追踪掌面全部主线。对照仅用于检查测量灵敏度。',
    ]
    report.extend(['', classification_check(data, Path(plans[0]['source']), out)])
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(markdown_table(table))


if __name__ == '__main__':
    main()
