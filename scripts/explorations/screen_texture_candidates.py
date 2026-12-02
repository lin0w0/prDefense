"""用两个小规模反例实验筛查单图纹理分数的跨攻击可行性。"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from evaluations.paired_images import describe, smooth
from evaluations.paired_report import markdown_table
from scripts.explorations.evaluate_coherence_specificity import auc_interval
from utils.paired_data import identity, noise_batch, read_pixels
from utils.paired_metrics import mean_pixels
from utils.paired_results import save_info, save_table

NAMES = dict(
    mag='平均梯度幅值',
    variance='平均局部方差',
    entropy='平均局部熵',
    coherence='平均方向一致性',
    lap_rms='拉普拉斯响应均方根',
    lap_corr='拉普拉斯响应的相邻像素相关',
)
TARGET = 0.80 * (1 - 0.05)


def measure(images):
    """从单张图提取六个标量；高通统计丢弃一圈边界后计算。"""
    maps = describe(images)
    scores = {key: mean_pixels(maps[key]) for key in NAMES if key in maps}
    kernel = images.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    high = smooth(images, kernel)[:, :, 1:-1, 1:-1]
    scores['lap_rms'] = mean_pixels(high.square()).sqrt()
    correlations = []
    for axis in (-1, -2):
        left = high.narrow(axis, 0, high.size(axis) - 1).flatten(1)
        right = high.narrow(axis, 1, high.size(axis) - 1).flatten(1)
        correlations.append(
            torch.nn.functional.cosine_similarity(
                left - left.mean(1, keepdim=True), right - right.mean(1, keepdim=True)
            )
        )
    scores['lap_corr'] = torch.stack(correlations).mean(0)
    return pd.DataFrame({k: v.cpu().numpy() for k, v in scores.items()})


@torch.inference_mode()
def collect(ids, attack, eps, info, seed, device):
    """按同一编号读取图像，生成八位随机噪声并记录三种条件的单图分数。"""
    frames = []
    directory = (
        Path(info['adv_root'])
        / attack
        / info['config']['model']
        / f'eps{eps}'
        / Path(info['clean_dir']).name
    )
    for start in range(0, len(ids), 8):
        batch = ids[start : start + 8]
        x = torch.stack(
            [read_pixels(Path(info['clean_dir']) / f'{i:05}.bmp', True) for i in batch]
        ).to(device)
        adv = torch.stack(
            [read_pixels(directory / f'{i:05}.png', False) for i in batch]
        ).to(device)
        noise = (noise_batch(x, batch, seed, eps) * 255).round() / 255
        for name, images in [('clean', x), ('noise', noise), (attack, adv)]:
            if (images - x).abs().max() > eps / 255 + 1e-7:
                raise ValueError('实测扰动超出预算')
            frame = measure(images)
            frame = frame.assign(
                sample_id=batch,
                label=[identity(i) for i in batch],
                condition=name,
                attack=attack,
                eps=eps,
            )
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def screen(frame, attack, weights, directions, references):
    """按固定参照计算身份区间上界，保留仍可能满足目标的评分方向。"""
    k = weights.shape[1]
    rows = []
    for feature, allowed in directions.items():
        table = frame.pivot(
            index=['label', 'sample_id'], columns='condition', values=feature
        ).sort_index()
        if (
            not np.isfinite(table).all().all()
            or table.groupby(level=0).size().nunique() != 1
        ):
            raise ValueError('指标存在非有限值或身份配对不完整')
        for ref in references:
            a, lo, hi = auc_interval(
                table[attack].to_numpy().reshape(k, -1),
                table[ref].to_numpy().reshape(k, -1),
                weights,
                alpha=0.05 / (len(NAMES) * 3),
            )
            upper = max(hi if sign == 1 else 1 - lo for sign in allowed)
            rows.append(
                dict(
                    attack=attack,
                    reference=ref,
                    feature=feature,
                    auc=a,
                    low=lo,
                    high=hi,
                    best_allowed_upper=upper,
                )
            )
    results = pd.DataFrame(rows)
    remaining = {}
    for feature, allowed in directions.items():
        subset = results[results.feature == feature]
        signs = [
            sign
            for sign in allowed
            if ((subset.high if sign == 1 else 1 - subset.low) >= TARGET).all()
        ]
        if signs:
            remaining[feature] = signs
    return results, remaining


def main():
    """锁定停止规则、抽取与上一轮测试不同的身份，并按结果决定是否扩样。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', required=True, type=Path)
    args = parser.parse_args()
    prior = args.prior.resolve()
    previous = json.loads((prior / 'run_info.json').read_text(encoding='utf-8'))
    info = json.loads(
        (Path(previous['source']) / 'run_info.json').read_text(encoding='utf-8')
    )
    available = (
        pd.read_csv(prior / 'identity_split.csv')
        .query("subset=='校准'")
        .label.to_numpy()
    )
    seed = 20261203
    rng = np.random.default_rng(seed)
    selected = rng.choice(available, size=(2, 80), replace=False)
    records = pd.read_csv(
        Path(previous['source']) / 'sample_level_results.csv',
        usecols=['sample_id', 'label'],
    ).drop_duplicates()
    ids_by_label = records.groupby('label').sample_id
    out = (
        PROJECT
        / 'results'
        / 'texture_screen'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    out.mkdir(parents=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    plan = dict(
        prior=prior,
        source=previous['source'],
        seed=seed,
        noise_seed=seed + 1,
        features=NAMES,
        stop_upper=TARGET,
        bootstrap=20000,
        device=device,
        design='每阶段80个身份，每身份3图。阶段一 CW1 对八位噪声；幸存指标用独立身份检验 PGD4 对干净与八位噪声。两阶段须使用同一评分方向。',
        intervals='身份聚类配对百分位自助法；按最多18次双侧区间作 Bonferroni 调整。',
    )
    save_info(plan, out / 'plan.json')
    directions = {key: [1, -1] for key in NAMES}
    comparisons = []
    for stage, (attack, eps, refs) in enumerate(
        [('cw', 1, ['noise']), ('pgd', 4, ['clean', 'noise'])]
    ):
        ids = sorted(
            int(i)
            for label in selected[stage]
            for i in rng.choice(ids_by_label.get_group(label), size=3, replace=False)
        )
        frame = collect(ids, attack, eps, info, seed + 1, device)
        weights = rng.multinomial(80, np.full(80, 1 / 80), size=20000) / 80
        result, directions = screen(frame, attack, weights, directions, refs)
        result['stage'] = stage + 1
        result['retained_after_stage'] = result.feature.isin(directions)
        comparisons.append(result)
        save_table(frame, out / f'stage_{stage + 1}_samples.csv')
        if not directions:
            break
    summary = pd.concat(comparisons, ignore_index=True)
    save_table(summary, out / 'screen.csv')
    table = summary.copy()
    table['指标'] = table.feature.map(NAMES)
    table['原方向 AUROC'] = table.auc.map(lambda x: f'{x:.3f}')
    table['允许方向的最优上界'] = table.best_allowed_upper.map(lambda x: f'{x:.3f}')
    table['阶段决定'] = np.where(table.retained_after_stage, '保留', '停止')
    table = table.rename(
        columns={'stage': '阶段', 'attack': '攻击', 'reference': '对照'}
    )
    table = table[
        [
            '阶段',
            '攻击',
            '对照',
            '指标',
            '原方向 AUROC',
            '允许方向的最优上界',
            '阶段决定',
        ]
    ]
    kept = '、'.join(NAMES[key] for key in directions) or '无'
    report = [
        '# 单图纹理指标的小规模筛查',
        '',
        plan['design'],
        '',
        '探索目标定为单图标量在一个方向上、误报率不超过 5% 时检出率至少 80%。满足该目标的 ROC 曲线，在假阳性率 0.05 到 1 的范围内高度至少为 0.80，所以 AUROC 至少为 0.76。该面积界是必要条件。两个方向都不够，即停止这一指标的独立阈值路线。',
        '',
        markdown_table(table),
        '',
        f'完成 {len(comparisons)} 个阶段；仍值得进一步验证的指标：{kept}。',
        '',
        '噪声与攻击共享原图、像素预算与八位量化。所有指标只读取单图；前四项沿用配对实验，高通两项使用四邻域拉普拉斯与水平/垂直一步 Pearson 相关的均值。'
        '身份从上一轮校准子集中抽取。区间按身份成组重采样，校正最多 18 个比较；这是内部筛查，结论限于当前保存样本、对照和单调阈值。指标组合、非线性规则及其他采集设备未检验。',
    ]
    (out / '实验报告.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(out, flush=True)
    print(markdown_table(table), flush=True)


if __name__ == '__main__':
    main()
